"""Robust upstream HTTP machinery — retries, backoff, circuit breaker, auth refresh.

The original retry loop was generalized to add:
  - Circuit key is the provider name (per-provider breaker, see src.circuit).
  - 401/403 triggers a single opt-in OAuth refresh via
    src.providers.refresh_oauth_token (no-op unless the provider config sets
    ``auth_refresh``).
  - Optional config-driven model fallback (config.yaml ``model_fallbacks:``)
    after saturation/missing-model failures.
  - A profile's prefer_spot route: one best-effort spot attempt, then the
    route it is a spot tier of (:class:`SpotFallback`).
"""

import asyncio
import email.utils
import logging
import os
import random
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx
from fastapi import Request

from src import chatgpt_ws
from src.circuit import (
    is_tripped,
    probe_done,
    record_failure,
    record_success,
    wait_for_recovery,
)
from src.errors import safe_media_error
from src.model_fallback import fallback_after_error
from src.providers import (
    clear_provider_credits_exhausted,
    ensure_fresh_oauth_token,
    is_google_credits_exhausted,
    refresh_oauth_token,
)

log = logging.getLogger("model-gateway")

_RETRY_MAX = 3  # per-request retries for 5xx (circuit breaker handles sustained outages)
_RETRY_BASE_DELAY = 1.5  # seconds
_RETRY_MAX_DELAY = 15.0  # seconds
_RETRY_JITTER_RATIO = 0.25
_RETRY_429_MIN_DELAY = 8.0  # seconds
_RETRY_429_MAX_DELAY = 60.0  # seconds
_RETRY_429_ATTEMPTS = 6  # rate limits get more patience
_RETRY_TRANSPORT_ATTEMPTS = 4
_RETRY_TRANSPORT_MAX_DELAY = 15.0  # seconds
_POOL_CONNECT_TIMEOUT = 5.0  # try a backup promptly if a workspace cannot connect
# oMLX answers 507 when a model can't load until another model's requests finish ("Cannot load …": a model that
# is answering can't be unloaded), or when memory pressure unloaded the model before the request ran. Both clear
# on their own, so the request waits its turn, as it would behind requests to its own model. A model too large
# for the machine ("does not fit under …") still fails at once.
_LOCAL_MEMORY_WAIT_SECONDS = float(os.environ.get("MODEL_GATEWAY_LOCAL_MEMORY_WAIT_SECONDS", "2700"))
_LOCAL_MEMORY_POLL_SECONDS = 15.0
_LOCAL_MEMORY_WAIT_MARKERS = ("Cannot load ", "after memory pressure drops")


class _LocalMemoryWait:
    """One request's wait for oMLX memory, across its attempts."""

    def __init__(self, model: object) -> None:
        self.model = model
        self.started: float | None = None

    async def again(self, provider: str, resp: httpx.Response, request: Request | None) -> bool:
        """After oMLX refused for memory that frees up on its own: wait a little and say to resend (the response
        is read). False for any other response, or once the wait has run out."""
        if provider != "omlx" or resp.status_code != 507:
            return False
        await resp.aread()
        if not any(marker in resp.text for marker in _LOCAL_MEMORY_WAIT_MARKERS):
            return False
        now = time.monotonic()
        if self.started is None:
            self.started = now
            log.warning(
                "oMLX can't take %s until memory frees up (another model is busy); waiting up to %.0f min",
                self.model, _LOCAL_MEMORY_WAIT_SECONDS / 60,
            )
        remaining = self.started + _LOCAL_MEMORY_WAIT_SECONDS - now
        if remaining <= 0:
            log.warning("oMLX still can't take %s after %.0f min; giving up", self.model, _LOCAL_MEMORY_WAIT_SECONDS / 60)
            return False
        await _sleep_or_disconnect(min(_LOCAL_MEMORY_POLL_SECONDS, remaining), request)
        return True


async def _raise_if_disconnected(request: Request | None) -> None:
    """Stop upstream work promptly when the downstream client has gone away."""
    if request is not None and await request.is_disconnected():
        raise asyncio.CancelledError("client disconnected")


async def _sleep_or_disconnect(delay: float, request: Request | None) -> None:
    """Backoff sleep that wakes early on client disconnect checks."""
    if delay <= 0:
        await _raise_if_disconnected(request)
        await asyncio.sleep(0)
        return
    deadline = time.monotonic() + delay
    while True:
        await _raise_if_disconnected(request)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(remaining, 0.25))


def _circuit_key(provider: str) -> str:
    return provider or ""


def _is_spot_upstream(json: object) -> bool:
    """A request for a spot route (catalog ``spot_of``). Spot capacity can fall to zero (503)
    while the provider is healthy, so its failures must not open the circuit that the provider's
    other routes, including the standard route spot is a tier of, share."""
    from src.providers import is_spot_route  # runtime import: avoid cycle

    model = json.get("model") if isinstance(json, dict) else None
    return isinstance(model, str) and is_spot_route(model)


def _compute_retry_delay(resp: httpx.Response, attempt: int) -> float:
    is_rate_limited = resp.status_code == 429
    max_delay = _RETRY_429_MAX_DELAY if is_rate_limited else _RETRY_MAX_DELAY
    retry_after = resp.headers.get("retry-after")
    if retry_after:
        try:
            retry_delay = min(max(float(retry_after), 0.0), max_delay)
            if is_rate_limited:
                retry_delay = max(retry_delay, _RETRY_429_MIN_DELAY)
            return retry_delay
        except ValueError:
            retry_at = email.utils.parsedate_to_datetime(retry_after)
            if retry_at is not None:
                retry_delay = min(max(retry_at.timestamp() - time.time(), 0.0), max_delay)
                if is_rate_limited:
                    retry_delay = max(retry_delay, _RETRY_429_MIN_DELAY)
                return retry_delay
    base_multiplier = 4 if is_rate_limited else 1
    base_delay = min((_RETRY_BASE_DELAY * base_multiplier) * (2 ** attempt), max_delay)
    jitter = base_delay * _RETRY_JITTER_RATIO * random.random()
    delay = base_delay + jitter
    if is_rate_limited:
        return max(delay, _RETRY_429_MIN_DELAY)
    return delay


def _compute_transport_retry_delay(attempt: int) -> float:
    base_delay = min(_RETRY_BASE_DELAY * (2 ** attempt), _RETRY_TRANSPORT_MAX_DELAY)
    jitter = base_delay * _RETRY_JITTER_RATIO * random.random()
    return base_delay + jitter


def _is_retryable_exception(exc: Exception) -> bool:
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    )


# A ChatGPT plan's 429 is its usage limit (src/chatgpt_auth.py), which retrying can't clear, and
# its 403s are eligibility refusals OpenAI says never to answer by signing in again.
_CHATGPT_PROVIDER = "chatgpt"


def _is_retryable_status(status_code: int, provider: str = "") -> bool:
    if provider == _CHATGPT_PROVIDER and status_code == 429:
        return False
    return status_code in (408, 409, 425, 429, 500, 502, 503, 504)


def _is_auth_status(status_code: int, provider: str = "") -> bool:
    """Auth failures that may be a stale short-lived OAuth token (some gateways return 403)."""
    if provider == _CHATGPT_PROVIDER:
        return status_code == 401
    return status_code in (401, 403)


def _refused_token(provider: str, headers: dict) -> dict:
    """The refused token for a ChatGPT plan's refresh, which skips it when another request already
    refreshed (its refresh tokens rotate); other providers' refreshers don't take it."""
    value = headers.get("Authorization") or ""
    if provider != _CHATGPT_PROVIDER or not value.startswith("Bearer "):
        return {}
    return {"failed_token": value[7:]}


def _apply_refreshed_token(headers: dict, token: str, request: Request | None) -> dict:
    """Swap the bearer/x-api-key credential in forwarded headers after an OAuth refresh."""
    headers = dict(headers)
    if "Authorization" in headers:
        headers["Authorization"] = f"Bearer {token}"
    if "x-api-key" in headers:
        headers["x-api-key"] = token
    if request is not None:
        request.state.api_key = token
    return headers


async def _preflight_oauth_token(
    provider: str, headers: dict, request: Request | None, *, fast_failover: bool = False,
) -> dict:
    """Refresh nearly-expired tokens, without browser SSO when a backup exists."""
    if not provider:
        return headers
    token = await ensure_fresh_oauth_token(provider, allow_login=not fast_failover)
    if not token:
        return headers
    log.warning("Preflight refreshed OAuth token for provider %r", provider)
    return _apply_refreshed_token(headers, token, request)


def _is_circuit_breaker_status(status_code: int) -> bool:
    """Status codes that indicate the provider is down (not just rate-limited)."""
    return status_code in (502, 503, 504)


def _probe_succeeded(status_code: int) -> bool:
    """Treat any non-circuit-breaker response as proof the provider is reachable."""
    return not _is_circuit_breaker_status(status_code)


def _max_attempts_for_status(status_code: int) -> int:
    if status_code == 429:
        return _RETRY_429_ATTEMPTS
    return _RETRY_MAX


def _pool_timeout(client: httpx.AsyncClient) -> httpx.Timeout:
    """Cap connection setup only; preserve slow reasoning/stream read budgets."""
    timeout = httpx.Timeout(client.timeout)
    timeout.connect = (
        min(timeout.connect, _POOL_CONNECT_TIMEOUT)
        if timeout.connect is not None else _POOL_CONNECT_TIMEOUT
    )
    return timeout


async def _retry_post(
    client: httpx.AsyncClient, endpoint: str, *, json: dict, headers: dict,
    provider: str = "",
    request: Request | None = None,
    fast_failover: bool = False,
) -> httpx.Response:
    """POST with exponential backoff + circuit breaker.

    If the provider's circuit is open, waits for recovery (up to 3 min)
    instead of sending requests into a known-down endpoint. This keeps
    errors inside the gateway so the coding harness never sees them.
    With a pool backup, skip recovery waits and same-workspace backoff retries.
    A cached OAuth refresh still gets one immediate authenticated retry.
    A spot route neither waits for nor charges the provider's circuit.
    """
    circuit = "" if _is_spot_upstream(json) else _circuit_key(provider)
    probe_request = False
    if circuit and is_tripped(circuit):
        if fast_failover:
            raise httpx.ConnectError(f"Provider {circuit} unavailable (circuit open)")
        log.info("circuit[%s]: POST waiting for recovery", circuit)
        recovered = await wait_for_recovery(circuit)
        if not recovered:
            record_failure(circuit, 502, "circuit breaker timeout")
            raise httpx.ConnectError(f"Provider {circuit} unavailable (circuit open)")
        probe_request = is_tripped(circuit)
    try:

        max_attempts = 1 if fast_failover else _RETRY_MAX
        attempt = 0
        auth_retried = False
        memory_wait = _LocalMemoryWait(json.get("model") if isinstance(json, dict) else None)
        headers = await _preflight_oauth_token(provider, headers, request, fast_failover=fast_failover)
        while attempt < max_attempts:
            await _raise_if_disconnected(request)
            try:
                resp = await client.post(
                    endpoint, json=json, headers=headers,
                    timeout=_pool_timeout(client) if fast_failover else client.timeout,
                )
            except Exception as exc:
                if circuit and probe_request:
                    probe_done(circuit, success=False)
                    probe_request = False
                if not fast_failover:
                    max_attempts = max(max_attempts, _RETRY_TRANSPORT_ATTEMPTS)
                if not _is_retryable_exception(exc) or attempt == max_attempts - 1:
                    if circuit:
                        record_failure(circuit, 0, f"transport: {type(exc).__name__}")
                    raise
                if circuit:
                    record_failure(circuit, 0, f"transport: {type(exc).__name__}")
                delay = _compute_transport_retry_delay(attempt)
                log.warning(
                    "Transient upstream transport error %s on POST (attempt %d/%d), retrying in %.1fs",
                    type(exc).__name__, attempt + 1, max_attempts, delay,
                )
                await _sleep_or_disconnect(delay, request)
                attempt += 1
                continue

            if _is_auth_status(resp.status_code, provider) and not auth_retried and provider:
                auth_retried = True
                await resp.aread()
                token = await refresh_oauth_token(
                    provider, force=True, allow_login=not fast_failover, **_refused_token(provider, headers),
                )
                if token:
                    headers = _apply_refreshed_token(headers, token, request)
                    log.warning(
                        "Upstream %d on POST — refreshed OAuth token for %r, retrying",
                        resp.status_code, provider,
                    )
                    continue  # immediate retry with fresh credentials, no attempt charge
                if circuit and probe_request:
                    probe_done(circuit, success=_probe_succeeded(resp.status_code))
                    probe_request = False
                return resp

            if not _is_retryable_status(resp.status_code, provider):
                if circuit:
                    if probe_request:
                        probe_done(circuit, success=True)
                        probe_request = False
                    else:
                        record_success(circuit)
                if provider == "google" and 200 <= resp.status_code < 300:
                    clear_provider_credits_exhausted(provider)
                if await memory_wait.again(provider, resp, request):
                    continue
                return resp

            if not fast_failover:
                max_attempts = max(max_attempts, _max_attempts_for_status(resp.status_code))
            await resp.aread()

            if circuit and probe_request:
                probe_done(circuit, success=_probe_succeeded(resp.status_code))
                probe_request = False

            if circuit and _is_circuit_breaker_status(resp.status_code):
                record_failure(circuit, resp.status_code, safe_media_error(resp.text[:200]))

            if provider == "google" and is_google_credits_exhausted(resp.status_code, resp.text):
                return resp

            if attempt == max_attempts - 1:
                return resp

            # If circuit just tripped, wait for recovery instead of blind retry
            if circuit and is_tripped(circuit):
                log.info("circuit[%s]: tripped mid-retry (POST), waiting for recovery", circuit)
                recovered = await wait_for_recovery(circuit)
                if not recovered:
                    return resp
                probe_request = is_tripped(circuit)

            delay = _compute_retry_delay(resp, attempt)
            log.warning("Transient upstream status %d on POST (attempt %d/%d), retrying in %.1fs", resp.status_code, attempt + 1, max_attempts, delay)
            await _sleep_or_disconnect(delay, request)
            attempt += 1
        return resp  # unreachable, but satisfies type checkers
    finally:
        # Exception-safe probe ownership: any exit that still holds an
        # in-flight recovery probe (body-read, OAuth-refresh, disconnect,
        # or cancellation paths that never reached a probe_done) releases
        # it as a failed probe so circuit ownership cannot leak past
        # this request and block other waiters on probe_in_progress.
        if circuit and probe_request:
            probe_done(circuit, success=False)




async def _retry_send_stream(
    client: httpx.AsyncClient, endpoint: str, *, json: dict, headers: dict,
    provider: str = "",
    request: Request | None = None,
    fast_failover: bool = False,
) -> httpx.Response:
    """Streaming POST with exponential backoff + circuit breaker.

    Success returns an open stream — caller must close it. Terminal errors
    return the buffered response, never a duplicate POST just to reopen it.
    Same circuit breaker and fast-failover semantics as _retry_post.
    """
    circuit = "" if _is_spot_upstream(json) else _circuit_key(provider)
    probe_request = False
    if circuit and is_tripped(circuit):
        if fast_failover:
            raise httpx.ConnectError(f"Provider {circuit} unavailable (circuit open)")
        log.info("circuit[%s]: stream waiting for recovery", circuit)
        recovered = await wait_for_recovery(circuit)
        if not recovered:
            record_failure(circuit, 502, "circuit breaker timeout")
            raise httpx.ConnectError(f"Provider {circuit} unavailable (circuit open)")
        probe_request = is_tripped(circuit)
    try:

        max_attempts = 1 if fast_failover else _RETRY_MAX
        attempt = 0
        auth_retried = False
        memory_wait = _LocalMemoryWait(json.get("model") if isinstance(json, dict) else None)
        headers = await _preflight_oauth_token(provider, headers, request, fast_failover=fast_failover)
        while attempt < max_attempts:
            await _raise_if_disconnected(request)
            try:
                resp = None
                if provider == _CHATGPT_PROVIDER:
                    # Pooled WebSocket for prompt caching (src/chatgpt_ws.py); None means HTTP.
                    resp = await chatgpt_ws.open_stream(endpoint, json, headers, read_timeout=client.timeout.read)
                if resp is None:
                    resp = await client.send(
                        client.build_request(
                            "POST", endpoint, json=json, headers=headers,
                            timeout=_pool_timeout(client) if fast_failover else client.timeout,
                        ),
                        stream=True,
                    )
            except Exception as exc:
                if circuit and probe_request:
                    probe_done(circuit, success=False)
                    probe_request = False
                if not fast_failover:
                    max_attempts = max(max_attempts, _RETRY_TRANSPORT_ATTEMPTS)
                if not _is_retryable_exception(exc) or attempt == max_attempts - 1:
                    if circuit:
                        record_failure(circuit, 0, f"transport: {type(exc).__name__}")
                    raise
                if circuit:
                    record_failure(circuit, 0, f"transport: {type(exc).__name__}")
                delay = _compute_transport_retry_delay(attempt)
                log.warning(
                    "Transient upstream transport error %s on stream (attempt %d/%d), retrying in %.1fs",
                    type(exc).__name__, attempt + 1, max_attempts, delay,
                )
                await _sleep_or_disconnect(delay, request)
                attempt += 1
                continue

            if _is_auth_status(resp.status_code, provider) and not auth_retried and provider:
                auth_retried = True
                if not fast_failover:
                    try:
                        await resp.aread()
                    finally:
                        await resp.aclose()
                try:
                    token = await refresh_oauth_token(
                        provider, force=True, allow_login=not fast_failover, **_refused_token(provider, headers),
                    )
                except BaseException:
                    # This response has not reached the pool owner yet. Cancellation
                    # or a refresh failure must not leak its open connection.
                    await resp.aclose()
                    raise
                if token:
                    await resp.aclose()
                    headers = _apply_refreshed_token(headers, token, request)
                    log.warning(
                        "Upstream %d on stream — refreshed OAuth token for %r, retrying",
                        resp.status_code, provider,
                    )
                    continue  # immediate retry with fresh credentials, no attempt charge
                # With a backup, leave the body unread for the pool owner to close
                # on handoff (or return to the caller if every backup disappears).
                if circuit and probe_request:
                    probe_done(circuit, success=_probe_succeeded(resp.status_code))
                    probe_request = False
                return resp

            if not _is_retryable_status(resp.status_code, provider):
                if circuit:
                    if probe_request:
                        probe_done(circuit, success=True)
                        probe_request = False
                    else:
                        record_success(circuit)
                if provider == "google" and 200 <= resp.status_code < 300:
                    clear_provider_credits_exhausted(provider)
                try:
                    waiting = await memory_wait.again(provider, resp, request)
                except BaseException:
                    await resp.aclose()
                    raise
                if waiting:
                    await resp.aclose()
                    continue
                return resp

            if not fast_failover:
                max_attempts = max(max_attempts, _max_attempts_for_status(resp.status_code))
                try:
                    await resp.aread()
                finally:
                    await resp.aclose()
            # Fast attempts return an unread error to the pool owner. Draining it
            # here could spend the full read budget before trying a healthy backup.

            if circuit and probe_request:
                probe_done(circuit, success=_probe_succeeded(resp.status_code))
                probe_request = False

            if circuit and _is_circuit_breaker_status(resp.status_code):
                record_failure(circuit, resp.status_code, "")

            if not fast_failover and provider == "google" and is_google_credits_exhausted(resp.status_code, resp.text):
                return resp

            if attempt == max_attempts - 1:
                return resp

            # If circuit just tripped, wait for recovery instead of blind retry
            if circuit and is_tripped(circuit):
                log.info("circuit[%s]: tripped mid-retry (stream), waiting for recovery", circuit)
                recovered = await wait_for_recovery(circuit)
                if not recovered:
                    return resp
                probe_request = is_tripped(circuit)

            delay = _compute_retry_delay(resp, attempt)
            log.warning("Transient upstream status %d on stream (attempt %d/%d), retrying in %.1fs", resp.status_code, attempt + 1, max_attempts, delay)
            await _sleep_or_disconnect(delay, request)
            attempt += 1
        return resp  # unreachable
    finally:
        # Exception-safe probe ownership: any exit that still holds an
        # in-flight recovery probe (body-read, OAuth-refresh, disconnect,
        # or cancellation paths that never reached a probe_done) releases
        # it as a failed probe so circuit ownership cannot leak past
        # this request and block other waiters on probe_in_progress.
        if circuit and probe_request:
            probe_done(circuit, success=False)




@dataclass
class PoolContext:
    """Workspace-pool failover context for a single upstream request.

    Captures the protocol/API style used to prepare the outbound body. Pool
    failover can swap URL and credentials, but cannot translate that body;
    members with incompatible declared wire formats are therefore skipped.
    """
    model_key: str          # any routable id for the model (used to re-resolve)
    provider: str           # provider the request was originally resolved to
    base_url: str           # that provider's resolved base_url (prefix of endpoint)
    api_key: str            # that provider's credential as sent in headers
    protocol: str = "openai"
    api_style: str = ""
    provider_model_id: str = ""  # the upstream id the prepared body names



def _fallback_endpoint(endpoint: str, requested_model: str, fallback_model: str) -> str:
    """Rebuild the endpoint for a model fallback.

    ``endpoint_style: invocations`` providers embed the model in the URL
    (/serving-endpoints/<model>/invocations), so switching json["model"]
    alone would keep hitting the failed primary endpoint.
    """
    # Match the one-segment encoding used when the endpoint was built.
    return endpoint.replace(
        f"/serving-endpoints/{quote(requested_model, safe='')}/",
        f"/serving-endpoints/{quote(fallback_model, safe='')}/",
    )


def _pool_eligible_status(status_code: int) -> bool:
    """Statuses that justify trying the next workspace in the pool."""
    return _is_retryable_status(status_code) or status_code in (401, 403, 404)


def _rewire_for_provider(
    pool: PoolContext, endpoint: str, headers: dict, info,
) -> tuple[str, dict] | None:
    """Rebuild endpoint + auth headers for another pool member.

    The destination URL is derived from the CANDIDATE's resolved routing with
    the same rules as initial routing — never from a guess about the prepared
    operation. Returns ``None`` when the candidate cannot serve the prepared
    request, so callers exclude it before counting it as a usable backup.

    Handles kind differences between pool members: ``endpoint_style:
    invocations`` and ``api_style: open_responses`` members resolve to a
    complete URL (suffix ""), while path-prefix members need the operation
    suffix. All pooled members are Databricks workspaces, which accept Bearer
    auth everywhere.
    """
    original_suffix = endpoint[len(pool.base_url):] if endpoint.startswith(pool.base_url) else ""
    cand_suffix = getattr(info, "endpoint_suffix", None)
    if cand_suffix is None:
        # Path-prefix member: rebuild the operation suffix the way the
        # original route did. The wire-format guard already ensured the
        # candidate speaks the same protocol/API style as the source.
        if original_suffix:
            # The source was itself a path-prefix member, so its suffix IS
            # the prepared operation (chat/messages/responses) and applies
            # to this candidate unchanged.
            cand_suffix = original_suffix
        elif pool.api_style == "open_responses":
            # The source was a complete Open Responses URL. Path-prefix
            # members expose chat/messages prefixes only and cannot serve a
            # Responses operation; skip rather than guess a chat URL.
            log.warning(
                "pool-failover: %r cannot serve the prepared Responses operation",
                getattr(info, "provider", "?"),
            )
            return None
        else:
            if not endpoint.startswith(pool.base_url):
                # The endpoint is outside the source provider's base URL, so
                # its kind cannot be classified (neither a prepared operation
                # suffix nor a complete invocation URL). Refuse rather than
                # guess a chat URL onto an unrelated destination.
                log.warning(
                    "pool-failover: endpoint %r is outside source base %r; cannot infer the prepared operation",
                    endpoint, pool.base_url,
                )
                return None
            # The source was a complete invocation URL (suffix ""): map the
            # prepared operation by wire protocol, mirroring the suffix
            # defaults of initial routing. invocations endpoints speak
            # OpenAI chat (or native Anthropic when the workspace opts in),
            # so the protocol default is exact.
            cand_suffix = "/messages" if pool.protocol == "anthropic" else "/chat/completions"
    new_endpoint = f"{info.base_url}{cand_suffix}"
    new_headers = dict(headers)
    # Databricks accepts Bearer on both AI-gateway and invocations endpoints.
    new_headers["Authorization"] = f"Bearer {info.api_key}"
    if "x-api-key" in new_headers:
        new_headers["x-api-key"] = info.api_key
    return new_endpoint, new_headers


def _pool_ctx(pool: PoolContext | None, request: Request | None, provider: str) -> PoolContext | None:
    """Explicit pool arg wins; otherwise use the handler-set request.state.pool_ctx.

    The state ctx is only honored when it matches the provider actually being
    called — a vision-fallback or model-fallback resolve may have changed the
    route after the ctx was stashed.
    """
    if pool is not None:
        return pool
    ctx = getattr(request.state, "pool_ctx", None) if request is not None else None
    if ctx is not None and ctx.provider == provider:
        return ctx
    return None


def _pool_failover_candidates(pool: PoolContext | None, *, exclude: set[str] | frozenset[str] = frozenset()) -> list[str]:
    if pool is None or not pool.model_key:
        return []
    from src.providers import pool_candidates  # runtime import: avoid cycle
    skip = {pool.provider, *exclude}
    candidates = [c for c in pool_candidates(pool.model_key) if c not in skip]
    # Known-down members remain a last resort, but must not remove the last
    # healthy member's normal retry budget. Recovery waits happen only after
    # those healthy attempts have been exhausted.
    healthy = [c for c in candidates if not is_tripped(c)]
    tripped = [c for c in candidates if is_tripped(c)]
    return healthy + tripped


async def _send_with_pool(
    send,
    client: httpx.AsyncClient,
    endpoint: str,
    *,
    json: dict,
    headers: dict,
    provider: str,
    request: Request | None,
    pool: PoolContext | None,
    exclude_providers: set[str] | frozenset[str] = frozenset(),
) -> httpx.Response:
    """Run one send (post or stream-open) with ordered workspace-pool failover.

    While another healthy, wire-compatible member remains, try each workspace
    once (plus one cached-token auth retry), without backoff/recovery waits.
    The last healthy member retains its normal retries before any last-resort
    open-circuit probes. Successful streams are never replayed mid-stream.
    """
    from src.providers import resolve  # runtime import: avoid cycle

    def candidate_route(candidate):
        """Resolve a backup member to (info, endpoint, headers), or None.

        A member is excluded up front — before it can count as a healthy
        backup or strip retries from the last healthy member — when it
        cannot serve the PREPARED request: incompatible wire format, or a
        destination URL that cannot be constructed for the prepared
        operation.
        """
        if pool is None:
            return None
        info = resolve(pool.model_key, provider_override=candidate)
        if info is None:
            return None
        if (info.protocol, info.api_style) != (pool.protocol, pool.api_style):
            log.warning("pool-failover: skipping incompatible wire format for %s on %r", pool.model_key, candidate)
            return None
        wired = _rewire_for_provider(pool, endpoint, headers, info)
        if wired is None:
            return None
        body = json
        # A member may serve the model under another name (a Databricks workspace's legacy
        # endpoint vs its Unity model service): the body names the member's own.
        if (pool.provider_model_id and info.provider_model_id != pool.provider_model_id
                and isinstance(json, dict) and json.get("model") == pool.provider_model_id):
            body = {**json, "model": info.provider_model_id}
        return info, *wired, body

    others = _pool_failover_candidates(pool, exclude=exclude_providers)
    # When retrying after a failed attempt on ``provider`` (in ``exclude_providers``),
    # prefer untried healthy pool members first; if none are resolvable, fall back
    # to retrying ``provider`` itself.
    if provider in exclude_providers:
        preferred = [c for c in others if not is_tripped(c) and candidate_route(c) is not None]
        if preferred:
            candidates = [*preferred, provider, *(c for c in others if c not in preferred)]
        else:
            candidates = [provider, *others]
    else:
        candidates = [provider, *others]
    resp = None
    last_error = None
    previous = provider
    try:
        for index, candidate in enumerate(candidates):
            await _raise_if_disconnected(request)
            cand_endpoint, cand_headers, cand_json = endpoint, headers, json
            if candidate != provider:
                # Resolve just in time: a concurrent OAuth refresh/config reload
                # may have changed this workspace while the primary was running.
                route = candidate_route(candidate)
                if route is None:
                    continue
                info, cand_endpoint, cand_headers, cand_json = route
                ctx = getattr(request.state, "ledger_ctx", None) if request is not None else None
                if isinstance(ctx, dict):
                    ctx["provider"] = candidate
                    if pool is not None and pool.provider_model_id:
                        ctx["provider_model_id"] = info.provider_model_id  # the upstream id this member serves
                if resp is not None:
                    # No need to drain an error body on a discarded route.
                    await resp.aclose()
                    resp = None
                log.warning(
                    "pool-failover: %s → workspace %r after failure on %r",
                    pool.model_key, candidate, previous,
                )
            elif index:
                ctx = getattr(request.state, "ledger_ctx", None) if request is not None else None
                if isinstance(ctx, dict):
                    ctx["provider"] = provider
                    if pool is not None and pool.provider_model_id:
                        ctx["provider_model_id"] = pool.provider_model_id
            backups = [backup for backup in candidates[index + 1:]
                       if backup == provider or candidate_route(backup) is not None]
            has_backup = bool(backups)
            # A resolvable but tripped workspace is a last resort, not a
            # reason to take retry attempts away from this healthy member.
            fast_failover = any(not is_tripped(backup) for backup in backups)
            previous = candidate
            try:
                resp = await send(
                    client, cand_endpoint, json=cand_json, headers=cand_headers,
                    provider=candidate, request=request, fast_failover=fast_failover,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not has_backup or not _is_retryable_exception(exc):
                    raise
                last_error = exc
                continue
            if not has_backup or not _pool_eligible_status(resp.status_code):
                if request is not None:
                    request.state.served_provider = candidate
                result, resp = resp, None  # transfer ownership to the caller
                return result
        # All remaining backups may have disappeared during an in-flight send.
        if resp is not None:
            if request is not None:
                request.state.served_provider = previous
            result, resp = resp, None
            return result
        raise last_error
    finally:
        if resp is not None:
            await resp.aclose()


# Statuses that reject the request itself, which the standard route would reject alike.
_SPOT_REQUEST_ERRORS = frozenset({400, 413, 422})


@dataclass(frozen=True)
class SpotFallback:
    """A profile's prefer_spot execution: the spot route and the route it is a tier of."""

    spot_model: str
    spot_upstream_id: str
    model: str
    upstream_id: str


def _spot_fallback_for(request: Request | None, json: dict) -> SpotFallback | None:
    spot = getattr(request.state, "spot_fallback", None) if request is not None else None
    return spot if isinstance(spot, SpotFallback) and json.get("model") == spot.spot_upstream_id else None


async def _send_spot_first(
    send,
    client: httpx.AsyncClient,
    endpoint: str,
    *,
    json: dict,
    headers: dict,
    provider: str,
    request: Request,
    spot: SpotFallback,
) -> httpx.Response:
    """One best-effort attempt on the spot route, then the route it is a tier of.

    Spot capacity can fall to zero (503) or be rate limited (429): that is the
    tier working as sold, not the provider failing. So the attempt is not
    retried and, like every spot request, never waits for or charges the
    provider's circuit (:func:`_is_spot_upstream`). Any spot failure before a
    response starts (a status, a transport error, or an account without spot)
    produced no output, so the request moves to the standard route (validated to
    share the endpoint, credential and capabilities, src/profiles.py) with its
    normal retries; only a request the standard route would reject alike is
    answered as is. A stream that has started is never replayed.
    """
    try:
        resp = await send(
            client, endpoint, json=json, headers=headers, provider=provider,
            request=request, fast_failover=True,
        )
    except Exception as exc:
        if not _is_retryable_exception(exc):
            raise
        reason = f"transport {type(exc).__name__}"
    else:
        if resp.status_code == 200 or resp.status_code in _SPOT_REQUEST_ERRORS:
            return resp
        reason = f"spot status {resp.status_code}"
        await resp.aclose()
    log.warning("spot-fallback: %s -> %s after %s", spot.spot_model, spot.model, reason)
    request.state.spot_fallback_used = spot
    ctx = getattr(request.state, "ledger_ctx", None)
    if isinstance(ctx, dict):  # the ledger prices and names the route that served the request
        ctx.update(model=spot.model, provider_model_id=spot.upstream_id)
    return await send(
        client, endpoint, json={**json, "model": spot.upstream_id}, headers=headers,
        provider=provider, request=request,
    )


async def _retry_post_with_model_fallback(
    client: httpx.AsyncClient,
    endpoint: str,
    *,
    json: dict,
    headers: dict,
    provider: str = "",
    request: Request | None = None,
    pool: PoolContext | None = None,
) -> httpx.Response:
    spot = _spot_fallback_for(request, json)
    if spot is not None:
        return await _send_spot_first(
            _retry_post, client, endpoint, json=json, headers=headers,
            provider=provider, request=request, spot=spot,
        )
    resp = await _send_with_pool(
        _retry_post, client, endpoint,
        json=json, headers=headers, provider=provider, request=request,
        pool=_pool_ctx(pool, request, provider),
    )

    requested_model = json.get("model", "")
    if not requested_model:
        return resp

    body_text = ""
    if resp.status_code != 200:
        try:
            body = await resp.aread()
        finally:
            await resp.aclose()
        body_text = body.decode(errors="replace")

    if request is not None and getattr(request.state, "disable_model_fallback", False):
        return resp
    decision = fallback_after_error(requested_model, resp.status_code, body_text)
    if not decision:
        return resp

    await resp.aclose()
    retry_json = dict(json)
    retry_json["model"] = decision.fallback_model
    log.warning(
        "model-fallback: retrying %s with %s after %s",
        requested_model, decision.fallback_model, decision.reason,
    )
    return await _retry_post(
        client, _fallback_endpoint(endpoint, requested_model, decision.fallback_model),
        json=retry_json, headers=headers, provider=provider, request=request,
    )


async def _retry_send_stream_with_model_fallback(
    client: httpx.AsyncClient,
    endpoint: str,
    *,
    json: dict,
    headers: dict,
    provider: str = "",
    request: Request | None = None,
    pool: PoolContext | None = None,
    exclude_providers: set[str] | frozenset[str] = frozenset(),
) -> httpx.Response:
    spot = _spot_fallback_for(request, json)
    if spot is not None:
        return await _send_spot_first(
            _retry_send_stream, client, endpoint, json=json, headers=headers,
            provider=provider, request=request, spot=spot,
        )
    resp = await _send_with_pool(
        _retry_send_stream, client, endpoint,
        json=json, headers=headers, provider=provider, request=request,
        pool=_pool_ctx(pool, request, provider),
        exclude_providers=exclude_providers,
    )

    requested_model = json.get("model", "")
    if not requested_model:
        return resp

    body_text = ""
    if resp.status_code != 200:
        try:
            body = await resp.aread()
        finally:
            await resp.aclose()
        body_text = body.decode(errors="replace")

    if request is not None and getattr(request.state, "disable_model_fallback", False):
        return resp
    decision = fallback_after_error(requested_model, resp.status_code, body_text)
    if not decision:
        return resp

    await resp.aclose()
    retry_json = dict(json)
    retry_json["model"] = decision.fallback_model
    log.warning(
        "model-fallback: retrying %s with %s after %s",
        requested_model, decision.fallback_model, decision.reason,
    )
    return await _retry_send_stream(
        client, _fallback_endpoint(endpoint, requested_model, decision.fallback_model),
        json=retry_json, headers=headers, provider=provider, request=request,
    )
