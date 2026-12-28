"""Model Gateway — OpenAI + Anthropic API across cloud backends.

Presents the same dual API contract on port 9111:
  /v1/chat/completions  (OpenAI format — passthrough with auth injection)
  /v1/messages          (Anthropic format — translate to OpenAI, forward, translate back)
  /v1/models            (list routable models)
  /health               (health check)
"""

import asyncio
import contextlib
import base64
import copy
import hashlib
import io
import json
import logging
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse

from src.admin import router as admin_router
from src.auth import require_client_auth, require_consumer_auth, validate_credential_separation
from src.errors import safe_media_error, upstream_error, upstream_error_openai
from src.providers import effective_model_inventory, list_available_models, list_models as list_routable_models, model_availability, pricing_for, pricing_status_for, provider_quirks, resolve, retirement_redirect, base_model_route, snapshot_registry as snapshot_provider_registry
from src.upstream import (
    PoolContext,
    SpotFallback,
    _retry_post,
    _retry_post_with_model_fallback,
    _retry_send_stream,
    _retry_send_stream_with_model_fallback,
)
from src.reasoning import reasoning_alias_text
from src.request_options import apply_openrouter_routing, normalize_token_limit, upstream_auth_headers
from src.responses import chat_to_responses, responses_result_events, responses_to_chat, translate_responses_stream
from src.signature_cache import store_from_extra_content
from src.streaming import _flatten_list_content, translate_stream
from src.translator import anthropic_to_openai, anthropic_to_openai_chat, openai_chat_to_anthropic, openai_to_anthropic
from src import alerts, audio, catalog, chatgpt_auth, chatgpt_responses, config_io, cost_limits, custom_providers, signature_cache, discovery, federation, inflight, ledger, local_runtime, media, profiles, providers, reasoning_tiers, recommendations
from src.usage import (
    anthropic_usage_to_openai_chat as convert_anthropic_usage_to_openai_chat,
    anthropic_usage_to_responses,
    extract_usage,
    estimate_cost,
    usage_has_ledger_data,
    usage_was_reported,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("model-gateway")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _stream_error_event(message: str) -> str:
    return _sse(
        "error",
        {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": message,
            },
        },
    )


class _RequestBodyTooLarge(Exception):
    pass


async def _read_json_body_bounded(request: Request) -> dict:
    """Read one JSON object without buffering an unbounded request body."""
    content_length = request.headers.get("content-length", "").strip()
    if content_length:
        try:
            if int(content_length) > MODEL_GATEWAY_MAX_REQUEST_BODY_BYTES:
                raise _RequestBodyTooLarge
        except ValueError:
            pass
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MODEL_GATEWAY_MAX_REQUEST_BODY_BYTES:
            raise _RequestBodyTooLarge
        raw.extend(chunk)
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise ValueError("JSON body must be an object")
    return body


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Validate routing policy, initialize state, and start background services."""
    _warn_removed_vision_fallback_env()
    validate_credential_separation()
    migrated_backups = config_io.migrate_legacy_backups()
    if migrated_backups:
        log.info("migrated %s legacy config/catalog backup entries out of logs", migrated_backups)
    # Keep a last-known-good registry loaded so a rejected admin reload can
    # restore live routing even when no model request has arrived yet.
    snapshot_provider_registry()
    try:
        ledger.init()
        log.info("ledger ready at %s", ledger.ledger_path())
    except Exception as exc:  # noqa: BLE001
        log.warning("ledger init failed (ledger disabled): %s", exc)
    # Best-effort catalog regeneration (no-op unless config.yaml has exports:).
    # In-process so it runs on every deploy layout, not just launchers that
    # call scripts/export_catalogs.py themselves.
    from src.admin import _regenerate_catalogs, migrate_catalog
    from src.config_lock import config_write_lock
    try:
        # Curated models load by reference; retire copies older releases made. Never wait for
        # a config writer (local AI setup holds the lock while it restarts this gateway): a
        # busy lock skips the migration until the next start.
        with config_write_lock(config_io.CONFIG_PATH, blocking=False):
            migrate_catalog()
    except Exception as exc:  # noqa: BLE001 — a failed migration must not stop the gateway
        log.warning("catalog migration failed or skipped: %s", exc)
    log.info("catalog exports: %s", await _regenerate_catalogs())
    discovery.refresh()
    await federation.start()
    from src.admin import sync_local_ai_pins_soon, watch_directory, watch_local_ai
    local_ai_watch = asyncio.create_task(watch_local_ai())
    directory_watch = asyncio.create_task(watch_directory())
    sync_local_ai_pins_soon()  # e.g. after an upgrade that started pinning
    try:
        yield
    finally:
        for task in (local_ai_watch, directory_watch):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await federation.stop()


# The gateway is reachable through LAN, tailnet, and Cloudflare ingress; do not
# publish an unauthenticated route/schema inventory.
app = FastAPI(
    title="Model Gateway",
    lifespan=_lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.include_router(admin_router)
app.include_router(media.router)
app.include_router(audio.router)

DEFAULT_FIREWORKS_IMAGE_MAX_BYTES = 1_000_000
DEFAULT_FIREWORKS_IMAGE_MAX_DIMENSION = 1600
DEFAULT_FIREWORKS_IMAGE_TOTAL_MAX_BYTES = 8_000_000
STREAM_READ_TIMEOUT_SECONDS = int(os.environ.get("MODEL_GATEWAY_STREAM_READ_TIMEOUT_SECONDS", "900"))
# Retries when an upstream stream ends with finish_reason="error" before any output.
STREAM_FINISH_ERROR_RETRIES = int(os.environ.get("MODEL_GATEWAY_STREAM_FINISH_ERROR_RETRIES", "2"))
MODEL_GATEWAY_MAX_REQUEST_BODY_BYTES = 64_000_000
# A text-only model gets this note in place of each image. It matches Pi's own
# placeholder, so a conversation reads the same whichever side omitted it.
IMAGE_OMITTED_NOTE = "(image omitted: model does not support images)"
# Settings of the removed image helpers; they are ignored.
REMOVED_VISION_FALLBACK_ENV = (
    "GATEWAY_VISION_FALLBACK",
    "GATEWAY_VISION_FALLBACK_LOCAL",
    "GATEWAY_VISION_FALLBACK_CLOUD",
    "GATEWAY_VISION_FALLBACK_MODE",
    "GATEWAY_VISION_FALLBACK_MAX_IMAGES",
    "GATEWAY_VISION_OBSERVATION_CACHE_TTL_SECONDS",
    "GATEWAY_VISION_EXTRACTION_TOTAL_TIMEOUT_SECONDS",
)


def _warn_removed_vision_fallback_env() -> None:
    configured = [name for name in REMOVED_VISION_FALLBACK_ENV if os.environ.get(name, "").strip()]
    if configured:
        log.warning(
            "ignoring %s: image helpers were removed; text-only models receive %r in place of images",
            ", ".join(configured), IMAGE_OMITTED_NOTE,
        )


def _session_affinity_id(request: Request) -> str:
    """Derive a stable affinity ID for Fireworks x-session-affinity.

    Fireworks caches prompts per-replica; the x-session-affinity header pins
    requests to the same replica so repeated prefixes hit the cache.

    We hash the API key so ALL requests from the same account land on the
    same replica. This means a new Claude Code session benefits from the
    cache warmed by the previous session (the system prompt / tool defs
    are identical). Using per-session IDs would mean every new session
    starts with a cold cache.
    """
    api_key = getattr(request.state, "api_key", "")
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def _forward_headers(request: Request, protocol: str = "openai", provider: str = "") -> dict:
    """Build headers for outbound request to upstream provider.

    Includes Authorization and x-session-affinity for Fireworks prompt caching.
    Uses x-api-key + anthropic-version for Anthropic native API.
    """
    quirks = provider_quirks(provider) if protocol == "anthropic" else ()
    headers = upstream_auth_headers(request.state.api_key, protocol, quirks)
    if protocol != "anthropic" and provider == "fireworks":
        headers["x-session-affinity"] = _session_affinity_id(request)
    return headers


def _error(status: int, error_type: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "type": "error",
            "error": {"type": error_type, "message": message},
        },
    )


def _error_openai(status: int, error_type: str, message: str) -> JSONResponse:
    """OpenAI-shaped error envelope for OpenAI-native routes (/v1/responses)."""
    return JSONResponse(
        status_code=status,
        content={"error": {"type": error_type, "message": message}},
    )


def _responses_only_error_message(model: str, route: str = "/v1/responses") -> str:
    """Client-facing error for models the gateway serves via Responses only."""
    return (
        f"Model '{model}' is served through the OpenAI Responses API only; "
        f"send requests to POST {route}. Its upstream model rejects function "
        "tools on the Chat Completions API."
    )


def _chat_only_message(model: str, route: str) -> str:
    """Client-facing error for a ChatGPT plan route on Anthropic Messages."""
    return (f"Model '{model}' runs on a ChatGPT plan and is served only through POST /v1/chat/completions "
            f"and POST /v1/responses, not {route}")


_NON_CHAT_ROUTES = {
    "image": ("generates images", "/v1/images/generations"),
    "video": ("generates videos", "/v1/videos"),
    "stt": ("transcribes speech", "/v1/audio/transcriptions"),
    "tts": ("generates speech", "/v1/audio/speech"),
}


def _non_chat_model_message(model: str, info) -> str | None:
    """Why a chat endpoint cannot serve ``model``: it is a media or audio model (ADR 0004)."""
    modality = getattr(info, "modality", "chat")
    if modality == "chat":
        return None
    what, route = _NON_CHAT_ROUTES[modality]
    return f"Model '{model}' {what}, not chat; send requests to POST {route}"


def _model_error_message(model: str) -> str:
    availability = model_availability(model)
    if availability.get("reason") == "model_not_found":
        return f"Model '{model}' not found in gateway"
    reason = availability.get("reason") or "unavailable"
    detail = availability.get("message") or "not locally available"
    return f"Model '{model}' is unavailable ({reason}): {detail}"


def _peer_forward_error(path: str, exc: HTTPException) -> JSONResponse:
    """Return structural/auth peer failures in the target API's envelope."""
    error_type = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
    message = str(exc.detail)
    if path == "/v1/messages":
        return _error(exc.status_code, error_type, message)
    return _error_openai(exc.status_code, error_type, message)


def _require_model_request_auth(request: Request, path: str) -> JSONResponse | None:
    """Authenticate either a direct client request or a one-hop peer request."""
    manager = federation.manager()
    if manager.has_forwarding_headers(request):
        try:
            validate_credential_separation()
            manager.authenticate_forwarded_request(request)
        except HTTPException as exc:
            return _peer_forward_error(path, exc)
        except (OSError, UnicodeError, ValueError):
            return _peer_forward_error(
                path,
                HTTPException(status_code=503, detail="model-gateway authentication is misconfigured"),
            )
    else:
        # Preserve the ordinary direct-client authentication contract, including
        # its existing FastAPI {detail} error response.
        require_client_auth(request)
    return None


def _profile_inference_error(path: str, error: profiles.ProfileError) -> JSONResponse:
    error_type = "authentication_error" if error.status == 401 else "invalid_request_error"
    if error.status >= 500:
        error_type = "api_error"
    detail = {"type": error_type, "code": error.code, "message": error.message}
    if path == "/v1/messages":
        return JSONResponse(
            status_code=error.status,
            content={"type": "error", "error": detail},
        )
    return JSONResponse(status_code=error.status, content={"error": detail})


def _apply_profile_defaults(body: dict, defaults: dict, protocol: str) -> None:
    if "temperature" in defaults and "temperature" not in body:
        body["temperature"] = defaults["temperature"]
    if "max_output_tokens" in defaults:
        if protocol == "openai_responses":
            if "max_output_tokens" not in body:
                body["max_output_tokens"] = defaults["max_output_tokens"]
        elif protocol == "anthropic_messages":
            if "max_tokens" not in body:
                body["max_tokens"] = defaults["max_output_tokens"]
        elif not any(key in body for key in ("max_tokens", "max_completion_tokens")):
            body["max_tokens"] = defaults["max_output_tokens"]
    # A requested reasoning tier is the client's own choice, so the profile's level yields to it.
    if "reasoning_effort" in defaults and _requested_reasoning_tier(body) is None and not any(
        key in body for key in ("reasoning_effort", "reasoning", "thinking", "output_config")
    ):
        if protocol == "openai_responses":
            body["reasoning"] = {"effort": defaults["reasoning_effort"]}
        else:
            body["reasoning_effort"] = defaults["reasoning_effort"]


def _prepare_profile_execution(
    request: Request,
    path: str,
    body: dict,
    *,
    protocol: str,
    has_image: bool,
) -> JSONResponse | None:
    """Authorize a selector or enforce a consumer principal's direct-route grant."""
    model = body.get("model")
    inbound_source = getattr(request.state, "federation_source", None)
    if profiles.is_selector(model):
        if inbound_source:
            return _profile_inference_error(
                path,
                profiles.ProfileError(403, "profile_federation_denied", "Profile selectors cannot be invoked through federation"),
            )
        identity = getattr(request.state, "auth_identity", None)
        principal = getattr(identity, "principal", None)
        if principal is None:
            return _profile_inference_error(
                path,
                profiles.ProfileError(401, "consumer_credential_required", "A consumer credential is required for profile invocation"),
            )
        try:
            namespace, _profile_id = profiles.parse_selector(model)
            if namespace not in principal.namespaces or "profiles:invoke" not in principal.permissions:
                raise profiles.ProfileError(403, "profile_access_denied", "Consumer principal is not authorized for this profile")
            execution = profiles.resolve_execution(model, protocol=protocol, has_image=has_image)
        except profiles.ProfileError as exc:
            return _profile_inference_error(path, exc)
        body["model"] = execution.model
        _apply_profile_defaults(body, execution.defaults, protocol)
        request.state.disable_model_fallback = True
        request.state.profile_execution = execution
        if execution.fallback_model:
            spot_info, fallback_info = resolve(execution.model), resolve(execution.fallback_model)
            same_wire = spot_info is not None and fallback_info is not None and (
                (spot_info.provider, spot_info.base_url, spot_info.api_key, spot_info.protocol)
                == (fallback_info.provider, fallback_info.base_url, fallback_info.api_key, fallback_info.protocol))
            if same_wire:
                # The fallback reuses spot's prepared request, endpoint and headers (src/upstream.py).
                request.state.spot_fallback = SpotFallback(
                    spot_model=execution.model,
                    spot_upstream_id=spot_info.provider_model_id,
                    model=execution.fallback_model,
                    upstream_id=fallback_info.provider_model_id,
                )
            else:  # never spot without its fallback: run the route itself
                body["model"] = execution.fallback_model
        return None

    identity = getattr(request.state, "auth_identity", None)
    principal = getattr(identity, "principal", None)
    if principal is not None and not principal.allow_direct_models:
        return _profile_inference_error(
            path,
            profiles.ProfileError(403, "direct_model_access_denied", "Consumer principal is not authorized to invoke direct models"),
        )
    if principal is not None and principal.models is not None:
        # Checked before any redirect, resolution, federation forward or availability
        # error, so a name the credential may not use reveals nothing about it
        # (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 1).
        successor = retirement_redirect(model) if isinstance(model, str) else None
        if not _direct_model_permitted(request, model) or (
            successor is not None and not _direct_model_permitted(request, successor)
        ):
            return _profile_inference_error(
                path,
                profiles.ProfileError(403, "direct_model_access_denied", "Consumer principal is not authorized to invoke this model"),
            )
        # Configured model fallbacks name upstream ids, not catalog models, so they cannot be checked.
        request.state.disable_model_fallback = True
    return None


def _model_allowlist(request: Request):
    """The consumer principal whose ``models`` allowlist limits this request, if any."""
    principal = getattr(getattr(request.state, "auth_identity", None), "principal", None)
    return principal if principal is not None and principal.models is not None else None


def _direct_model_permitted(request: Request, model: object) -> bool:
    principal = _model_allowlist(request)
    return principal is None or providers.direct_model_permitted(model, principal.models, principal.namespaces)


def _provider_permitted(request: Request, provider: str) -> bool:
    """Whether this caller may use ``provider``: its config's ``consumers`` list, when set,
    names the consumers allowed (an admin key is the owner). A federation peer never
    reaches a ChatGPT plan, which is the owner's own."""
    if provider == chatgpt_auth.PROVIDER and getattr(request.state, "federation_source", None):
        return False
    return providers.consumer_permitted(getattr(request.state, "auth_identity", None), provider)


def _resolve_for(request: Request, model: object):
    """``resolve(model)``, except that a trusted_local profile's peer route is never resolved here
    (it is forwarded), and the local federation path takes only loopback oMLX."""
    execution = getattr(request.state, "profile_execution", None)
    if (execution is not None and execution.locality == "trusted_local"
            and federation.manager().trusted_local_row(model) is not None):
        return None
    if isinstance(model, str) and model in local_runtime.MODELS and _model_allowlist(request) is not None:
        # resolve() serves a local AI model this Mac lacks by another route of its base model; a
        # credential that listed only this model's name may not use that route (ADR 0003 section 1).
        successor = base_model_route(model)
        if successor is not None and not _direct_model_permitted(request, successor):
            return None
    info = resolve(model)
    if info is not None and not _provider_permitted(request, info.provider):
        log.warning("Provider %r refused for this caller (model %r)", info.provider, model)
        return None
    if info is not None and getattr(request.state, "federation_local", False):
        try:
            profiles._effective_endpoint_binding(model, locality="local_only")
        except profiles.ProfileError:
            return None
        if catalog.canonical_provider(info.provider) != "omlx":
            return None
    return info


async def _install_on_demand(request: Request, path: str, model: object) -> JSONResponse | None:
    """With no route here or on a trusted peer, a model the owner lets requests install
    (``local_ai.auto_install``) starts installing; the request is answered at once with 503 and
    Retry-After, never held (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 5)."""
    if not isinstance(model, str) or getattr(request.state, "profile_execution", None) is not None:
        return None
    # Only a model this gateway has no entry for: a disabled or hidden one stays as it is.
    if model_availability(model).get("reason") != "model_not_found" or not _direct_model_permitted(request, model):
        return None
    try:
        local = await run_in_threadpool(local_runtime.on_demand_model, model, providers._load_config())
    except Exception:  # noqa: BLE001 — the request then fails as not found
        return None
    if local is None:
        return None
    principal = _model_allowlist(request) or getattr(getattr(request.state, "auth_identity", None), "principal", None)
    outcome = await run_in_threadpool(local_runtime.request_install, local,
                                      requester=getattr(principal, "credential_id", ""))
    response = _profile_inference_error(path, profiles.ProfileError(503, outcome.code, str(outcome)))
    if outcome.retry_after is not None:
        response.headers["Retry-After"] = str(outcome.retry_after)
    return response


def _validate_inbound_peer_model(request: Request, path: str, model: object) -> JSONResponse | None:
    if not getattr(request.state, "federation_source", None):
        return None
    try:
        federation.manager().validate_inbound_direct_model(model)
    except HTTPException as exc:
        return _peer_forward_error(path, exc)
    if getattr(request.state, "federation_local", False) and not (
            model_availability(model).get("available") and _local_route(model, profiles._inventory_by_name())):
        # Exactly the model asked for, available here and local; never anything it could be rerouted to.
        return _peer_forward_error(path, HTTPException(status_code=409, detail="model is not served locally here"))
    return None


async def _forward_imported_if_known(request: Request, path: str, body: dict) -> Response | None:
    """Relay an exact namespaced import, or (with no route here) a name a trusted-local peer
    serves locally (ADR 0003 section 4), to its direct owner."""
    model = body.get("model")
    # A known-but-disabled/unconfigured local route still owns its identifier;
    # federation is considered only when local resolution truly has no entry.
    if isinstance(model, str) and model_availability(model).get("reason") != "model_not_found":
        return None
    manager = federation.manager()
    execution = getattr(request.state, "profile_execution", None)
    if execution is not None:
        # A trusted_local profile's peer route always goes to the peer's local-only path.
        route = manager.resolve_imported(model)
        if route is not None and execution.locality == "trusted_local":
            route = federation.ImportedRoute(route.owner_node, route.direct_model_id, route.peer, local=True)
    else:
        route = manager.resolve_imported(model) or manager.trusted_local_route(model)
        if route is None and isinstance(model, str) and model in local_runtime.MODELS:
            # A local AI model this Mac has not installed: a trusted peer's model of its base, unless
            # the caller may use only the model it named.
            base = local_runtime.MODELS[model].catalog.get("base_model")
            if _direct_model_permitted(request, base):
                route = manager.trusted_local_route(base)
    if route is None:
        return None
    request.state.ledger_ctx = {
        "model": route.route_id,
        "provider": f"federation:{route.owner_node}",
        "provider_model_id": route.direct_model_id,
        "is_stream": body.get("stream") is True,
    }
    # Place a tier here, once: the peer gets a concrete level, never a tier it might read differently.
    _place_reasoning_tier(request, body, *_imported_reasoning_inputs(manager.imported_model(route)))
    return await manager.forward(request, path, body, route)


# Models that reject thinking.type "enabled" (checked against the live API).
ADAPTIVE_THINKING_ANTHROPIC_MODELS = {
    "claude-fable-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
}


def _uses_adaptive_anthropic_thinking(provider_model_id: str) -> bool:
    # Databricks names its built-in models as Unity services or legacy serving
    # endpoints. Do not strip arbitrary catalog/schema prefixes from custom IDs.
    model = provider_model_id.removeprefix("system.ai.").removeprefix("databricks-")
    return model in ADAPTIVE_THINKING_ANTHROPIC_MODELS


def _legacy_anthropic_budget_effort(budget: int | None) -> str:
    """Preserve the historical enabled-budget mapping for adaptive Claude."""
    return "high" if budget and budget >= 10000 else "medium" if budget else "high"


def _normalize_anthropic_adaptive_thinking(body: dict, info) -> None:
    """Use Anthropic's adaptive thinking shape for Fable and newer Opus models."""
    if not _uses_adaptive_anthropic_thinking(info.provider_model_id):
        return
    thinking_param = body.get("thinking")
    if not isinstance(thinking_param, dict):
        return
    if thinking_param.get("type") == "enabled":
        body["thinking"] = {"type": "adaptive"}
        explicit_effort = _normalize_effort((body.get("output_config") or {}).get("effort"))
        budget = thinking_param.get("budget_tokens")
        effort = explicit_effort or _legacy_anthropic_budget_effort(budget)
        body["output_config"] = {"effort": effort}
    elif thinking_param.get("type") == "disabled":
        body["thinking"] = {"type": "adaptive"}
        body["output_config"] = {"effort": "low"}


def _upstream_endpoint(info, default_suffix: str) -> str:
    """Build the upstream URL for a request.

    Most providers want base_url + a fixed suffix ("/chat/completions" or
    "/messages"). Providers whose base_url is already a complete invocation
    URL (config ``endpoint_style: invocations``) set endpoint_suffix="".
    """
    suffix = getattr(info, "endpoint_suffix", None)
    if suffix is None:
        suffix = default_suffix
    provider = getattr(info, "provider", "")
    if custom_providers.is_custom(provider):
        # An owner-added destination is re-checked, so DNS can't later point it inward.
        block = providers._effective_provider_config(providers._load_config(), provider)
        if custom_providers.is_managed(block):
            try:
                custom_providers.recheck(provider, block)
            except custom_providers.CustomProviderError as exc:
                raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return f"{info.base_url}{suffix}"


def _maybe_stream_options(req: dict, info) -> None:
    """Set stream_options.include_usage unless the provider rejects it.

    Providers with the ``no_stream_options`` quirk (config-driven) return
    400 for OpenAI's stream_options flag; pop it for those instead.
    """
    if "no_stream_options" in getattr(info, "quirks", frozenset()):
        req.pop("stream_options", None)
        return
    req["stream_options"] = {"include_usage": True}


def _remap_max_tokens_for_provider(req: dict, provider: str) -> None:
    """Remap max_tokens → max_completion_tokens for OpenAI models.

    OpenAI's gpt-5.x models reject max_tokens; they require max_completion_tokens.
    Other providers (Fireworks, Google, ZhipuAI) still use max_tokens.
    """
    if provider != "openai":
        return
    if "max_tokens" in req:
        req["max_completion_tokens"] = req.pop("max_tokens")


def _merge_instruction(prefix: str, existing: str) -> str:
    prefix = (prefix or "").strip()
    existing = (existing or "").strip()
    if not prefix:
        return existing
    if not existing:
        return prefix
    if prefix in existing:
        return existing
    return f"{prefix}\n\n{existing}"


def _inject_openai_system_instruction(req: dict, instruction: str) -> None:
    if not instruction:
        return
    messages = req.get("messages")
    if not isinstance(messages, list):
        req["messages"] = [{"role": "system", "content": instruction}]
        return
    for msg in messages:
        if msg.get("role") == "system" and isinstance(msg.get("content"), str):
            msg["content"] = _merge_instruction(instruction, msg["content"])
            return
    messages.insert(0, {"role": "system", "content": instruction})


def _inject_anthropic_system_instruction(req: dict, instruction: str) -> None:
    if not instruction:
        return
    system = req.get("system")
    if isinstance(system, str):
        req["system"] = _merge_instruction(instruction, system)
        return
    if isinstance(system, list):
        existing = " ".join(
            block.get("text", "")
            for block in system
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        req["system"] = _merge_instruction(instruction, existing)
        return
    req["system"] = instruction


def _inject_responses_instruction(req: dict, instruction: str) -> None:
    if not instruction:
        return
    existing = req.get("instructions")
    if isinstance(existing, str):
        req["instructions"] = _merge_instruction(instruction, existing)
    else:
        req["instructions"] = instruction


def _is_openrouter_gemini(info) -> bool:
    return (
        getattr(info, "provider", "") == "openrouter"
        and (getattr(info, "provider_model_id", "") or "").startswith("google/gemini")
    )


def _is_google_provider(info) -> bool:
    provider = getattr(info, "provider", "") or ""
    return bool(provider) and catalog.canonical_provider(provider) == "google"


def _needs_gemini_thought_signatures(info) -> bool:
    """Return True when the upstream route expects Gemini thought signatures."""
    if getattr(info, "protocol", "") == "anthropic":
        return False
    quirks = getattr(info, "quirks", frozenset()) or frozenset()
    return (
        "gemini_thought_signatures" in quirks
        or _is_google_provider(info)
        or _is_openrouter_gemini(info)
    )


# Chat Completions upstreams that use prompt_cache_key; any other may refuse a field it doesn't
# know, so it is dropped for them (the ChatGPT plan reads it earlier, in src/chatgpt_ws.py).
_PROMPT_CACHE_KEY_PROVIDERS = frozenset({"openai", "openrouter"})


def _drop_unused_prompt_cache_key(req: dict, info) -> None:
    if catalog.canonical_provider(getattr(info, "provider", "")) not in _PROMPT_CACHE_KEY_PROVIDERS:
        req.pop("prompt_cache_key", None)


def _strip_fireworks_unsupported_message_fields(req: dict, info) -> None:
    """Remove OpenAI/Pi metadata that Fireworks rejects as extra inputs."""
    if getattr(info, "provider", "") != "fireworks":
        return

    removed = 0
    for key in ("prompt_cache_key", "prompt_cache_retention"):
        if key in req:
            req.pop(key, None)
            removed += 1

    messages = req.get("messages")
    if not isinstance(messages, list):
        if removed:
            log.info("Fireworks request cleanup: stripped %d unsupported field(s)", removed)
        return

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for key in ("reasoning", "reasoning_content", "reasoning_details"):
            if key in msg:
                msg.pop(key, None)
                removed += 1
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if isinstance(tool_call, dict) and "extra_content" in tool_call:
                    tool_call.pop("extra_content", None)
                    removed += 1
    if removed:
        log.info("Fireworks request cleanup: stripped %d unsupported field(s)", removed)


# OpenAI's reasoning models take sampling controls only with reasoning off (effort "none"); with
# any other effort they refuse every value but the default: "Unsupported parameter: 'temperature'"
# on Responses, "does not support 0.2" on Chat Completions (checked 2026-12-01). With no effort
# sent, the model's default decides: gpt-5.1, 5.2 and 5.4 default to none and take them, later
# models (gpt-5.5 on, every gpt-6) reason and refuse them; the catalog marks the first kind with
# the reasoning_off_by_default quirk. A profile default such as temperature 0.2 failed every
# request to the second kind, so the gateway drops these rather than send a request OpenAI refuses.
_OPENAI_REASONING_SAMPLING_FIELDS = ("temperature", "top_p")


def _drop_openai_reasoning_sampling(req: dict, info, effort: object) -> None:
    """Remove sampling controls an OpenAI reasoning model refuses at reasoning ``effort``.

    ``effort`` is the upstream effort the request carries (None when it sends none). A reasoning
    row (one that declares ``thinking``) of unknown default loses them: a dropped sampling hint is
    better than a refused request. A row without ``thinking`` is treated as not reasoning.
    """
    if getattr(info, "provider", "") != "openai" or not getattr(info, "thinking", ""):
        return
    effort = effort if isinstance(effort, str) else None
    if effort == "none" or (effort is None and "reasoning_off_by_default" in getattr(info, "quirks", ())):
        return
    dropped = [key for key in _OPENAI_REASONING_SAMPLING_FIELDS if req.pop(key, None) is not None]
    if dropped:
        log.info("OpenAI reasoning model %s: dropped %s (taken only with reasoning effort none)",
                 getattr(info, "provider_model_id", ""), ", ".join(dropped))


def _responses_effort(req: dict) -> object:
    reasoning = req.get("reasoning")
    return reasoning.get("effort") if isinstance(reasoning, dict) else None


def _apply_openai_request_quirks(req: dict, info) -> str | None:
    """Apply declarative OpenAI-compatible request fixes.

    Returns a client-facing validation message when the request cannot be made
    compatible without changing its meaning. Quirks may be set per provider or
    per model, so onboarding a new compatible API does not require a new code
    branch for that provider.
    """
    quirks = getattr(info, "quirks", frozenset())

    if "force_reasoning_effort_max" in quirks:
        _strip_reasoning_controls(req)
        req.pop("reasoning", None)
        req["reasoning_effort"] = "max"

    normalize_token_limit(req, quirks)

    apply_openrouter_routing(req, quirks)

    if "drop_fixed_sampling_fields" in quirks:
        for key in ("temperature", "top_p", "n", "presence_penalty", "frequency_penalty"):
            req.pop(key, None)

    if "named_tool_choice_as_required" in quirks:
        tool_choice = req.get("tool_choice")
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            function_choice = tool_choice.get("function")
            function_name = function_choice.get("name") if isinstance(function_choice, dict) else None
            tools = req.get("tools")
            if not isinstance(function_name, str) or not function_name or not isinstance(tools, list):
                return "The requested named function must appear exactly once in tools."
            matching_tools = [
                tool
                for tool in tools
                if isinstance(tool, dict)
                and tool.get("type") == "function"
                and isinstance(tool.get("function"), dict)
                and tool["function"].get("name") == function_name
            ]
            if len(matching_tools) != 1:
                return "The requested named function must appear exactly once in tools."
            req["tools"] = matching_tools
            req["tool_choice"] = "required"

    if "inline_image_urls_only" in quirks:
        messages = req.get("messages")
        if isinstance(messages, list):
            for message in messages:
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, list):
                    continue
                for part in content:
                    url = _image_url_value(part) if isinstance(part, dict) else None
                    if not url:
                        continue
                    valid_inline = url.lower().startswith("data:image/") and ";base64," in url.lower()
                    if valid_inline:
                        try:
                            encoded = url.split(",", 1)[1]
                            base64.b64decode(encoded, validate=True)
                        except (IndexError, ValueError):
                            valid_inline = False
                    if not valid_inline:
                        return "This model accepts inline data:image URLs only; external or malformed image URLs are not supported."

    if "anthropic_tool_result_blocks" in quirks:
        messages = req.get("messages")
        if isinstance(messages, list):
            for message in messages:
                if not isinstance(message, dict) or message.get("role") != "tool":
                    continue
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for index, part in enumerate(content):
                    if not isinstance(part, dict) or part.get("type") not in {"image_url", "input_image"}:
                        continue
                    url = _image_url_value(part)
                    if not url:
                        continue
                    if url.startswith("data:image/") and ";base64," in url:
                        header, data = url.split(";base64,", 1)
                        source = {
                            "type": "base64",
                            "media_type": header.removeprefix("data:") or "image/png",
                            "data": data,
                        }
                    else:
                        source = {"type": "url", "url": url}
                    content[index] = {"type": "image", "source": source}

    if "gemini_thought_signatures" in quirks:
        _replay_gemini_thought_signatures(req)
    elif _is_google_provider(info):
        _replay_google_thought_signatures(req)
    elif _is_openrouter_gemini(info):
        _replay_google_thought_signatures(req, skip_if_reasoning_details=True)

    if "gemini_tool_schema" in quirks:
        tools = req.get("tools")
        if isinstance(tools, list):
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                # Chat Completions nests under "function"; Responses is flat.
                target = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                if isinstance(target.get("parameters"), dict):
                    target["parameters"] = _gemini_schema(target["parameters"])
    return None


# Google's documented sentinel for replayed function calls whose signature is
# unavailable (e.g. history from another model or a gateway restart).
_GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"


def _gemini_signature_key(tool_call: dict) -> str:
    # Databricks reuses the function name as tool_call.id and clients may rewrite
    # ids, so key on the function name plus canonicalized arguments.
    fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
    args = fn.get("arguments")
    try:
        args = json.dumps(json.loads(args), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        pass
    return "gemini:" + json.dumps([fn.get("name"), args])


def _google_thought_signature(tool_call: dict) -> str | None:
    ec = tool_call.get("extra_content")
    if not isinstance(ec, dict):
        return None
    google = ec.get("google")
    if not isinstance(google, dict):
        return None
    sig = google.get("thought_signature")
    return sig if isinstance(sig, str) and sig else None


def _set_google_thought_signature(tool_call: dict, sig: str) -> None:
    ec = tool_call.get("extra_content")
    if not isinstance(ec, dict):
        ec = {}
        tool_call["extra_content"] = ec
    google = ec.get("google")
    if not isinstance(google, dict):
        google = {}
        ec["google"] = google
    google["thought_signature"] = sig


def _has_encrypted_reasoning_details(message: dict) -> bool:
    details = message.get("reasoning_details")
    if not isinstance(details, list):
        return False
    return any(
        isinstance(item, dict)
        and item.get("type") == "reasoning.encrypted"
        and isinstance(item.get("data"), str)
        and bool(item["data"])
        for item in details
    )


def _capture_gemini_thought_signatures(message: dict) -> None:
    """Cache per-call thought signatures from Databricks, Google OpenAI-compat, or OpenRouter."""
    encrypted_by_id: dict[str, str] = {}
    for item in message.get("reasoning_details") or ():
        if (
            isinstance(item, dict)
            and item.get("type") == "reasoning.encrypted"
            and isinstance(item.get("data"), str)
            and item["data"]
            and item.get("format") in (None, "google-gemini-v1")
        ):
            item_id = item.get("id")
            if isinstance(item_id, str) and item_id:
                signature_cache.store(item_id, item["data"])
                encrypted_by_id[item_id] = item["data"]

    for tool_call in message.get("tool_calls") or ():
        if not isinstance(tool_call, dict):
            continue
        tc_id = tool_call.get("id")
        sig = tool_call.get("thoughtSignature")
        if not isinstance(sig, str) or not sig:
            sig = _google_thought_signature(tool_call)
        if (not isinstance(sig, str) or not sig) and isinstance(tc_id, str) and tc_id:
            sig = encrypted_by_id.get(tc_id) or signature_cache.lookup(tc_id)
        if isinstance(sig, str) and sig:
            signature_cache.store(_gemini_signature_key(tool_call), sig)
            if isinstance(tc_id, str) and tc_id:
                signature_cache.store(tc_id, sig)


def _replay_gemini_thought_signatures(req: dict) -> None:
    """Restore signatures that OpenAI-compatible clients drop from tool_calls."""
    for message in req.get("messages") or ():
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for tool_call in message.get("tool_calls") or ():
            if isinstance(tool_call, dict) and not tool_call.get("thoughtSignature"):
                tool_call["thoughtSignature"] = (
                    signature_cache.lookup(_gemini_signature_key(tool_call)) or _GEMINI_SKIP_SIGNATURE
                )


def _replay_google_thought_signatures(req: dict, *, skip_if_reasoning_details: bool = False) -> None:
    """Restore ``extra_content.google.thought_signature`` stripped from assistant tool_calls.

    Google's OpenAI-compatible Chat Completions endpoint emits a thought signature
    on the first tool call of a model step (and omits it on subsequent parallel
    calls in the same step). Clients such as Pi strip ``extra_content`` when
    replaying history, which causes Google to reject the follow-up turn with
    HTTP 400 ``Function call is missing a thought_signature in functionCall parts``.
    """
    for message in req.get("messages") or ():
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue
        if skip_if_reasoning_details and _has_encrypted_reasoning_details(message):
            continue
        has_signature = False
        first_tool_call: dict | None = None
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            if first_tool_call is None:
                first_tool_call = tool_call
            if _google_thought_signature(tool_call):
                has_signature = True
                continue
            tc_id = tool_call.get("id")
            sig = (
                (signature_cache.lookup(tc_id) if isinstance(tc_id, str) and tc_id else None)
                or signature_cache.lookup(_gemini_signature_key(tool_call))
            )
            if sig:
                _set_google_thought_signature(tool_call, sig)
                has_signature = True
        if not has_signature and first_tool_call is not None:
            _set_google_thought_signature(first_tool_call, _GEMINI_SKIP_SIGNATURE)


# JSON Schema keywords Gemini's function-declaration Schema rejects with
# "Unknown name ... Cannot find field" (observed via Databricks AI Gateway).
_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset({
    "$schema", "$id", "$comment", "patternProperties", "multipleOf",
    "exclusiveMinimum", "exclusiveMaximum",
})


def _gemini_schema(schema):
    """Return a copy of a tool JSON Schema without Gemini-unsupported keywords.

    Numeric exclusive bounds become inclusive bounds (slightly looser) unless an
    inclusive bound already exists. Property names are never treated as keywords.
    """
    if isinstance(schema, list):
        return [_gemini_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
            result[key] = {name: _gemini_schema(sub) for name, sub in value.items()}
        elif key in {"items", "additionalProperties", "anyOf", "oneOf", "allOf", "not", "prefixItems"}:
            result[key] = _gemini_schema(value)
        else:
            result[key] = value
    for exclusive, inclusive in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
        bound = schema.get(exclusive)
        if isinstance(bound, (int, float)) and not isinstance(bound, bool) and inclusive not in result:
            result[inclusive] = bound
    return result


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
        return value if value > 0 else default
    except Exception:
        return default


def _image_url_value(part: dict) -> str | None:
    image_url = part.get("image_url")
    if isinstance(image_url, dict):
        url = image_url.get("url")
    else:
        url = image_url
    return url if isinstance(url, str) else None


def _set_image_url_value(part: dict, url: str) -> None:
    image_url = part.get("image_url")
    if isinstance(image_url, dict):
        image_url["url"] = url
    else:
        part["image_url"] = {"url": url}


def _inline_image_payloads(req: dict) -> list[tuple[dict, bytes]]:
    messages = req.get("messages")
    if not isinstance(messages, list):
        return []

    payloads = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            url = _image_url_value(part)
            if not url or not url.startswith("data:image/") or ";base64," not in url:
                continue
            _, b64_data = url.split(";base64,", 1)
            try:
                payloads.append((part, base64.b64decode(b64_data, validate=False)))
            except Exception:
                continue
    return payloads


def _compress_fireworks_inline_images(req: dict, info) -> None:
    """Downsample base64 images for Fireworks' documented image/request limits."""
    if getattr(info, "provider", "") != "fireworks":
        return

    payloads = _inline_image_payloads(req)
    if not payloads:
        return

    try:
        from PIL import Image, ImageOps
    except Exception as exc:  # pragma: no cover - dependency/runtime guard
        log.warning("Fireworks image compression skipped: Pillow unavailable: %s", exc)
        return

    max_dim = _env_int("GATEWAY_FIREWORKS_IMAGE_MAX_DIMENSION", DEFAULT_FIREWORKS_IMAGE_MAX_DIMENSION)
    max_bytes = _env_int("GATEWAY_FIREWORKS_IMAGE_MAX_BYTES", DEFAULT_FIREWORKS_IMAGE_MAX_BYTES)
    total_max = _env_int("GATEWAY_FIREWORKS_IMAGE_TOTAL_MAX_BYTES", DEFAULT_FIREWORKS_IMAGE_TOTAL_MAX_BYTES)
    total_before = sum(len(raw) for _, raw in payloads)
    target_bytes = min(max_bytes, max(total_max // max(len(payloads), 1), 200_000))
    force_compress = total_before > total_max

    changed = 0
    total_after = total_before
    for part, raw in payloads:
        try:
            with Image.open(io.BytesIO(raw)) as image:
                image = ImageOps.exif_transpose(image)
                original_size = image.size
                needs_resize = max(original_size) > max_dim
                if not force_compress and len(raw) <= target_bytes and not needs_resize:
                    continue

                image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
                    background = Image.new("RGB", image.size, (255, 255, 255))
                    alpha = image.getchannel("A") if image.mode in {"RGBA", "LA"} else None
                    background.paste(image.convert("RGBA"), mask=alpha)
                    image = background
                elif image.mode != "RGB":
                    image = image.convert("RGB")

                best = None
                for quality in (85, 75, 65, 55, 45):
                    out = io.BytesIO()
                    image.save(out, format="JPEG", quality=quality, optimize=True)
                    candidate = out.getvalue()
                    best = candidate
                    if len(candidate) <= target_bytes:
                        break
                if not best or len(best) >= len(raw) and not needs_resize:
                    continue

                encoded = base64.b64encode(best).decode("ascii")
                _set_image_url_value(part, f"data:image/jpeg;base64,{encoded}")
                total_after += len(best) - len(raw)
                changed += 1
        except Exception as exc:
            log.warning("Fireworks image compression skipped one image: %s", exc)

    if changed:
        log.info(
            "Fireworks image compression: compressed %d/%d inline image(s), raw bytes %d -> %d",
            changed, len(payloads), total_before, total_after,
        )


_REASONING_EFFORTS = set(catalog.THINKING_LEVELS)
# Input-only compatibility aliases. Provider-native aliases are applied later,
# after capability validation, so canonical ``max`` remains distinguishable.
_EFFORT_ALIASES = {"none": "off", "disabled": "off"}
_EFFORT_RATIOS = {"minimal": 0.10, "low": 0.20, "medium": 0.50, "high": 0.80, "xhigh": 0.95, "max": 0.95}


class ThinkingValidationError(ValueError):
    """A client requested an unknown or unsupported explicit thinking level."""


def _normalize_effort(value) -> str | None:
    if value is None:
        return None
    effort = str(value).strip().lower()
    effort = _EFFORT_ALIASES.get(effort, effort)
    return effort if effort in _REASONING_EFFORTS else None


def _thinking_levels_for_info(info) -> tuple[str, ...]:
    raw = getattr(info, "thinking_levels", None)
    entry = {
        "name": getattr(info, "provider_model_id", "model"),
        "thinking": getattr(info, "thinking", "") or "",
    }
    if raw is not None:
        entry["thinking_levels"] = list(raw)
    try:
        return tuple(catalog.normalized_thinking_levels(entry))
    except ValueError as exc:
        raise ThinkingValidationError(str(exc)) from exc


def _default_enabled_thinking_level(levels: tuple[str, ...], thinking_format: str = "") -> str | None:
    enabled = [level for level in levels if level != "off"]
    if not enabled:
        return None
    # Kimi's K3 series defaults to max, its strongest level.
    if thinking_format == "kimi" and "max" in enabled:
        return "max"
    # Preserve the historical enabled/default behavior where possible. Models
    # with a narrower declaration pick their strongest level.
    if "high" in enabled:
        return "high"
    return max(enabled, key=catalog.THINKING_LEVELS.index)


def _explicit_effort_values(req: dict):
    reasoning = req.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
        yield "reasoning.effort", reasoning["effort"]
    if req.get("reasoning_effort") is not None:
        yield "reasoning_effort", req["reasoning_effort"]
    thinking = req.get("thinking")
    if isinstance(thinking, str):
        yield "thinking", thinking
    elif thinking is not None and not isinstance(thinking, (bool, dict)):
        yield "thinking", thinking
    output_config = req.get("output_config")
    if isinstance(output_config, dict) and output_config.get("effort") is not None:
        yield "output_config.effort", output_config["effort"]
    chat_template_kwargs = req.get("chat_template_kwargs")
    if isinstance(chat_template_kwargs, dict) and chat_template_kwargs.get("reasoning_effort") is not None:
        yield "chat_template_kwargs.reasoning_effort", chat_template_kwargs["reasoning_effort"]


def _validate_reasoning_control(req: dict, info) -> dict:
    """Validate client controls and return their effective canonical form."""
    explicit_levels: list[tuple[str, str]] = []
    for field, raw in _explicit_effort_values(req):
        level = _normalize_effort(raw)
        if level is None:
            raise ThinkingValidationError(
                f"Unknown thinking level {raw!r} in {field}; expected one of: "
                + ", ".join(catalog.THINKING_LEVELS)
            )
        explicit_levels.append((field, level))

    levels = _thinking_levels_for_info(info)
    thinking = getattr(info, "thinking", "") or ""
    for field, level in explicit_levels:
        if level == "off" and not thinking:
            continue  # legacy no-thinking disable is a compatibility no-op
        if level not in levels:
            supported = ", ".join(levels) if levels else "none"
            raise ThinkingValidationError(
                f"Thinking level {level!r} in {field} is not supported by this model; "
                f"supported levels: {supported}"
            )

    control = _extract_reasoning_control(req, info)
    enabled = control["enabled"]
    effort = control["effort"]
    if enabled is True:
        if not any(level != "off" for level in levels):
            raise ThinkingValidationError("This model does not support explicit enabled thinking")
        selected = effort
        if selected is None:
            raise ThinkingValidationError("This model does not support explicit enabled thinking")
        if selected not in levels:
            supported = ", ".join(levels) if levels else "none"
            raise ThinkingValidationError(
                f"Thinking level {selected!r} is not supported by this model; supported levels: {supported}"
            )
    elif enabled is False:
        # Disabling a model with no thinking capability is a compatibility no-op
        # (e.g. legacy reasoning_effort=none). Always-thinking is strict.
        if thinking == "always":
            raise ThinkingValidationError("Thinking level 'off' is not supported by an always-thinking model")
        if thinking == "optional" and "off" not in levels:
            supported = ", ".join(levels) if levels else "none"
            raise ThinkingValidationError(
                f"Thinking level 'off' is not supported by this model; supported levels: {supported}"
            )
    return control


_ZAI_GLM53_CODING_EFFORT_MAP = {
    "none": "low",
    "disabled": "low",
    "off": "low",
    "minimal": "low",
    "light": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "ultra": "max",
}


def _prepare_model_reasoning_control(req: dict, info) -> None:
    """Normalize provider compatibility controls before canonical validation."""
    quirks = getattr(info, "quirks", frozenset())
    if "zai_glm53_thinking" not in quirks:
        return

    thinking = req.get("thinking")
    clear_thinking = (
        thinking.get("clear_thinking")
        if isinstance(thinking, dict) and isinstance(thinking.get("clear_thinking"), bool)
        else None
    )

    # Coding Plan accepts controls from several supported agent protocols.
    # Explicit effort wins over the thinking toggle; absent/unknown values use
    # its documented max default.
    candidates = []
    if req.get("reasoning_effort") is not None:
        candidates.append(req.get("reasoning_effort"))
    reasoning = req.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
        candidates.append(reasoning.get("effort"))
    output_config = req.get("output_config")
    if isinstance(output_config, dict) and output_config.get("effort") is not None:
        candidates.append(output_config.get("effort"))
    chat_template_kwargs = req.get("chat_template_kwargs")
    if isinstance(chat_template_kwargs, dict) and chat_template_kwargs.get("reasoning_effort") is not None:
        candidates.append(chat_template_kwargs.get("reasoning_effort"))
    if not candidates and isinstance(thinking, str) and thinking.strip().lower() not in {
        "true", "enabled", "adaptive", "false", "disabled", "none", "off",
    }:
        candidates.append(thinking)

    if candidates:
        effort = _ZAI_GLM53_CODING_EFFORT_MAP.get(str(candidates[0]).strip().lower(), "max")
    else:
        disabled = thinking is False or (
            isinstance(thinking, str)
            and thinking.strip().lower() in {"false", "disabled", "none", "off"}
        ) or (
            isinstance(thinking, dict)
            and str(thinking.get("type") or "").strip().lower() in {"disabled", "none", "off"}
        )
        effort = "low" if disabled else "max"

    req["reasoning_effort"] = effort
    normalized_thinking = {"type": "enabled"}
    if clear_thinking is not None:
        normalized_thinking["clear_thinking"] = clear_thinking
    req["thinking"] = normalized_thinking

    if isinstance(reasoning, dict):
        reasoning = dict(reasoning)
        reasoning.pop("effort", None)
        if reasoning:
            req["reasoning"] = reasoning
        else:
            req.pop("reasoning", None)
    if isinstance(output_config, dict):
        output_config = dict(output_config)
        output_config.pop("effort", None)
        if output_config:
            req["output_config"] = output_config
        else:
            req.pop("output_config", None)
    if isinstance(chat_template_kwargs, dict):
        chat_template_kwargs = dict(chat_template_kwargs)
        chat_template_kwargs.pop("reasoning_effort", None)
        if chat_template_kwargs:
            req["chat_template_kwargs"] = chat_template_kwargs
        else:
            req.pop("chat_template_kwargs", None)


def _requested_reasoning_tier(body: dict):
    controls = body.get("model_gateway")
    return controls.get("reasoning_tier") if isinstance(controls, dict) else None


def _explicit_thinking_control(body: dict) -> str | None:
    """The first client thinking control in the body, by field name."""
    for field, _value in _explicit_effort_values(body):
        return field
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and any(reasoning.get(key) is not None for key in ("max_tokens", "enabled")):
        return "reasoning"
    thinking = body.get("thinking")
    if thinking is True or isinstance(thinking, dict):
        return "thinking"
    chat_template_kwargs = body.get("chat_template_kwargs")
    if isinstance(chat_template_kwargs, dict) and "enable_thinking" in chat_template_kwargs:
        return "chat_template_kwargs.enable_thinking"
    return None


def _take_reasoning_tier(request: Request, body: dict, error_factory):
    """Take ``model_gateway.reasoning_tier`` off the body; it is placed on the served model's levels."""
    tier = _requested_reasoning_tier(body)
    if tier is None:
        return None
    controls = {key: value for key, value in body["model_gateway"].items() if key != "reasoning_tier"}
    if controls:
        body["model_gateway"] = controls
    else:
        body.pop("model_gateway")
    if tier not in reasoning_tiers.REASONING_TIERS:
        return error_factory(
            400, "invalid_request_error",
            f"Unknown model_gateway.reasoning_tier {tier!r}; expected one of: "
            + ", ".join(reasoning_tiers.REASONING_TIERS),
        )
    explicit = _explicit_thinking_control(body)
    if explicit:
        return error_factory(
            400, "invalid_request_error",
            f"model_gateway.reasoning_tier cannot be combined with {explicit}; send a tier or a level, not both",
        )
    request.state.reasoning_tier = tier
    return None


def _place_reasoning_tier(request: Request, req: dict, thinking: str, levels, default: str | None) -> None:
    """Send the requested tier as the model's concrete level (none for a model without thinking)."""
    tier = getattr(request.state, "reasoning_tier", None)
    if tier is None:
        return
    level = reasoning_tiers.tier_level(tier, thinking, levels, default)
    # Only a previous placement can be here: a tier never arrives with a level.
    req.pop("reasoning_effort", None)
    if level is not None:
        req["reasoning_effort"] = level
    request.state.reasoning_level = level


def _apply_reasoning_tier(request: Request, req: dict, info) -> None:
    if getattr(request.state, "reasoning_tier", None) is None:
        return
    levels = _thinking_levels_for_info(info)
    default = _default_enabled_thinking_level_for_entry(
        {"quirks": getattr(info, "quirks", ()), "thinking_format": getattr(info, "thinking_format", "") or ""},
        levels,
    )
    _place_reasoning_tier(request, req, getattr(info, "thinking", "") or "", levels, default)
    if "force_reasoning_effort_max" in getattr(info, "quirks", ()) and request.state.reasoning_level is not None:
        request.state.reasoning_level = "max"  # the quirk sends max whatever the level


def _imported_reasoning_inputs(model: dict) -> tuple[str, tuple[str, ...], str | None]:
    """A federated model's thinking mode, levels and default level, from its peer's metadata."""
    levels = tuple(federation._imported_thinking_levels(model))
    default = _default_enabled_thinking_level(levels, model.get("thinking_format", "") or "")
    return model.get("thinking", "") or "", levels, default


def _thinking_validation_response(request: Request, req: dict, info, error_factory):
    # Place a requested tier on this model's levels, then normalize a copy so
    # GLM-5.3 defaults cannot leak into the request; dispatch mutates only
    # after the final route is selected.
    try:
        _apply_reasoning_tier(request, req, info)
    except ThinkingValidationError as exc:
        return error_factory(400, "invalid_request_error", str(exc))
    candidate = copy.deepcopy(req)
    _prepare_model_reasoning_control(candidate, info)
    try:
        _validate_reasoning_control(candidate, info)
    except ThinkingValidationError as exc:
        return error_factory(400, "invalid_request_error", str(exc))
    return None


def _reasoning_budget(req: dict, effort: str | None, explicit_budget: int | None, info) -> int:
    if explicit_budget:
        return max(1024, int(explicit_budget))
    max_out = (
        req.get("max_tokens")
        or req.get("max_completion_tokens")
        or req.get("max_output_tokens")
        or getattr(info, "max_output_tokens", 0)
        or 32768
    )
    try:
        max_out = int(max_out)
    except Exception:
        max_out = 32768
    ratio = _EFFORT_RATIOS.get(effort or "high", 0.80)
    # Anthropic requires room for final answer tokens above the thinking budget.
    return max(1024, min(int(max_out * ratio), max(max_out - 1024, 1024), 128000))


def _extract_reasoning_control(req: dict, info) -> dict:
    """Read common reasoning controls without mutating the request."""
    enabled = None
    effort = None
    budget = None
    exclude = None

    reasoning = req.get("reasoning")
    if isinstance(reasoning, dict):
        effort = _normalize_effort(reasoning.get("effort")) or effort
        if reasoning.get("max_tokens") is not None:
            try:
                budget = int(reasoning.get("max_tokens"))
            except Exception:
                budget = None
        if reasoning.get("exclude") is not None:
            exclude = bool(reasoning.get("exclude"))
        if reasoning.get("enabled") is not None:
            enabled = bool(reasoning.get("enabled"))
        if effort == "off":
            enabled = False
        elif effort or budget:
            enabled = True

    effort_param = _normalize_effort(req.get("reasoning_effort"))
    if effort_param:
        effort = effort_param
        enabled = effort_param != "off"

    thinking = req.get("thinking")
    if isinstance(thinking, bool):
        # Legacy false means Auto/no override, not explicit Off.
        if thinking:
            enabled = True
    elif isinstance(thinking, str):
        effort = _normalize_effort(thinking)
        enabled = effort != "off"
    elif isinstance(thinking, dict):
        thinking_type = thinking.get("type")
        if thinking_type in ("enabled", "adaptive"):
            enabled = True
            if thinking.get("budget_tokens") is not None:
                try:
                    budget = int(thinking.get("budget_tokens"))
                except Exception:
                    pass
            output_effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
            effort = _normalize_effort(output_effort) or effort
        elif thinking_type == "disabled":
            enabled = False
            effort = "off"

    output_config = req.get("output_config")
    output_effort = _normalize_effort(output_config.get("effort")) if isinstance(output_config, dict) else None
    if output_effort and not isinstance(thinking, dict):
        effort = output_effort
        enabled = output_effort != "off"

    chat_template_kwargs = req.get("chat_template_kwargs")
    if isinstance(chat_template_kwargs, dict):
        if "enable_thinking" in chat_template_kwargs and enabled is None:
            enabled = bool(chat_template_kwargs.get("enable_thinking"))
            if enabled is False:
                effort = "off"
        nested_effort = _normalize_effort(chat_template_kwargs.get("reasoning_effort"))
        if nested_effort and effort is None:
            effort = nested_effort
            enabled = nested_effort != "off"

    levels = _thinking_levels_for_info(info)
    if enabled is None and getattr(info, "thinking", "") == "always":
        enabled = True
    if enabled and not effort:
        if budget and _uses_adaptive_anthropic_thinking(info.provider_model_id):
            effort = _legacy_anthropic_budget_effort(budget)
        else:
            effort = _default_enabled_thinking_level(levels, getattr(info, "thinking_format", "") or "")
    elif enabled is False and not effort:
        effort = "off"

    return {"enabled": enabled, "effort": effort, "budget": budget, "exclude": exclude}


def _infer_thinking_format(info, target_api: str) -> str:
    explicit = (getattr(info, "thinking_format", "") or "").strip().lower()
    if explicit:
        if explicit == "openai-responses" and target_api != "responses":
            return "openai"
        return explicit
    provider = getattr(info, "provider", "")
    model_id = (getattr(info, "provider_model_id", "") or "").lower()
    # Native Messages routes can live behind arbitrarily named proxy providers.
    # Use the resolved wire protocol, not just the provider's display name.
    if getattr(info, "protocol", "") == "anthropic" or provider == "anthropic":
        return "anthropic"
    if provider == "openrouter":
        return "openrouter"
    if provider in {"zhipuai", "zai", "bigmodel"}:
        return "zai"
    if provider == "openai":
        return "openai-responses" if target_api == "responses" else "openai"
    if provider in {"omlx", "local", "mlx"}:
        if "qwen" in model_id:
            return "qwen-chat-template"
        if "glm" in model_id:
            return "glm-chat-template"
        if "inkling" in model_id:
            return "inkling-chat-template"
    if provider == "google":
        return "google-openai"
    return "openai"


def _strip_reasoning_controls(req: dict) -> None:
    req.pop("reasoning_effort", None)
    req.pop("thinking", None)
    req.pop("output_config", None)
    # Preserve unrelated chat_template_kwargs, but drop thinking controls unless
    # the selected backend format explicitly re-adds them.
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        ctk = dict(ctk)
        for key in ("enable_thinking", "preserve_thinking", "reasoning_effort"):
            ctk.pop(key, None)
        if ctk:
            req["chat_template_kwargs"] = ctk
        else:
            req.pop("chat_template_kwargs", None)


def _video_pin(body: dict) -> str | None:
    """Also sent on a frame-only review. Keep the same provider even without inline video."""
    controls = body.get("model_gateway")
    return controls.get("video_provider") if isinstance(controls, dict) else None


def _chat_videos(body: dict) -> list[dict]:
    return [
        part for message in body.get("messages") or []
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"] if isinstance(part, dict) and (
            part.get("type") == "video_url" or (_image_url_value(part) or "")[:11].lower().startswith("data:video/")
        )
    ]


def _responses_video(body: dict) -> bool:
    """Detect video reads before an incompatible translation can silently discard them."""
    if isinstance(body.get("tools"), list) and any(
        isinstance(tool, dict) and tool.get("type") == "video_read" for tool in body["tools"]
    ):
        return True
    for item in body.get("input") if isinstance(body.get("input"), list) else []:
        if not isinstance(item, dict):
            continue
        if item.get("type") in ("video_metadata_call_output", "video_read_call_output"):
            return True
        if isinstance(item.get("content"), list) and any(
            isinstance(p, dict) and (p.get("type") in ("input_video_reference", "input_video")
                                     or (_image_url_value(p) or "")[:11].lower().startswith("data:video/"))
            for p in item["content"]
        ):
            return True
    return False


def _prepare_video(request: Request, body: dict, info, kind: str):
    """Fail before any lossy translation or retry on another route. Never fetch a video here."""
    expected = _video_pin(body)
    if expected is not None and expected != catalog.canonical_provider(info.provider):
        return _error_openai(409, "invalid_request_error", "Video provider changed. Refresh model discovery.")
    if kind == "frames" and not info.vision:
        return _error_openai(400, "invalid_request_error", "This route does not accept video frames.")
    if kind != "frames" and (getattr(info, "video_input", "") != kind or info.protocol != "openai"):
        return _error_openai(400, "invalid_request_error", "This route does not accept that video input.")
    request.state.disable_model_fallback = True
    request.state.pool_ctx = None
    request.state.spot_fallback = None
    if info.provider == "openrouter":
        if "models" in body or "route" in body:
            return _error_openai(400, "invalid_request_error", "Video needs a single model route.")
        routing = body.get("provider")
        body["provider"] = {**(routing if isinstance(routing, dict) else {}), "allow_fallbacks": False}
    if kind == "video_url":
        for part in _chat_videos(body):
            video = part.get("video_url")
            url = video.get("url") if isinstance(video, dict) else _image_url_value(part)
            try:
                if not isinstance(url, str) or not re.match(r"data:video/[a-zA-Z0-9.+-]{1,48};base64,", url):
                    raise ValueError
                if not base64.b64decode(url.split(",", 1)[1], validate=True):
                    raise ValueError
            except ValueError:
                return _error_openai(400, "invalid_request_error", "Expected an inline video data URL.")
            # Google's OpenAI endpoint takes inline video under image_url; others take video_url.
            if _is_google_provider(info):
                part.clear()
                part.update(type="image_url", image_url={"url": url})
            elif part.get("type") != "video_url" or not isinstance(video, dict):
                return _error_openai(400, "invalid_request_error", "Use a video_url part for video.")
    return None


def _image_count(payload: dict) -> int:
    """Count image blocks in a Chat-shaped payload."""
    count = 0
    msgs = payload.get("messages", []) or payload.get("contents", [])
    for message in msgs:
        if not isinstance(message, dict):
            continue
        content = message.get("content", [])
        for part in content if isinstance(content, list) else [content]:
            if _is_chat_image_part(part):
                count += 1
    return count


def _payload_has_image(payload: dict) -> bool:
    return _image_count(payload) > 0


def _payload_has_unsupported_image_file(payload: dict) -> bool:
    for message in payload.get("messages", []) or []:
        content = message.get("content", []) if isinstance(message, dict) else []
        if not isinstance(content, list):
            continue
        if any(isinstance(part, dict) and part.get("type") == "unsupported_input_image_file" for part in content):
            return True
    return False


def _strip_gateway_controls(body: dict) -> None:
    """Remove all gateway-owned transport controls before upstream dispatch."""
    body.pop("gateway_image_handling", None)
    body.pop("model_gateway", None)


def _is_chat_image_part(part: object) -> bool:
    return isinstance(part, dict) and (
        part.get("type") in {"image", "image_url", "input_image", "unsupported_input_image_file"}
        or "image_url" in part
    )


def _omit_chat_images(body: dict) -> int:
    """Replace each image in a Chat-shaped body with the omitted-image note."""
    omitted = 0
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for index, part in enumerate(content):
            if _is_chat_image_part(part):
                content[index] = {"type": "text", "text": IMAGE_OMITTED_NOTE}
                omitted += 1
    return omitted


def _omit_responses_images(body: dict) -> None:
    """Replace each image in a native Responses body's input, tool outputs included."""
    items = body.get("input")
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        for key in ("content", "output"):
            parts = item.get(key)
            if not isinstance(parts, list):
                continue
            for index, part in enumerate(parts):
                if isinstance(part, dict) and (
                    part.get("type") in {"input_image", "image_url"}
                    or (part.get("type") == "input_file" and str(part.get("file_data", "")).startswith("data:image/"))
                ):
                    parts[index] = {"type": "input_text", "text": IMAGE_OMITTED_NOTE}


def _omit_anthropic_image_blocks(blocks: list) -> None:
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image":
            replacement = {"type": "text", "text": IMAGE_OMITTED_NOTE}
            if "cache_control" in block:
                replacement["cache_control"] = block["cache_control"]
            blocks[index] = replacement
        elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            _omit_anthropic_image_blocks(block["content"])


def _omit_anthropic_images(body: dict) -> None:
    """Replace each image block in a native Messages body, keeping cache controls."""
    for message in body.get("messages") or []:
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            _omit_anthropic_image_blocks(message["content"])


def _prepare_images(body: dict, model: str, info, endpoint_name: str, error_factory=_error_openai):
    """Keep images for a vision model; replace them with a note for a text-only one.

    ``body`` is Chat-shaped and changed in place. Returns the number of images
    omitted and an error response, if any.
    """
    _strip_gateway_controls(body)
    if not info.vision:
        omitted = _omit_chat_images(body)
        if omitted:
            log.info("images_omitted endpoint=%s model=%s count=%d", endpoint_name, model, omitted)
        return omitted, None
    # Native OpenAI Responses can dereference file_id itself; translated
    # routes cannot. The Responses handler keeps the original body.
    if _payload_has_unsupported_image_file(body) and not (
        endpoint_name == "/v1/responses" and info.provider == "openai"
    ):
        return 0, error_factory(
            400, "invalid_request_error", "input_image.file_id is not supported on translated gateway routes; use image_url.",
        )
    return 0, None


def _responses_reasoning_settings(req: dict) -> dict:
    """The client's Responses reasoning settings other than the level (its summary)."""
    reasoning = req.get("reasoning")
    if not isinstance(reasoning, dict):
        return {}
    return {key: reasoning[key] for key in ("summary", "generate_summary") if key in reasoning}


def _report_dispatched_level(request: Request | None, level: str | None) -> None:
    """A quirk that overrides the placed level reports the one actually sent upstream."""
    if request is not None and getattr(request.state, "reasoning_tier", None) is not None:
        request.state.reasoning_level = level


def _apply_gateway_reasoning(req: dict, info, target_api: str = "chat", request: Request | None = None) -> bool:
    """Normalize common thinking params for the resolved upstream provider.

    Returns whether reasoning/thinking should be considered enabled for response
    translators.  The function is intentionally additive/backward-compatible:
    optional-thinking models receive no new params unless the client requested
    them; always-thinking models keep the prior auto-enable behavior.
    """
    _prepare_model_reasoning_control(req, info)
    control = _validate_reasoning_control(req, info)
    enabled = control["enabled"]

    # Config-driven quirk: some upstreams (e.g. native serving invocations for
    # reasoning models) auto-reason internally and reject OpenAI reasoning
    # params. Never inject or forward reasoning controls into OpenAI-shaped
    # upstream requests for those providers. Native Anthropic Messages
    # requests (target_api="messages") keep their thinking params.
    quirks = getattr(info, "quirks", frozenset())
    # Some upstreams (e.g. gpt-5.6-sol on the Databricks AI gateway) reject
    # function tools whenever reasoning is active on /chat/completions and
    # demand an explicit reasoning_effort="none". Stripping the param is not
    # enough because the endpoint auto-enables reasoning for the model, so we
    # must send "none" explicitly when the request carries tools.
    if (
        target_api != "messages"
        and "reasoning_none_with_tools" in quirks
        and (req.get("tools") or req.get("functions"))
    ):
        _strip_reasoning_controls(req)
        req.pop("reasoning", None)
        req["reasoning_effort"] = "none"
        _report_dispatched_level(request, "off")
        return False
    if target_api == "chat" and "no_reasoning_params" in quirks:
        # Chat-completions upstream only. Responses-native passthrough
        # (target "responses") and Anthropic Messages keep their reasoning
        # controls: models routed via the Open Responses endpoint (e.g.
        # gpt-6-astra) reason natively and reject having the params stripped.
        _strip_reasoning_controls(req)
        req.pop("reasoning", None)
        _report_dispatched_level(request, None)
        return bool(enabled)

    if enabled is None:
        # Legacy top-level false means Auto/no explicit override and must not
        # leak as a provider-native thinking control.
        if req.get("thinking") is False:
            req.pop("thinking", None)
        return False

    if not getattr(info, "thinking", ""):
        _strip_reasoning_controls(req)
        req.pop("reasoning", None)
        return False

    fmt = _infer_thinking_format(info, target_api)
    effort = control["effort"]
    budget = control["budget"]
    exclude = control["exclude"]
    thinking_control = req.get("thinking")
    clear_thinking = (
        thinking_control.get("clear_thinking")
        if isinstance(thinking_control, dict)
        and isinstance(thinking_control.get("clear_thinking"), bool)
        else None
    )

    _strip_reasoning_controls(req)
    if target_api != "responses":
        req.pop("reasoning", None)

    if fmt in {"none", "disabled", "google-openai"}:
        return bool(enabled)

    if target_api == "responses" or fmt == "openai-responses":
        if enabled:
            if getattr(info, "api_style", "") == "open_responses":
                # Responses-native gateway models pass canonical levels through
                # verbatim (minimal maps to the lowest upstream effort).
                forwarded = "low" if effort == "minimal" else effort
            else:
                forwarded = "low" if effort == "minimal" else ("xhigh" if effort == "max" else effort)
            req["reasoning"] = {**_responses_reasoning_settings(req), "effort": forwarded}
        elif effort == "off":
            req["reasoning"] = {**_responses_reasoning_settings(req), "effort": "none"}
        return bool(enabled)

    if fmt == "anthropic":
        if enabled:
            if _uses_adaptive_anthropic_thinking(info.provider_model_id):
                # Adaptive models accept the validated canonical level directly.
                # Reconstructing it from a token budget loses information (for
                # example, an explicit low level can round back up to medium).
                req["thinking"] = {"type": "adaptive"}
                req["output_config"] = {"effort": effort}
            else:
                req["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": _reasoning_budget(req, effort, budget, info),
                }
            for key in ("temperature", "top_p"):
                req.pop(key, None)
        return bool(enabled)

    if fmt == "openrouter":
        reasoning = {}
        if budget:
            reasoning["max_tokens"] = budget
        elif effort:
            reasoning["effort"] = (
                "none" if effort == "off"
                else "low" if effort == "minimal"
                else "xhigh" if effort == "max"
                else effort
            )
        else:
            reasoning["enabled"] = bool(enabled)
        if exclude is not None:
            reasoning["exclude"] = exclude
        req["reasoning"] = reasoning
        return bool(enabled)

    if fmt == "qwen-chat-template":
        ctk = dict(req.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = bool(enabled)
        if enabled:
            ctk.setdefault("preserve_thinking", True)
        req["chat_template_kwargs"] = ctk
        if budget:
            req["thinking_budget"] = budget
        return bool(enabled)

    if fmt == "glm-chat-template":
        ctk = dict(req.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = bool(enabled)
        if enabled:
            ctk.setdefault("preserve_thinking", True)
            if effort and effort != "off":
                ctk["reasoning_effort"] = "max" if effort in {"xhigh", "max"} else "high"
        req["chat_template_kwargs"] = ctk
        if budget:
            req["thinking_budget"] = budget
        return bool(enabled)

    if fmt == "inkling-chat-template":
        # Inkling always thinks; its chat template takes the level by name (minimal..max here).
        if enabled and effort and effort != "off":
            ctk = dict(req.get("chat_template_kwargs") or {})
            ctk["reasoning_effort"] = effort
            req["chat_template_kwargs"] = ctk
        if budget:
            req["thinking_budget"] = budget
        return bool(enabled)

    if fmt == "deepseek-v4-dsml":
        ctk = dict(req.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = bool(enabled)
        if enabled:
            ctk.setdefault("preserve_thinking", True)
            if effort and effort != "off":
                # DeepSeek V4/V4.1 chat templates accept low, high and max.
                ctk["reasoning_effort"] = (
                    "max" if effort in {"xhigh", "max"}
                    else "low" if effort in {"minimal", "low"}
                    else "high"
                )
        req["chat_template_kwargs"] = ctk
        if budget:
            req["thinking_budget"] = budget
        return bool(enabled)

    if fmt == "qwen":
        req["enable_thinking"] = bool(enabled)
        if budget:
            req["thinking_budget"] = budget
        return bool(enabled)

    if fmt == "zai":
        if "zai_glm53_thinking" in quirks:
            # GLM-5.3 requires the official thinking object, supports only
            # low/high/max, and defaults to max when no effort is explicit.
            # The catalog capability contract rejects every other level before
            # dispatch reaches this branch.
            req.pop("enable_thinking", None)
            if enabled:
                req["thinking"] = {"type": "enabled"}
                if clear_thinking is not None:
                    req["thinking"]["clear_thinking"] = clear_thinking
                req["reasoning_effort"] = effort
            return bool(enabled)
        req["enable_thinking"] = bool(enabled)
        if enabled and effort and effort != "off":
            # Earlier Z.ai GLM-5.x routes accept two effort levels. Preserve
            # canonical max through validation, then map xhigh/max to native
            # max and clamp finer-grained levels to native high.
            req["reasoning_effort"] = "max" if effort in {"xhigh", "max"} else "high"
        return bool(enabled)

    if fmt == "kimi":
        # Kimi's K3 series takes low/high/max verbatim (and silently accepts
        # unknown values); the catalog's levels reject every other level
        # before dispatch reaches this branch.
        if enabled:
            req["reasoning_effort"] = effort
        return bool(enabled)

    if fmt == "deepseek":
        req["thinking"] = {"type": "enabled" if enabled else "disabled"}
        if enabled and effort:
            req["reasoning_effort"] = "low" if effort == "minimal" else ("xhigh" if effort == "max" else effort)
        return bool(enabled)

    # Default OpenAI-compatible shape. ``minimal`` is a canonical sub-low
    # budget level that most OpenAI-compatible providers (notably Fireworks)
    # do not accept as a literal reasoning_effort; clamp it to ``low``.
    if enabled and effort and effort != "off":
        forwarded = "low" if effort == "minimal" else ("xhigh" if effort == "max" else effort)
        req["reasoning_effort"] = forwarded
    elif effort == "off":
        req["reasoning_effort"] = "none"
    return bool(enabled)


# ── thinking observability ─────────────────────────────────────────────────
# These helpers introspect the dispatch at runtime so the matrix exposed by
# /v1/models and /v1/debug/thinking stays accurate as _apply_gateway_reasoning
# evolves, rather than duplicating the per-format forwarding logic.

_THINK_UPSTREAM_KEYS = ("enable_thinking", "reasoning", "reasoning_effort",
                        "thinking", "chat_template_kwargs", "chat_template_kwargs.reasoning_effort",
                        "thinking_budget")
# Params that carry an effort/budget *level* (not just an on/off toggle).
_THINK_LEVEL_KEYS = ("reasoning", "reasoning_effort", "thinking", "thinking_budget",
                     "chat_template_kwargs.reasoning_effort")
def _forwarded_thinking_keys(req: dict) -> set[str]:
    forwarded = {k for k in _THINK_UPSTREAM_KEYS if "." not in k and k in req}
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "reasoning_effort" in ctk:
        forwarded.add("chat_template_kwargs.reasoning_effort")
    return forwarded


def _default_enabled_thinking_level_for_entry(entry: dict, levels: tuple[str, ...]) -> str | None:
    if "zai_glm53_thinking" in set(entry.get("quirks") or ()):
        return "max" if "max" in levels else _default_enabled_thinking_level(levels)
    return _default_enabled_thinking_level(levels, entry.get("thinking_format", "") or "")


def _probe_forwarded_params(entry: dict, levels: tuple[str, ...]) -> set[str]:
    """Probe dispatch at the model's strongest declared enabled level."""
    enabled_levels = [level for level in levels if level != "off"]
    level = max(enabled_levels, key=catalog.THINKING_LEVELS.index) if enabled_levels else None
    if level is None:
        return set()
    info = SimpleNamespace(
        provider=entry.get("provider", ""),
        protocol=entry.get("protocol", ""),
        provider_model_id=entry.get("provider_model_id", entry.get("name", "")),
        thinking=entry.get("thinking", ""),
        thinking_levels=levels,
        thinking_format=entry.get("thinking_format", ""),
        max_output_tokens=entry.get("max_output_tokens", 0) or 32768,
        quirks=frozenset(entry.get("quirks") or ()),
    )
    forwarded: set[str] = set()
    for probe in (
        {"messages": [], "reasoning_effort": level},
        {"messages": [], "reasoning": {"effort": level, "max_tokens": 8000}},
    ):
        req = dict(probe)
        _apply_gateway_reasoning(req, info, target_api="chat")
        forwarded |= _forwarded_thinking_keys(req)
    return forwarded


def _quirk_set(raw) -> frozenset:
    if isinstance(raw, str):
        raw = [quirk.strip() for quirk in raw.split(",")]
    return frozenset(quirk for quirk in raw or () if quirk)


def _tier_fields(thinking: str, levels, default: str | None) -> dict:
    """Discovery's reasoning tier map: each tier's level for this model, under its policy name."""
    tiers = reasoning_tiers.tier_map(thinking, levels, default)
    return {"thinking_tiers": tiers, "thinking_tier_policy": reasoning_tiers.TIER_POLICY if tiers else None}


def _thinking_capabilities(entry: dict) -> dict:
    """Return validated model-specific capabilities plus dispatch evidence."""
    normalized = catalog.normalize_thinking_capabilities(entry)
    levels = tuple(normalized["thinking_levels"])
    forwarded = _probe_forwarded_params(normalized, levels)
    info = SimpleNamespace(
        provider=normalized.get("provider", ""),
        protocol=normalized.get("protocol", ""),
        provider_model_id=normalized.get("provider_model_id", normalized.get("name", "")),
        thinking_format=normalized.get("thinking_format", ""),
    )
    fmt = normalized.get("thinking_format", "") or _infer_thinking_format(info, target_api="chat")
    # Dispatch applies the provider's quirks with the model's, so the advertised default does too.
    quirks = _quirk_set(normalized.get("quirks")) | provider_quirks(normalized.get("provider", ""))
    default = _default_enabled_thinking_level_for_entry({**normalized, "quirks": quirks}, levels)
    forced_max = "force_reasoning_effort_max" in quirks
    return {
        "thinking": normalized.get("thinking", ""),
        "thinking_format": fmt,
        "thinking_levels": list(levels),
        "default_enabled_level": default,
        **_tier_fields(normalized.get("thinking", ""), ("max",) if forced_max else levels, "max" if forced_max else default),
        "off_supported": "off" in levels,
        "forwarded_params": sorted(forwarded),
        "max_reachable": bool(forwarded & set(_THINK_LEVEL_KEYS)),
    }


def _has_cache_control(content) -> bool:
    if isinstance(content, list):
        return any(isinstance(block, dict) and "cache_control" in block for block in content)
    return False


def _cacheable_text(text: str) -> bool:
    # Gemini cache writes have token minimums. This conservative character
    # threshold avoids adding cache markers to tiny prompts that cannot benefit.
    return len(text or "") >= 4000


def _enable_openrouter_gemini_prompt_cache(req: dict) -> None:
    """Mark stable prompt prefix content for OpenRouter Gemini prompt caching.

    OpenRouter's Gemini integration uses explicit cache_control breakpoints on
    message content blocks. We prefer system/instruction content because it is
    the most stable prefix across agent turns. OpenRouter uses the last Gemini
    breakpoint, so only add one when the request has no explicit marker.

    Disabled for now: when OpenRouter turns the marked prefix into Google's
    cachedContent, later requests from Codex still include tools and system
    instructions. Google's Gemini API rejects that shape with:
    "Tool config, tools and system instruction should not be set in the
    request when using cached content."
    """
    return


# ── Request/usage ledger middleware ─────────────────────────────────────────

# The local federation paths are recorded under their own path: a peer's local work.
# Generation requests are recorded too; reading a video job back is not (ADR 0004 section 2).
_LEDGER_PATHS = {"/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/images/generations",
                 "/v1/images/edits", "/v1/videos", "/v1/audio/transcriptions", "/v1/audio/speech",
                 *(f"{federation.LOCAL_FORWARD_PREFIX}/{name}" for name in ("chat/completions", "messages", "responses"))}


def _provider_acceptor(request: Request):
    """Routes whose provider this caller may use, for binding its profiles' base-model references."""
    def accept(entry: dict) -> bool:
        return _provider_permitted(request, catalog.canonical_provider(entry.get("provider")))
    return accept


def _route_acceptor(request: Request, *, plan: bool):
    """Which routes a base-model name may resolve to for this caller: ones it may use, and the
    ChatGPT plan only on Chat Completions and Responses (not Anthropic Messages)."""
    def accept(entry: dict) -> bool:
        provider = catalog.canonical_provider(entry.get("provider"))
        if provider == chatgpt_auth.PROVIDER and not plan:
            return False
        return _direct_model_permitted(request, entry["name"]) and _provider_permitted(request, provider)
    return accept


def _redirect_retired_model(request: Request, body: dict, *, plan: bool = False) -> str:
    """The concrete model a request is served by (docs/adr/0002-layered-model-catalog.md).

    A retired name is served by its successor, noted for the response headers; a
    base-model name by its route. The body names the concrete route, so pricing,
    the ledger and pool failover see the model actually used. Profile executions
    route by their registered bindings and are never rewritten.
    """
    model = body.get("model", "")
    if (not isinstance(model, str) or getattr(request.state, "profile_execution", None) is not None
            or getattr(request.state, "federation_local", False)):
        return model
    successor = retirement_redirect(model)
    if successor is not None:
        if not _direct_model_permitted(request, successor):
            return model  # the catalog changed since the request was authorized; serve nothing new
        request.state.model_redirect = (model, successor)
    else:
        successor = base_model_route(model, accept=_route_acceptor(request, plan=plan), caller=_caller_scope(request))
        if successor is None:
            return model
        request.state.base_route = (model, successor)
        if model in local_runtime.MODELS and not _direct_model_permitted(request, successor):
            # A local AI model's name is a route name: listing it never permits another route
            # (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 1); _resolve_for
            # refuses the same reroute.
            return model
    body["model"] = successor
    return successor


def _set_ledger_ctx(request: Request, model: str, info, is_stream: bool = False) -> None:
    """Stash served-model context for the ledger middleware.

    Handlers call this after ``resolve()`` finalizes the served model. The
    middleware reads it after the response is built.
    ``is_stream`` is the client-facing stream flag (whether the client receives
    an SSE stream), which the middleware needs because Starlette wraps every
    response from ``call_next`` in a StreamingResponse regardless of type.
    """
    profile_execution = getattr(request.state, "profile_execution", None)
    request.state.ledger_ctx = {
        "model": model,
        "provider": info.provider,
        "provider_model_id": info.provider_model_id,
        "is_stream": bool(is_stream),
        "profile_id": getattr(profile_execution, "profile_id", None),
        "profile_namespace": getattr(profile_execution, "namespace", None),
        "profile_version": getattr(profile_execution, "gateway_version", None),
    }
    # Workspace-pool failover context: lets src.upstream retry the request
    # against the next pool member (other workspace serving the same model)
    # when this provider fails hard. Set alongside ledger ctx so every
    # protocol handler gets pooling without per-call-site wiring.
    request.state.pool_ctx = PoolContext(
        model_key=model,
        provider=info.provider,
        base_url=info.base_url,
        api_key=info.api_key,
        protocol=info.protocol,
        api_style=getattr(info, "api_style", ""),
        provider_model_id=info.provider_model_id,
    )


def _usage_fragment_from_sse_line(line: str) -> tuple[str, dict] | None:
    """Extract an authoritative usage fragment from one SSE data line.

    Anthropic splits usage across ``message_start`` (input/cache) and
    ``message_delta`` (output). The caller must merge those fragments and only
    consider them complete after the final delta. Chat and Responses usage
    blocks are complete in one event.
    """
    s = line.strip()
    if not s.startswith("data:"):
        return None
    payload = s[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    event_type = data.get("type")
    if event_type == "message_start":
        usage = (data.get("message") or {}).get("usage")
        if usage_has_ledger_data(usage):
            return "initial", usage
    if event_type == "message_delta":
        usage = data.get("usage")
        if usage_has_ledger_data(usage):
            return "final", usage
    usage = data.get("usage")
    if usage_has_ledger_data(usage):
        return "complete", usage
    resp = data.get("response")
    if isinstance(resp, dict) and usage_has_ledger_data(resp.get("usage")):
        return "complete", resp["usage"]
    return None


def _sse_error_from_line(line: str) -> str | None:
    """Return a redacted stream error message from one SSE data line."""
    s = line.strip()
    if not s.startswith("data:"):
        return None
    payload = s[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    error = data.get("error")
    if isinstance(error, dict):
        return safe_media_error(str(error.get("message") or error.get("type") or "upstream stream error")[:500])
    if data.get("type") == "error":
        return safe_media_error(str(data.get("message") or error or data.get("code") or "upstream stream error")[:500])
    response = data.get("response")
    if data.get("type") == "response.failed" and isinstance(response, dict):
        response_error = response.get("error")
        if isinstance(response_error, dict):
            return safe_media_error(str(response_error.get("message") or response_error.get("code") or "response failed")[:500])
    return None


USAGE_TAG_HEADER = "X-Model-Gateway-Usage-Tag"
_USAGE_TAG = re.compile(r"^[A-Za-z0-9._:-]{1,120}$")


def _usage_tag(request: Request) -> str | None:
    """The client's label for this request (docs/usage-tags.md); an invalid one is ignored, never an error."""
    value = request.headers.get(USAGE_TAG_HEADER, "").strip()
    return value if _USAGE_TAG.fullmatch(value) else None


def _usage_owner(request: Request) -> str | None:
    """Who may read back a tagged request: the consumer credential that sent it, else the kind of key."""
    identity = getattr(request.state, "auth_identity", None)
    if identity is None:
        return None
    principal = getattr(identity, "principal", None)
    return f"consumer:{principal.credential_id}" if principal is not None else identity.kind


def _caller_scope(request: Request) -> cost_limits.CallerScope:
    """Identify the caller's source (consumer/key kind/peer) and credential id for cost limits."""
    peer = getattr(request.state, "federation_source", None)
    if peer:
        return cost_limits.CallerScope(source=f"peer:{str(peer).strip().lower()}", credential=None)
    identity = getattr(request.state, "auth_identity", None)
    if identity is None:
        return cost_limits.CallerScope()
    principal = getattr(identity, "principal", None)
    if principal is not None:
        return cost_limits.CallerScope(source=principal.consumer, credential=principal.credential_id)
    return cost_limits.CallerScope(source=identity.kind, credential=None)


def _ledger_record(
    endpoint: str, method: str, model: str | None, provider: str | None,
    provider_model_id: str | None, status: int | None, latency_ms: int | None,
    is_stream: bool, usage_dict: dict | None, pricing: dict | None,
    pricing_status: str = "unknown", error: str | None = None,
    profile_id: str | None = None, profile_namespace: str | None = None,
    profile_version: int | None = None, usage_tag: str | None = None, usage_owner: str | None = None,
    caller_source: str | None = None, caller_credential: str | None = None,
) -> None:
    """Best-effort: normalize usage, estimate cost, insert a ledger row."""
    try:
        usage = extract_usage({"usage": usage_dict}) if usage_dict else extract_usage(None)
        cost = estimate_cost(usage, pricing, pricing_status=pricing_status)
        ledger.record(
            endpoint=endpoint, method=method, model=model, provider=provider,
            provider_model_id=provider_model_id, status=status, latency_ms=latency_ms,
            is_stream=is_stream, usage=usage, cost=cost, error=error,
            profile_id=profile_id, profile_namespace=profile_namespace,
            profile_version=profile_version,
            usage_tag=usage_tag if usage_owner else None, usage_owner=usage_owner if usage_tag else None,
            caller_source=caller_source, caller_credential=caller_credential,
        )
        if provider and cost.cost_usd:
            cost_limits.check_post_request_alerts(
                provider,
                providers._load_config(),
                caller=cost_limits.CallerScope(source=caller_source, credential=caller_credential),
                config_path=providers.CONFIG_PATH,
            )
    except Exception as exc:  # noqa: BLE001 - ledger must never break requests
        log.warning("ledger record failed: %s", exc)


@app.middleware("http")
async def ledger_middleware(request: Request, call_next):
    """Record one ledger row per /v1/* model request.

    Starlette wraps every response from ``call_next`` in a StreamingResponse,
    so we cannot inspect ``response.body`` or rely on ``isinstance``. Instead
    we branch on the client-facing ``is_stream`` flag stashed by the handler:
      - streaming: tee SSE chunks, capture the final usage block, record after
        the stream completes (no buffering, preserves streaming UX).
      - non-streaming: buffer the full body, parse JSON for a usage block,
        record, and re-emit the buffered bytes.
    Errors before model resolution still produce a row (null model/tokens).
    Until its row is written, the request is listed in :mod:`src.inflight`.
    """
    if request.url.path not in _LEDGER_PATHS or request.method != "POST":
        return await call_next(request)
    token = inflight.start(request.url.path, request.state)
    streaming = False
    try:
        response, streaming = await _ledger_response(request, call_next, lambda: inflight.finish(token))
        return response
    finally:
        if not streaming:
            inflight.finish(token)


async def _ledger_response(request: Request, call_next, stream_done) -> tuple[Response, bool]:
    """The response with its ledger row recorded; True when a stream records it (and calls ``stream_done``) later."""
    start = time.time()
    response = await call_next(request)
    redirect = getattr(request.state, "model_redirect", None)
    if redirect is not None:
        response.headers["Deprecation"] = "true"
        response.headers["X-Model-Gateway-Model-Redirect"] = f"{redirect[0]} -> {redirect[1]}"
    spot = getattr(request.state, "spot_fallback_used", None)
    if spot is not None:
        response.headers["X-Model-Gateway-Spot-Fallback"] = f"{spot.spot_model} -> {spot.model}"
    tier = getattr(request.state, "reasoning_tier", None)
    if tier is not None:
        response.headers["X-Model-Gateway-Reasoning-Tier"] = tier
        response.headers["X-Model-Gateway-Reasoning-Policy"] = reasoning_tiers.TIER_POLICY
        # A model without thinking ignores the tier and reports no level.
        level = getattr(request.state, "reasoning_level", None)
        if level is not None:
            response.headers["X-Model-Gateway-Reasoning-Level"] = level
    latency_ms = int((time.time() - start) * 1000)
    ctx = getattr(request.state, "ledger_ctx", None) or {}
    model = ctx.get("model")
    provider = ctx.get("provider")
    provider_model_id = ctx.get("provider_model_id")
    profile_id = ctx.get("profile_id")
    profile_namespace = ctx.get("profile_namespace")
    profile_version = ctx.get("profile_version")
    is_stream = bool(ctx.get("is_stream"))
    try:
        pricing = pricing_for(model) if model else None
        pricing_status = pricing_status_for(model) if model else "unknown"
    except Exception as exc:  # noqa: BLE001 - ledger lookup must not break responses
        log.warning("ledger pricing lookup failed for %r: %s", model, exc)
        pricing = None
        pricing_status = "unknown"
    status = response.status_code

    caller = _caller_scope(request)
    tagged = {
        "usage_tag": _usage_tag(request),
        "usage_owner": _usage_owner(request),
        "caller_source": caller.source,
        "caller_credential": caller.credential,
    }
    if ctx.get("record_without_body"):
        _ledger_record(
            request.url.path, "POST", model, provider, provider_model_id,
            status, latency_ms, False, None, pricing, pricing_status,
            None, profile_id, profile_namespace, profile_version, **tagged,
        )
        return response, False

    if is_stream:
        original_iter = response.body_iterator
        usage_capture = {"usage": None, "initial": None, "error": None}
        sse_buffer = ""

        def capture_line(line: str) -> None:
            stream_error = _sse_error_from_line(line)
            if stream_error is not None:
                usage_capture["error"] = stream_error
            fragment = _usage_fragment_from_sse_line(line)
            if fragment is None:
                return
            kind, usage = fragment
            if kind == "initial":
                usage_capture["initial"] = dict(usage)
            elif kind == "final":
                usage_capture["usage"] = {
                    **(usage_capture["initial"] or {}),
                    **usage,
                }
            else:
                usage_capture["usage"] = {
                    **(usage_capture["usage"] or {}),
                    **usage,
                }

        async def wrapped_iter():
            nonlocal sse_buffer
            try:
                async for chunk in original_iter:
                    text = chunk if isinstance(chunk, str) else bytes(chunk).decode("utf-8", errors="replace")
                    sse_buffer += text
                    while "\n" in sse_buffer:
                        line, sse_buffer = sse_buffer.split("\n", 1)
                        capture_line(line)
                    yield chunk
            finally:
                if sse_buffer:
                    capture_line(sse_buffer)
                _ledger_record(
                    request.url.path, "POST", model, provider, provider_model_id,
                    status, latency_ms, True, usage_capture["usage"], pricing,
                    pricing_status, usage_capture["error"],
                    profile_id, profile_namespace, profile_version, **tagged,
                )
                stream_done()

        response.body_iterator = wrapped_iter()
        return response, True

    # Non-streaming: buffer the full body, parse for a usage block, re-emit.
    chunks: list[bytes] = []
    async for chunk in response.body_iterator:
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        chunks.append(chunk)
    body_bytes = b"".join(chunks)

    usage_dict = None
    if body_bytes:
        try:
            parsed = json.loads(body_bytes)
            if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict):
                usage_dict = parsed["usage"]
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    _ledger_record(
        request.url.path, "POST", model, provider, provider_model_id,
        status, latency_ms, False, usage_dict, pricing, pricing_status,
        None, profile_id, profile_namespace, profile_version, **tagged,
    )

    return Response(
        content=body_bytes,
        status_code=status,
        headers=dict(response.headers),
        media_type=response.media_type,
    ), False


@app.get("/v1/usage")
async def tagged_usage(
    request: Request, tag: str | None = None, tag_prefix: str | None = None, since: float | None = None,
):
    """What this client's tagged requests cost (docs/usage-tags.md): exactly ``tag``, or every tag starting with
    ``tag_prefix`` (at least 8 characters), optionally since ``since`` (epoch seconds)."""
    require_client_auth(request)
    owner = _usage_owner(request)
    if (tag is None) == (tag_prefix is None):
        raise HTTPException(status_code=400, detail="Pass exactly one of tag and tag_prefix")
    value = tag if tag is not None else tag_prefix
    if not _USAGE_TAG.fullmatch(value or "") or (tag_prefix is not None and len(tag_prefix) < 8):
        raise HTTPException(status_code=400, detail="Invalid usage tag")
    if owner is None:
        raise HTTPException(status_code=401, detail="Missing or invalid model-gateway client key")
    return JSONResponse(
        ledger.tagged_usage(owner, tag=tag, tag_prefix=tag_prefix, since=since),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "model-gateway"}


def _direct_model_rows(models: list[dict] | None = None) -> list[dict]:
    """Return the existing local discovery rows, field-for-field compatible.

    ``models`` defaults to every available routable identifier; the federation
    export always uses that default.
    """
    data = []
    for m in list_available_models() if models is None else models:
        # Unavailable models (disabled or provider not configured locally) are
        # hidden from clients; admin/debug APIs expose them with reasons.
        caps = _thinking_capabilities(m)
        data.append({
            "id": m.get("id") or m["name"],
            "object": "model",
            "created": 0,
            "owned_by": m.get("provider", "cloud"),
            "thinking": caps["thinking"],
            "thinking_format": caps["thinking_format"],
            "thinking_levels": caps["thinking_levels"],
            "off_supported": caps["off_supported"],
            "default_enabled_level": caps["default_enabled_level"],
            "thinking_tiers": caps["thinking_tiers"],
            "thinking_tier_policy": caps["thinking_tier_policy"],
            "max_reachable": caps["max_reachable"],
            "forwarded_params": caps["forwarded_params"],
            "vision": bool(m.get("vision")),
        })
    return data


def _bounded_catalog_string(value, *, limit: int = 512) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if any(ord(char) < 32 for char in value):
        return ""
    return value[:limit]


def _canonical_model_id(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or len(value) > 256 or any(ord(char) < 32 for char in value):
        return ""
    return value


def _nonnegative_catalog_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


# Optional row fields a client asks for with ``?include=``; older clients keep exact rows.
CANONICAL_OPTIONAL_FIELDS = ("display_name", "zero_data_retention", "family", "base_model", "local_install",
                             "modality", "thinking_tiers", "recommendations", "video_input")


def _canonical_includes(request: Request) -> frozenset[str]:
    requested = {
        field.strip()
        for value in request.query_params.getlist("include")
        for field in value.split(",")
    }
    return frozenset(requested.intersection(CANONICAL_OPTIONAL_FIELDS))


def _canonical_model_rows(inventory: list[dict], include: frozenset[str] = frozenset()) -> list[dict]:
    """Project one safe client row per named logical model, without aliases."""
    rows = []
    for model in inventory:
        model_id = _canonical_model_id(model.get("name"))
        if not model_id:
            continue
        candidates = {
            catalog.canonical_provider(provider)
            for provider in model.get("declared_providers") or []
            if provider
        }
        effective_provider = catalog.canonical_provider(
            model.get("effective_provider") or model.get("provider") or ""
        )
        if not candidates and effective_provider:
            candidates = {effective_provider}
        scope = "local" if candidates and candidates <= catalog.LOCAL_PROVIDERS else "cloud"
        owner = effective_provider if len(candidates) <= 1 else "model_gateway"
        caps = _thinking_capabilities(model)
        row = {
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": owner,
            "scope": scope,
            "available": bool(model.get("available")),
            "enabled": bool(model.get("enabled", True)),
            "availability_reason": _bounded_catalog_string(
                model.get("availability_reason"), limit=128
            ),
            # Provider-layer diagnostics can contain aliases or upstream IDs.
            # Consumers get a stable reason code and render their own message.
            "availability_message": "",
            "context_length": _nonnegative_catalog_int(model.get("context")),
            "max_output_tokens": _nonnegative_catalog_int(model.get("max_output_tokens")),
            "thinking": caps["thinking"],
            "thinking_levels": caps["thinking_levels"],
            "off_supported": caps["off_supported"],
            "default_enabled_level": caps["default_enabled_level"],
            "vision": bool(model.get("vision")),
        }
        if "thinking_tiers" in include:
            row["thinking_tiers"] = caps["thinking_tiers"]
            row["thinking_tier_policy"] = caps["thinking_tier_policy"]
        if "display_name" in include:
            row["display_name"] = _bounded_catalog_string(model.get("display_name"), limit=80)
        if "zero_data_retention" in include:
            # Local models never leave this machine; cloud routes must declare zdr.
            row["zero_data_retention"] = scope == "local" or model.get("zdr") is True
        # Routes to one upstream model share a base_model; "" when the catalog has none.
        for field in ("family", "base_model"):
            if field in include:
                row[field] = _bounded_catalog_string(model.get(field), limit=64)
        if "local_install" in include:
            # "on_demand": a local AI model a request installs (ADR 0003 section 5); "" otherwise.
            row["local_install"] = "on_demand" if model.get("local_install") == "on_demand" else ""
        if "modality" in include:
            row["modality"] = catalog.modality(model)
        if "video_input" in include:
            row["video_input"] = catalog.video_input(model, owner)
        rows.append(row)
    return rows


def _label_by_serving_route(rows: list[dict], request: Request) -> None:
    """Name a base-model row after the route that answers this caller's request for it now.

    The owner's provider order decides who serves a base-model name (ADR 0005): with the ChatGPT
    plan signed in and granted to this caller, ``gpt-6.2-sol`` runs on the plan, not the OpenAI key
    its row names. Its ``owned_by`` and ``display_name`` then say "chatgpt" and "(ChatGPT plan)",
    so a plan model never reads as an API one. Profiles bind such names the same way.
    """
    accept = _route_acceptor(request, plan=True)
    caller = _caller_scope(request)
    entries = {}
    for row in rows:
        if row["scope"] != "cloud":
            continue
        try:
            route = providers.base_model_route(row["id"], accept=accept, caller=caller)
        except Exception:  # noqa: BLE001 — a catalog that can't load never fails the listing; rows keep their names
            return
        if route is None:
            continue
        if not entries:
            entries = {model.get("name"): model for model in effective_model_inventory()}
        served = entries.get(route)
        if served is None:
            continue
        row["owned_by"] = catalog.canonical_provider(served.get("effective_provider") or served.get("provider") or "")
        if "display_name" in row:
            row["display_name"] = _bounded_catalog_string(served.get("display_name"), limit=80) or row["display_name"]
        if "video_input" in row:
            row["video_input"] = catalog.video_input(served, row["owned_by"])
        if "zero_data_retention" in row:
            row["zero_data_retention"] = row["owned_by"] in catalog.LOCAL_PROVIDERS or served.get("zdr") is True


def _on_demand_inventory() -> list[dict]:
    """Inventory rows for the local AI models a request would install (none serves their name
    now), which load once installed."""
    try:
        models = local_runtime.on_demand_models(providers._load_config())
    except Exception:  # noqa: BLE001 — discovery must not fail on local AI state
        return []
    models = [local for local in models if providers.base_model_route(local.name) is None]
    return [{**local.catalog, "name": local.name, "provider": "omlx", "declared_providers": ["omlx"],
             "effective_provider": "omlx", "enabled": True, "available": False,
             "availability_reason": "not_installed", "routable_ids": [local.name], "local_install": "on_demand"}
            for local in models]


def _canonical_cloud_id_map(inventory: list[dict], rows: list[dict]) -> dict[str, str]:
    cloud_ids = {row["id"] for row in rows if row["scope"] == "cloud"}
    result = {}
    for model in inventory:
        canonical = _canonical_model_id(model.get("name"))
        if canonical not in cloud_ids:
            continue
        result[canonical] = canonical
        for route_id in model.get("routable_ids") or []:
            if isinstance(route_id, str) and route_id.strip():
                result[route_id.strip()] = canonical
    return result


def _safe_cloud_model_config(value: object, canonical_ids: dict[str, str]) -> dict:
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in ("model", "text_model", "vision_model"):
        if key not in value:
            continue
        raw_id = value.get(key)
        if not isinstance(raw_id, str) or raw_id.strip() not in canonical_ids:
            return {}
        result[key] = canonical_ids[raw_id.strip()]
    if not any(key in result for key in ("model", "text_model", "vision_model")):
        return {}
    for key, limit in (("label", 128), ("description", 1024), ("source_policy", 128)):
        safe_value = _bounded_catalog_string(value.get(key), limit=limit)
        if safe_value:
            result[key] = safe_value
    return result


def _canonical_cloud_policy(inventory: list[dict], rows: list[dict]) -> tuple[dict, dict]:
    """Return only safe cloud preset fields referencing canonical model IDs."""
    try:
        document = catalog.load_model_info_document(providers.MODEL_INFO_PATH)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        document = {}
    if not isinstance(document, dict):
        document = {}
    canonical_ids = _canonical_cloud_id_map(inventory, rows)

    raw_auto = document.get("auto_models")
    raw_auto = raw_auto if isinstance(raw_auto, dict) else {}
    auto_models: dict = {}
    cloud_auto = _safe_cloud_model_config(raw_auto.get("cloud"), canonical_ids)
    if cloud_auto:
        auto_models["cloud"] = cloud_auto
        if raw_auto.get("default_scope") == "cloud":
            auto_models["default_scope"] = "cloud"
        default_tier = _bounded_catalog_string(raw_auto.get("default_tier"), limit=64)
        if default_tier:
            auto_models["default_tier"] = default_tier

    raw_presets = document.get("model_presets")
    raw_presets = raw_presets if isinstance(raw_presets, dict) else {}
    model_presets: dict = {}
    version = raw_presets.get("version")
    safe_presets = {}
    presets = raw_presets.get("presets")
    if isinstance(presets, dict):
        for raw_tier, raw_config in presets.items():
            tier = _bounded_catalog_string(raw_tier, limit=64)
            if not tier or not isinstance(raw_config, dict):
                continue
            safe_config = {}
            for key in ("label", "intent"):
                value = _bounded_catalog_string(raw_config.get(key))
                if value:
                    safe_config[key] = value
            cloud = _safe_cloud_model_config(raw_config.get("cloud"), canonical_ids)
            if not cloud:
                continue
            safe_config["cloud"] = cloud
            safe_presets[tier] = safe_config
    if safe_presets:
        model_presets["presets"] = safe_presets
        if isinstance(version, int) and not isinstance(version, bool) and version >= 0:
            model_presets["version"] = version
        if raw_presets.get("default_scope") == "cloud":
            model_presets["default_scope"] = "cloud"
        default_tier = _bounded_catalog_string(raw_presets.get("default_tier"), limit=64)
        if default_tier in safe_presets:
            model_presets["default_tier"] = default_tier
    if auto_models.get("default_tier") not in safe_presets:
        auto_models.pop("default_tier", None)
    return auto_models, model_presets


_PROFILE_VARY = "Authorization, X-API-Key, Api-Key, X-Gateway-Key"


def _profile_api_error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message}},
        headers={"Cache-Control": "no-store", "Vary": _PROFILE_VARY},
    )


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite JSON value {value!r} is not allowed")


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


async def _read_profile_manifest(request: Request) -> tuple[object | None, JSONResponse | None]:
    raw = await request.body()
    if len(raw) > 1_048_576:
        return None, _profile_api_error(413, "profile_manifest_too_large", "Profile manifest exceeds 1 MiB")
    try:
        body = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_strict_json_object,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError):
        return None, _profile_api_error(400, "invalid_json", "Invalid JSON body")
    return body, None


def _authorize_profile_api(request: Request, namespace: str, permission: str):
    try:
        return require_consumer_auth(request, permission=permission, namespace=namespace), None
    except HTTPException as exc:
        return None, _profile_api_error(exc.status_code, "profile_access_denied", str(exc.detail))


@app.put("/v1/profiles/{namespace}/snapshot")
async def register_profile_snapshot(namespace: str, request: Request):
    _principal, auth_error = _authorize_profile_api(request, namespace, "profiles:write")
    if auth_error is not None:
        return auth_error
    body, parse_error = await _read_profile_manifest(request)
    if parse_error is not None:
        return parse_error
    try:
        snapshot, etag, _changed = profiles.register(
            namespace,
            body,
            if_match=request.headers.get("if-match"),
            if_none_match=request.headers.get("if-none-match"),
            accept=_provider_acceptor(request),
        )
    except profiles.ProfileError as exc:
        return _profile_api_error(exc.status, exc.code, exc.message)
    if _changed:
        # Keep the local models local profiles use loaded (ADR 0003 section 3).
        from src.admin import sync_local_ai_pins_soon
        sync_local_ai_pins_soon()
    version_path = f"/v1/profiles/{namespace}/snapshot/{snapshot['gateway_version']}"
    return JSONResponse(
        content=snapshot,
        headers={
            "ETag": etag,
            "Cache-Control": "no-store",
            "Vary": _PROFILE_VARY,
            "Content-Location": version_path,
        },
    )


def _pack_status(pack: dict) -> dict:
    """The pack as registered, with the requirements this gateway cannot serve now."""
    return {**pack, "unmet_requires": [name for name in pack.get("requires") or [] if resolve(name) is None]}


@app.put("/v1/catalog/packs/{namespace}")
async def register_catalog_pack(namespace: str, request: Request):
    """Register a consumer's catalog pack (docs/adr/0002-layered-model-catalog.md); replaces the namespace's pack."""
    _principal, auth_error = _authorize_profile_api(request, namespace, "profiles:write")
    if auth_error is not None:
        return auth_error
    try:
        body = await request.json()
    except ValueError:
        return _profile_api_error(400, "invalid_pack", "Invalid JSON body")
    from src import admin, config_io, packs, shipped

    def mutate():
        registered = packs.load()
        others = {ns: pack for ns, pack in registered.items() if ns != namespace}
        overlay = config_io.load_config_full().get("models")
        owner_rows = [row for row in [*(config_io.load_model_info().get("llm") or []),
                                      *(overlay if isinstance(overlay, list) else [])] if isinstance(row, dict)]
        registered[namespace] = packs.validate(
            namespace, body, shipped_rows=shipped.all_shipped_rows(), owner_rows=owner_rows, other_packs=others,
        )
        packs.write(registered)
        return registered[namespace]

    try:
        pack, reload_error = admin._apply_registry_mutation(mutate, extra_paths=lambda: [packs.path()])
    except packs.PackError as exc:
        return _profile_api_error(exc.status, exc.code, str(exc))
    if reload_error is not None:
        return _profile_api_error(422, "invalid_pack", f"Catalog rejected the pack: {reload_error}")
    await admin._regenerate_catalogs()
    discovery.refresh()
    return JSONResponse(content=_pack_status(pack), headers={"Cache-Control": "no-store"})


@app.get("/v1/catalog/packs/{namespace}")
async def get_catalog_pack(namespace: str, request: Request):
    _principal, auth_error = _authorize_profile_api(request, namespace, "profiles:read")
    if auth_error is not None:
        return auth_error
    from src import packs

    pack = packs.load().get(namespace)
    if pack is None:
        return _profile_api_error(404, "pack_not_found", "No catalog pack is registered for this namespace")
    return JSONResponse(content=_pack_status(pack), headers={"Cache-Control": "no-store"})


@app.delete("/v1/catalog/packs/{namespace}")
async def delete_catalog_pack(namespace: str, request: Request):
    _principal, auth_error = _authorize_profile_api(request, namespace, "profiles:write")
    if auth_error is not None:
        return auth_error
    from src import admin, packs

    def mutate():
        registered = packs.load()
        if registered.pop(namespace, None) is None:
            raise packs.PackError(404, "pack_not_found", "No catalog pack is registered for this namespace")
        packs.write(registered)

    try:
        _result, reload_error = admin._apply_registry_mutation(mutate, extra_paths=lambda: [packs.path()])
    except packs.PackError as exc:
        return _profile_api_error(exc.status, exc.code, str(exc))
    if reload_error is not None:
        return _profile_api_error(422, "invalid_pack", f"Catalog rejected the change: {reload_error}")
    await admin._regenerate_catalogs()
    discovery.refresh()
    return Response(status_code=204)


@app.get("/v1/profiles/{namespace}/snapshot")
async def get_latest_profile_snapshot(namespace: str, request: Request):
    _principal, auth_error = _authorize_profile_api(request, namespace, "profiles:read")
    if auth_error is not None:
        return auth_error
    try:
        snapshot, etag = profiles.get_snapshot(namespace)
    except profiles.ProfileError as exc:
        return _profile_api_error(exc.status, exc.code, exc.message)
    headers = {
        "ETag": etag,
        "Vary": _PROFILE_VARY,
        "Cache-Control": profiles.cache_control(immutable=False),
        "Content-Location": f"/v1/profiles/{namespace}/snapshot/{snapshot['gateway_version']}",
    }
    if profiles.if_none_match_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return JSONResponse(content=snapshot, headers=headers)


@app.get("/v1/profiles/{namespace}/snapshot/{gateway_version}")
async def get_profile_snapshot_version(namespace: str, gateway_version: str, request: Request):
    _principal, auth_error = _authorize_profile_api(request, namespace, "profiles:read")
    if auth_error is not None:
        return auth_error
    if not gateway_version.isdigit() or int(gateway_version) < 1:
        return _profile_api_error(404, "profile_not_found", "Profile snapshot version not found")
    try:
        snapshot, etag = profiles.get_snapshot(namespace, int(gateway_version))
    except profiles.ProfileError as exc:
        return _profile_api_error(exc.status, exc.code, exc.message)
    headers = {
        "ETag": etag,
        "Vary": _PROFILE_VARY,
        "Cache-Control": profiles.cache_control(immutable=True),
        "Content-Location": f"/v1/profiles/{namespace}/snapshot/{gateway_version}",
    }
    if profiles.if_none_match_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return JSONResponse(content=snapshot, headers=headers)


def _restricted_principal(identity):
    """The consumer principal with a ``models`` allowlist behind ``identity``, if any."""
    principal = identity.principal
    return principal if principal is not None and principal.models is not None else None


def _permitted_inventory(principal, inventory: list[dict]) -> list[dict]:
    """The inventory a credential with ``models`` may call
    (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 2).

    Its listed entries, and each listed base model under its own name with the
    capabilities of the route that name resolves to now. Routes it does not list
    are not shown.
    """
    rows = [model for model in inventory
            if providers.direct_model_permitted(model.get("name"), principal.models, principal.namespaces)]
    identifiers = {route_id for model in inventory for route_id in model.get("routable_ids") or []}
    by_name = {model.get("name"): model for model in inventory}
    for name in sorted(principal.models - identifiers):
        route = by_name.get(providers.base_model_route(name))  # where a request for it goes
        if route is not None:
            rows.append({**route, "name": name, "id": name, "routable_ids": [name]})
    return rows


def _chat_inventory(inventory: list[dict]) -> list[dict]:
    """Chat models only: media models are discovered on request (ADR 0004 section 2)."""
    return [model for model in inventory if catalog.modality(model) == "chat"]


def _include_modality(request: Request) -> bool:
    return "modality" in {
        field.strip() for value in request.query_params.getlist("include") for field in value.split(",")
    }


def _media_model_rows(inventory: list[dict]) -> list[dict]:
    """``/v1/models`` rows for available image, video and audio models. An owner's custom profile
    (src.media_runtime) also names the curated model it builds on, as ``custom_base``, and what it is for,
    as ``custom_description``, when the owner described it."""
    return [
        {
            "id": route_id,
            "object": "model",
            "created": 0,
            "owned_by": model.get("provider", ""),
            "modality": catalog.modality(model),
            **({"custom_base": model["custom_base"]} if isinstance(model.get("custom_base"), str) else {}),
            **({"custom_description": model["custom_description"]}
               if isinstance(model.get("custom_description"), str) and model["custom_description"] else {}),
        }
        for model in inventory
        if catalog.modality(model) != "chat" and model.get("available")
        for route_id in model.get("routable_ids") or []
    ]


@app.get("/v1/models")
async def list_models(request: Request):
    principal = _restricted_principal(require_client_auth(request))
    inventory = effective_model_inventory()
    if principal is not None:
        inventory = _permitted_inventory(principal, inventory)
    if principal is None:
        data = _direct_model_rows()
    else:
        data = _direct_model_rows([
            {**model, "id": route_id}
            for model in _chat_inventory(inventory) if model.get("available")
            for route_id in model.get("routable_ids") or []
        ])
    local_ids = {m.get("id") for m in list_routable_models()}
    data.extend({**row, **_tier_fields(*_imported_reasoning_inputs(row))}
                for row in federation.manager().imported_rows()
                if row["id"] not in local_ids and (principal is None or row["id"] in principal.models))
    if _include_modality(request):
        for row in data:
            row["modality"] = "chat"
        data.extend(_media_model_rows(inventory))
    return {"object": "list", "data": data}


@app.get("/v1/models/canonical")
async def list_canonical_models(request: Request):
    """Return one authenticated, safe row per logical gateway model."""
    principal = _restricted_principal(require_client_auth(request))
    include = _canonical_includes(request)
    inventory = effective_model_inventory()
    if "local_install" in include:
        names = {model.get("name") for model in inventory}
        inventory += [row for row in await run_in_threadpool(_on_demand_inventory) if row["name"] not in names]
    if principal is not None:
        inventory = _permitted_inventory(principal, inventory)
    if "modality" not in include:
        inventory = _chat_inventory(inventory)
    rows = _canonical_model_rows(inventory, include)
    _label_by_serving_route(rows, request)
    auto_models, model_presets = _canonical_cloud_policy(inventory, rows)
    extra = {}
    if "recommendations" in include:
        # Filter after caller-specific route labelling. Never substitute another provider
        # (including a paid key for the plan), or advertise an ungranted recommendation.
        from src import directory

        options = recommendations.candidates(inventory, await run_in_threadpool(directory.load_state))
        active = recommendations.resolve(providers._load_config(), options)
        owners = {row["id"]: row["owned_by"] for row in rows if row["available"]}
        extra["recommendations"] = {
            slot: name for slot, name in active.items()
            if name in owners and owners[name] == catalog.canonical_provider(options[slot][name]["provider"])
            and _provider_permitted(request, owners[name]) and _direct_model_permitted(request, name)
        }
    return {
        **extra,
        "object": "list",
        "data": rows,
        "auto_models": auto_models,
        "model_presets": model_presets,
    }


def _local_route(model: str, inventory: dict[str, dict]) -> bool:
    """Whether ``model`` stays on this Mac: its whole route closure is loopback oMLX and it has
    no configured model fallback (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 4)."""
    entry = providers._load_models().get(model)
    if entry is None:
        return False
    try:
        closure = profiles._route_closure(entry["name"], locality="local_only", inventory=inventory)
    except profiles.ProfileError:
        return False
    return "fallback" not in closure


def _federation_rows(schema_version: int) -> list[dict]:
    # A ChatGPT plan is the owner's: peers can't use it (_provider_permitted), so it isn't offered.
    models = providers._load_models()
    rows = [row for row in _direct_model_rows()
            if catalog.canonical_provider((models.get(row["id"]) or {}).get("provider")) != chatgpt_auth.PROVIDER]
    if schema_version < 2:
        return rows
    inventory = profiles._inventory_by_name()
    for row in rows:
        row["locality"] = "local" if _local_route(row["id"], inventory) else "cloud"
        entry = models.get(row["id"]) or {}
        base_model = entry.get("base_model")
        # As here (providers.resolve_base_model), a pack's model never answers a base-model name.
        if isinstance(base_model, str) and base_model and (entry.get("origin") or {}).get("layer") != "pack":
            row["base_model"] = base_model
    return rows


@app.get("/v1/federation/catalog")
async def federation_catalog(request: Request):
    """Return direct local routes to an explicitly configured peer (``?schema_version=2`` adds locality)."""
    manager = federation.manager()
    try:
        validate_credential_separation()
    except (OSError, UnicodeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="model-gateway authentication is misconfigured") from exc
    manager.authenticate_catalog_request(request)
    schema_version = 2 if request.query_params.get("schema_version") == "2" else 1
    payload = manager.build_catalog(_federation_rows(schema_version), schema_version)
    return JSONResponse(content=payload, headers={federation.SOURCE_HEADER: manager.config.node_id})


async def _local_forward(request: Request, path: str, handler):
    """A trusted peer's local work: served only by this Mac's own oMLX, with no redirect, reroute
    or model fallback (ADR 0003 section 4). Only peer forwards may use it."""
    if not federation.manager().has_forwarding_headers(request):
        return _peer_forward_error(path, HTTPException(status_code=403, detail="the local federation path is for peers"))
    request.state.federation_local = True
    request.state.disable_model_fallback = True
    return await handler(request)


@app.post(f"{federation.LOCAL_FORWARD_PREFIX}/chat/completions")
async def local_forward_chat_completions(request: Request):
    return await _local_forward(request, "/v1/chat/completions", chat_completions)


@app.post(f"{federation.LOCAL_FORWARD_PREFIX}/messages")
async def local_forward_messages(request: Request):
    return await _local_forward(request, "/v1/messages", messages)


@app.post(f"{federation.LOCAL_FORWARD_PREFIX}/responses")
async def local_forward_responses(request: Request):
    return await _local_forward(request, "/v1/responses", create_response)


@app.get("/v1/debug/thinking")
async def debug_thinking(request: Request):
    """Read-only matrix of per-model thinking forwarding, derived at runtime.

    Surfaces, for every routable model, which thinking params the dispatch
    actually forwards upstream under a max-effort probe — making silent gaps
    (e.g. zai dropping reasoning_effort) visible without reading the source.
    """
    principal = _restricted_principal(require_client_auth(request))
    seen: dict[str, dict] = {}
    if principal is None:
        for m in list_routable_models():
            seen.setdefault(m.get("name") or m["id"], m)
    else:
        for m in _chat_inventory(_permitted_inventory(principal, effective_model_inventory())):
            seen.setdefault(m["name"], m)
    rows = []
    for name, m in seen.items():
        caps = _thinking_capabilities(m)
        rows.append({
            "name": name,
            "provider": m.get("provider", ""),
            "provider_model_id": m.get("provider_model_id", ""),
            "thinking": caps["thinking"],
            "thinking_format": caps["thinking_format"],
            "thinking_levels": caps["thinking_levels"],
            "off_supported": caps["off_supported"],
            "default_enabled_level": caps["default_enabled_level"],
            "thinking_tiers": caps["thinking_tiers"],
            "thinking_tier_policy": caps["thinking_tier_policy"],
            "forwarded_params": caps["forwarded_params"],
            "max_reachable": caps["max_reachable"],
        })
    by_format: dict[str, int] = {}
    for r in rows:
        by_format[r["thinking_format"]] = by_format.get(r["thinking_format"], 0) + 1
    reachable = sum(1 for r in rows if r["max_reachable"])
    return {
        "note": "Effective model-specific capabilities plus runtime introspection of "
                "_apply_gateway_reasoning. forwarded_params are upstream keys sent for "
                "the model's strongest supported enabled level; max_reachable means a "
                "level-carrying param (effort/budget) reaches upstream.",
        "summary": {
            "models": len(rows),
            "max_reachable": reachable,
            "max_unreachable": len(rows) - reachable,
            "by_format": by_format,
        },
        "models": rows,
    }


# ── OpenAI Responses API endpoint (Codex CLI) ────────────────────────────────


@app.post("/v1/responses")
async def create_response(request: Request):
    """OpenAI Responses API — for Codex CLI compatibility.

    Translates Responses API requests to Chat Completions, forwards to cloud
    provider, then translates results back to Responses format.
    """
    auth_error = _require_model_request_auth(request, "/v1/responses")
    if auth_error is not None:
        return auth_error
    try:
        body = await _read_json_body_bounded(request)
    except _RequestBodyTooLarge:
        return _error_openai(413, "invalid_request_error", "Request body exceeds the byte limit")
    except ValueError:
        return _error_openai(400, "invalid_request_error", "Invalid JSON body")

    profile_vision_body = responses_to_chat(body, warn_missing_signatures=False)
    video_read = _responses_video(body)
    profile_error = _prepare_profile_execution(
        request,
        "/v1/responses",
        body,
        protocol="openai_responses",
        has_image=video_read or _payload_has_image(profile_vision_body) or _payload_has_unsupported_image_file(profile_vision_body),
    )
    if profile_error is not None:
        return profile_error
    tier_error = _take_reasoning_tier(request, body, _error_openai)
    if tier_error is not None:
        return tier_error
    requested = body.get("model")
    model = _redirect_retired_model(request, body, plan=True)
    resolved = getattr(request.state, "base_route", None)
    fallback_body = copy.deepcopy({**body, "model": requested}) if resolved and not video_read else None
    response = await _serve_responses(request, body, model)
    if fallback_body is not None:
        retry_model = _retry_after_base_route_exhausted(request, fallback_body, resolved, response, plan=True)
        if retry_model is not None:
            return await _serve_responses(request, fallback_body, retry_model)
    return response


async def _serve_responses(request: Request, body: dict, model: str):
    """Serve a Responses request for its resolved route ``model``."""
    is_stream = body.get("stream", False)
    inbound_source = getattr(request.state, "federation_source", None)
    if inbound_source:
        model_error = _validate_inbound_peer_model(request, "/v1/responses", model)
        if model_error is not None:
            return model_error
    info = _resolve_for(request, model)
    video_read = _responses_video(body)
    if video_read and not info:
        return _error_openai(404, "invalid_request_error", "No verified video route is available.")
    if not inbound_source and not info:
        forwarded = await _forward_imported_if_known(request, "/v1/responses", body)
        if forwarded is not None:
            return forwarded
        installing = await _install_on_demand(request, "/v1/responses", model)
        if installing is not None:
            return installing
    if not info:
        return _error_openai(404, "invalid_request_error", _model_error_message(model))
    if (non_chat := _non_chat_model_message(model, info)) is not None:
        return _error_openai(400, "invalid_request_error", non_chat)
    thinking_error = _thinking_validation_response(request, body, info, _error_openai)
    if thinking_error is not None:
        return thinking_error

    _set_ledger_ctx(request, model, info, is_stream=is_stream)
    cost_error = _cost_limit_error(info, request, _error_openai)
    if cost_error is not None:
        return cost_error
    if video_read:
        error = _prepare_video(request, body, info, "video_read")
        if error is not None:
            return error
        if info.provider == "openrouter":
            apply_openrouter_routing(body, info.quirks)
    _inject_responses_instruction(body, info.system_instruction)
    _strip_gateway_controls(body)
    if info.provider == chatgpt_auth.PROVIDER:
        return await _handle_responses_plan(body, info, model, request, is_stream)
    # Images are inspected on the Chat translation. A vision model keeps its
    # Responses body unchanged; for a text-only one each image becomes a note,
    # in the native body too, so native Responses routes keep their path.
    vision_chat = responses_to_chat(body, warn_missing_signatures=_needs_gemini_thought_signatures(info))
    images_omitted, image_error = _prepare_images(vision_chat, model, info, "/v1/responses", _error_openai)
    if image_error:
        return image_error

    # Anthropic models don't support Responses API directly — translate via Messages
    if info.protocol == "anthropic":
        # Translate Responses → Anthropic Messages, forward, translate back.
        # With images omitted, translate the image-free Chat representation.
        return await _handle_responses_anthropic(
            body, info, model, request,
            chat_body=vision_chat if images_omitted else None,
        )

    # OpenAI models support Responses natively. Models with api_style
    # "open_responses" (Databricks workspace Open Responses endpoint, e.g.
    # gpt-6-astra) take the same native path: their upstream rejects function
    # tools with reasoning on /chat/completions, so do not translate
    # Responses+tools requests down to Chat Completions.
    if info.provider == "openai" or getattr(info, "api_style", "") == "open_responses" or video_read:
        if not info.vision:
            _omit_responses_images(body)
        body["model"] = info.provider_model_id
        _apply_gateway_reasoning(body, info, target_api="responses", request=request)
        _drop_openai_reasoning_sampling(body, info, _responses_effort(body))
        request.state.api_key = info.api_key
        fwd = _forward_headers(request, provider=info.provider)
        endpoint = _upstream_endpoint(info, "/responses")
        log.info("Responses %s -> %s native (stream=%s)", model, info.provider, is_stream)
        return await _handle_openai_responses_passthrough(endpoint, body, fwd, is_stream, provider=info.provider, request=request)

    # Translate Responses → Chat Completions
    chat_req = vision_chat
    _inject_openai_system_instruction(chat_req, info.system_instruction)
    chat_req["model"] = info.provider_model_id
    _remap_max_tokens_for_provider(chat_req, info.provider)
    endpoint = _upstream_endpoint(info, "/chat/completions")

    for key in ("reasoning", "reasoning_effort", "thinking", "output_config", "chat_template_kwargs"):
        if key in body and key not in chat_req:
            chat_req[key] = body[key]
    thinking_enabled = _apply_gateway_reasoning(chat_req, info, target_api="chat", request=request)
    quirk_error = _apply_openai_request_quirks(chat_req, info)
    if quirk_error:
        return _error_openai(400, "invalid_request_error", quirk_error)
    _strip_fireworks_unsupported_message_fields(chat_req, info)
    _drop_unused_prompt_cache_key(chat_req, info)
    _compress_fireworks_inline_images(chat_req, info)
    if _is_openrouter_gemini(info):
        _enable_openrouter_gemini_prompt_cache(chat_req)
    if thinking_enabled:
        log.info("  Reasoning enabled for %s via %s", model, _infer_thinking_format(info, "chat"))

    # Debug: log tool_calls in messages to diagnose invalid JSON errors
    for msg in chat_req.get("messages", []):
        for tc in msg.get("tool_calls", []):
            fn = tc.get("function", {})
            args = fn.get("arguments", "")
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
            except (json.JSONDecodeError, TypeError):
                log.error("INVALID tool_call args for %s: type=%s value=%r", fn.get("name"), type(args).__name__, str(args)[:300])

    # Attach API key to request.state so _forward_headers can use it
    request.state.api_key = info.api_key
    fwd = _forward_headers(request, provider=info.provider)

    log.info("Responses %s -> %s (stream=%s)", model, info.provider, is_stream)
    resp_tools = body.get("tools", [])
    if resp_tools:
        tool_names = [t.get("name", "?") for t in resp_tools]
        log.info("  Tools: %s", tool_names)

    # Google's OpenAI-compatible endpoint may not include extra_content.google.thought_signature
    # in streaming deltas. For tool requests, use non-streaming upstream to guarantee we capture
    # thought_signatures (Gemini 3 requires them on functionCall parts).
    google_with_tools = (info.provider == "google" or _is_openrouter_gemini(info)) and bool(resp_tools)

    if is_stream and not google_with_tools:
        # Force streaming for the upstream request
        chat_req["stream"] = True
        return await _handle_responses_stream(endpoint, chat_req, model, fwd, info=info, request=request)
    if is_stream and google_with_tools:
        # Use non-streaming upstream to capture thought_signatures reliably
        chat_req.pop("stream", None)
        return await _handle_responses_stream_google(endpoint, chat_req, model, fwd, info=info, request=request)

    # Non-streaming client response
    if google_with_tools:
        # Non-streaming upstream for Google+tools to capture thought_signatures
        async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
            try:
                resp = await _retry_post_with_model_fallback(
                    client, endpoint, json=chat_req, headers=fwd,
                    provider=info.provider, request=request,
                )
            except httpx.ConnectError:
                return _error_openai(502, "api_error", "Cannot connect to Google API")
            except Exception as e:
                return _error_openai(502, "api_error", f"Google error: {e}")

        if resp.status_code != 200:
            return upstream_error_openai(resp, resp.text, "Google")

        openai_resp = resp.json()

        # Capture and cache thought_signatures
        for tc in (openai_resp.get("choices", [{}])[0].get("message", {}).get("tool_calls") or []):
            ec = tc.get("extra_content")
            if ec:
                tc_id = tc.get("id", "")
                store_from_extra_content(tc_id, ec)
                ts = (ec.get("google") or {}).get("thought_signature")
                if ts:
                    log.info("signature_cache: captured thought_signature from non-streaming response for %s", tc_id)
    else:
        # Stream from Fireworks (required for max_tokens > 4096)
        chat_req["stream"] = True
        _maybe_stream_options(chat_req, info)

        client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
        try:
            resp = await _retry_send_stream_with_model_fallback(
                client, endpoint, json=chat_req, headers=fwd,
                provider=info.provider, request=request,
            )
        except httpx.ConnectError:
            await client.aclose()
            return _error_openai(502, "api_error", "Cannot connect to cloud provider")
        except Exception as e:
            await client.aclose()
            return _error_openai(502, "api_error", f"Provider error: {e}")

        if resp.status_code != 200:
            err_body = await resp.aread()
            await resp.aclose()
            await client.aclose()
            return upstream_error_openai(resp, err_body.decode(errors="replace"), "Provider")

        try:
            openai_resp = await _collect_stream(resp)
        except Exception as e:
            return _error_openai(502, "api_error", f"Stream collection failed: {e}")
        finally:
            await resp.aclose()
            await client.aclose()

    result = chat_to_responses(openai_resp, model)

    # Log cache hit rate
    usage = openai_resp.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if prompt_tokens and cached:
        log.info("Cache hit: %d/%d prompt tokens cached (%.0f%%)", cached, prompt_tokens, cached / prompt_tokens * 100)

    return JSONResponse(content=result)


async def _handle_openai_responses_passthrough(endpoint: str, body: dict, headers: dict, is_stream: bool, provider: str = "", request: Request | None = None):
    """Forward Responses API requests directly to OpenAI."""
    if is_stream:
        client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
        try:
            # Pool-aware send: astra-pool style workspace failover (and any
            # configured model fallback) engage through request.state.pool_ctx.
            resp = await _retry_send_stream_with_model_fallback(
                client, endpoint, json=body, headers=headers,
                provider=provider, request=request,
            )
        except httpx.ConnectError:
            await client.aclose()
            return _error_openai(502, "api_error", "Cannot connect to OpenAI API")
        except Exception as e:
            await client.aclose()
            return _error_openai(502, "api_error", f"OpenAI error: {e}")

        if resp.status_code != 200:
            err_body = await resp.aread()
            await resp.aclose()
            await client.aclose()
            return upstream_error_openai(resp, err_body.decode(errors="replace"), "OpenAI")

        async def event_generator():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            except httpx.TimeoutException as exc:
                log.warning("OpenAI Responses stream timed out: %s", exc)
                yield _stream_error_event("Provider stream timed out before completing")
            except httpx.HTTPError as exc:
                log.warning("OpenAI Responses stream failed: %s", exc)
                yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
            finally:
                await resp.aclose()
                await client.aclose()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            # Pool-aware send: workspace failover via request.state.pool_ctx.
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=body, headers=headers,
                provider=provider, request=request,
            )
        except httpx.ConnectError:
            return _error_openai(502, "api_error", "Cannot connect to OpenAI API")
        except Exception as e:
            return _error_openai(502, "api_error", f"OpenAI error: {e}")

    if resp.status_code != 200:
        return upstream_error_openai(resp, resp.text, "OpenAI")

    try:
        content = resp.json()
    except ValueError:
        return _error_openai(502, "api_error", f"OpenAI returned invalid JSON: {resp.text[:500]}")

    return JSONResponse(status_code=resp.status_code, content=content)


async def _handle_responses_stream(endpoint: str, chat_req: dict, model: str, headers: dict, info=None, request: Request | None = None):
    """Handle streaming Responses API request."""
    provider = getattr(info, "provider", "") if info is not None else ""
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=chat_req, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error_openai(502, "api_error", "Cannot connect to cloud provider")
    except Exception as e:
        await client.aclose()
        return _error_openai(502, "api_error", f"Provider error: {e}")

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error_openai(resp, err_body.decode(errors="replace"), "Provider")

    async def event_generator():
        try:
            async for event in translate_responses_stream(resp.aiter_bytes(), model):
                yield event
        except httpx.TimeoutException as exc:
            log.warning("Responses stream timed out for %s: %s", model, exc)
            yield _stream_error_event("Provider stream timed out before completing")
        except httpx.HTTPError as exc:
            log.warning("Responses stream failed for %s: %s", model, exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_responses_stream_google(endpoint: str, chat_req: dict, model: str, headers: dict, info=None, request: Request | None = None):
    """Handle streaming Responses API for Google+tools: non-streaming upstream
    to guarantee thought_signature capture, then generate Responses SSE events."""
    provider = getattr(info, "provider", "") if info is not None else ""
    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=chat_req, headers=headers,
                provider=provider, request=request,
            )
        except httpx.ConnectError:
            return _error_openai(502, "api_error", "Cannot connect to Google API")
        except Exception as e:
            return _error_openai(502, "api_error", f"Google error: {e}")

    if resp.status_code != 200:
        return upstream_error_openai(resp, resp.text, "Google")

    openai_resp = resp.json()

    # Capture and cache thought_signatures from all tool_calls
    for tc in (openai_resp.get("choices", [{}])[0].get("message", {}).get("tool_calls") or []):
        ec = tc.get("extra_content")
        if ec:
            tc_id = tc.get("id", "")
            store_from_extra_content(tc_id, ec)
            ts = (ec.get("google") or {}).get("thought_signature")
            if ts:
                log.info("signature_cache: captured thought_signature from non-streaming response for %s", tc_id)

    # Convert to Responses format
    result = chat_to_responses(openai_resp, model)

    return StreamingResponse(
        responses_result_events(result),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ── OpenAI-compatible endpoint ──────────────────────────────────────────────


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI-compatible passthrough — forward to resolved provider with auth."""
    auth_error = _require_model_request_auth(request, "/v1/chat/completions")
    if auth_error is not None:
        return auth_error
    try:
        body = await _read_json_body_bounded(request)
    except _RequestBodyTooLarge:
        return JSONResponse(
            status_code=413,
            content={"error": {"message": "Request body exceeds the byte limit", "type": "invalid_request_error"}},
        )
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
        )

    videos = _chat_videos(body)
    profile_error = _prepare_profile_execution(
        request,
        "/v1/chat/completions",
        body,
        protocol="openai_chat",
        has_image=bool(videos) or _payload_has_image(body) or _payload_has_unsupported_image_file(body),
    )
    if profile_error is not None:
        return profile_error
    tier_error = _take_reasoning_tier(request, body, _error_openai)
    if tier_error is not None:
        return tier_error
    requested = body.get("model")
    model = _redirect_retired_model(request, body, plan=True)
    resolved = getattr(request.state, "base_route", None)
    pinned = _video_pin(body) is not None or bool(videos)
    fallback_body = copy.deepcopy({**body, "model": requested}) if resolved and not pinned else None
    response = await _serve_chat_completions(request, body, model)
    if fallback_body is not None:
        retry_model = _retry_after_base_route_exhausted(request, fallback_body, resolved, response, plan=True)
        if retry_model is not None:
            return await _serve_chat_completions(request, fallback_body, retry_model)
    return response


def _plan_usage_limited(response) -> bool:
    headers = getattr(response, "headers", None)
    return headers is not None and headers.get(_ERROR_CODE_HEADER) == _CHATGPT_LIMIT_CODE


def _base_route_exhausted_provider(request: Request, response) -> str | None:
    """Which provider hit a quota/credit limit on a base-model route, if any."""
    if _plan_usage_limited(response):
        return chatgpt_auth.PROVIDER
    if not isinstance(response, JSONResponse):
        return None
    served_provider = (getattr(request.state, "ledger_ctx", None) or {}).get("provider")
    if served_provider == "google":
        body_text = response.body.decode(errors="replace") if isinstance(response.body, (bytes, bytearray)) else ""
        if providers.is_google_credits_exhausted(response.status_code, body_text):
            return "google"
    return None


def _retry_after_base_route_exhausted(
    request: Request, fallback_body: dict, resolved: tuple[str, str], response, *, plan: bool,
) -> str | None:
    """When a base-model route hits a quota/credit limit, note backoff and resolve the next provider."""
    exhausted = _base_route_exhausted_provider(request, response)
    if exhausted is None:
        return None
    if exhausted == chatgpt_auth.PROVIDER:
        chatgpt_auth.note_usage_limit()
    else:
        providers.note_provider_credits_exhausted(exhausted)
    request.state.base_route = None
    request.state.pool_ctx = None
    retry_model = _redirect_retired_model(request, fallback_body, plan=plan)
    if retry_model == resolved[1] or _resolve_for(request, retry_model) is None:
        return None
    log.info("%s quota/credits exhausted: %s served by %s instead", exhausted, resolved[0], retry_model)
    return retry_model


_COST_LIMIT_CODE = "cost_limit_exceeded"


def _cost_limit_error(info, request: Request, error_fn) -> JSONResponse | None:
    """Refuse a request if any matching cost-limit policy (provider, account, source, or global) is exceeded."""
    cfg = providers._load_config()
    blocking = cost_limits.evaluate_for_execution(
        info.provider, cfg, caller=_caller_scope(request),
    )
    if blocking is None:
        return None
    alerts.emit_cost_limit_alert(blocking, cfg, config_path=providers.CONFIG_PATH)
    resp = error_fn(429, "rate_limit_error", blocking.error_message())
    resp.headers[_ERROR_CODE_HEADER] = _COST_LIMIT_CODE
    retry_after = blocking.retry_after_seconds()
    if retry_after is not None:
        resp.headers["Retry-After"] = str(retry_after)
    return resp


async def _serve_chat_completions(request: Request, body: dict, model: str):
    """Serve a Chat Completions request for its resolved route ``model``."""
    inbound_source = getattr(request.state, "federation_source", None)
    if inbound_source:
        model_error = _validate_inbound_peer_model(request, "/v1/chat/completions", model)
        if model_error is not None:
            return model_error
    info = _resolve_for(request, model)
    videos = _chat_videos(body)
    pinned = _video_pin(body) is not None or bool(videos)
    if not info and pinned:
        return _error_openai(404, "invalid_request_error", "No verified video route is available.")
    if not inbound_source and not info:
        forwarded = await _forward_imported_if_known(request, "/v1/chat/completions", body)
        if forwarded is not None:
            return forwarded
        installing = await _install_on_demand(request, "/v1/chat/completions", model)
        if installing is not None:
            return installing
    if not info:
        return JSONResponse(
            status_code=404,
            content={"error": {"message": _model_error_message(model), "type": "invalid_request_error"}},
        )
    if (non_chat := _non_chat_model_message(model, info)) is not None:
        return _error_openai(400, "invalid_request_error", non_chat)
    if getattr(info, "api_style", "") == "open_responses":
        # Responses-only model: its upstream (workspace Open Responses endpoint)
        # rejects function tools on chat/completions, so the gateway serves it
        # exclusively through the native Responses passthrough.
        return JSONResponse(
            status_code=400,
            content={"error": {"message": _responses_only_error_message(model, "/v1/responses"), "type": "invalid_request_error"}},
        )
    thinking_error = _thinking_validation_response(request, body, info, _error_openai)
    if thinking_error is not None:
        return thinking_error

    is_stream = body.get("stream", False)
    _set_ledger_ctx(request, model, info, is_stream=is_stream)
    cost_error = _cost_limit_error(info, request, _error_openai)
    if cost_error is not None:
        return cost_error
    if pinned:
        error = _prepare_video(request, body, info, "video_url" if videos else "frames")
        if error is not None:
            return error
    _, image_error = _prepare_images(body, model, info, "/v1/chat/completions", _error_openai)
    if image_error:
        return image_error

    # Swap model to the provider's model ID
    body["model"] = info.provider_model_id

    _inject_openai_system_instruction(body, info.system_instruction)

    if info.protocol == "anthropic":
        return await _handle_chat_anthropic(body, info, model, request, is_stream)
    # OpenAI's Chat Completions takes at most 128 tools and refuses tools with reasoning on its
    # newest models (gpt-6.1-sol, checked 2026-11-14); its Responses API takes both.
    if info.provider == chatgpt_auth.PROVIDER or (info.provider == "openai" and body.get("tools")):
        return await _handle_chat_responses(body, info, model, request, is_stream)

    thinking_enabled = _apply_gateway_reasoning(body, info, target_api="chat", request=request)
    quirk_error = _apply_openai_request_quirks(body, info)
    if quirk_error:
        return _error_openai(400, "invalid_request_error", quirk_error)
    _drop_openai_reasoning_sampling(body, info, body.get("reasoning_effort"))
    _strip_fireworks_unsupported_message_fields(body, info)
    _drop_unused_prompt_cache_key(body, info)
    _compress_fireworks_inline_images(body, info)
    if _is_openrouter_gemini(info):
        _enable_openrouter_gemini_prompt_cache(body)

    # Attach API key to request.state so _forward_headers can use it
    request.state.api_key = info.api_key
    fwd = _forward_headers(request, protocol=info.protocol, provider=info.provider)

    _remap_max_tokens_for_provider(body, info.provider)
    endpoint = _upstream_endpoint(info, "/chat/completions")

    log.info("OpenAI %s -> %s (stream=%s, thinking=%s)", model, info.provider, is_stream, thinking_enabled)

    capture = _needs_gemini_thought_signatures(info)
    if is_stream:
        _maybe_stream_options(body, info)
        return await _passthrough_stream(endpoint, body, fwd, provider=info.provider, request=request,
                                         capture_thought_signatures=capture)
    return await _passthrough_sync(endpoint, body, fwd, provider=info.provider, request=request,
                                   capture_thought_signatures=capture)


def _default_anthropic_max_tokens(anthropic_req: dict, client_body: dict, info) -> None:
    """Anthropic requires max_tokens. Without a client cap, use the model's own limit
    rather than a translator default (8192/16384), which cuts off long tool calls:
    thinking counts toward the cap."""
    client_cap = any(client_body.get(key) for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"))
    if not client_cap and getattr(info, "max_output_tokens", 0):
        anthropic_req["max_tokens"] = int(info.max_output_tokens)


def _is_anthropic_user_turn(message: dict) -> bool:
    """A user message the client wrote, not one that only carries tool results back."""
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if isinstance(content, list):
        return any(isinstance(block, dict) and block.get("type") != "tool_result" for block in content)
    return bool(content)


def _mark_last_anthropic_block(message: dict, marker: dict) -> bool:
    content = message.get("content")
    if isinstance(content, str):
        if content:
            message["content"] = [{"type": "text", "text": content, "cache_control": dict(marker)}]
        return bool(content)
    # Thinking blocks and empty text can't carry a marker.
    for block in reversed(content if isinstance(content, list) else []):
        if not isinstance(block, dict) or block.get("type") in {"thinking", "redacted_thinking"}:
            continue
        if block.get("type") == "text" and not block.get("text"):
            continue
        block["cache_control"] = dict(marker)
        return True
    return False


def _mark_anthropic_prompt_cache(req: dict, retention: object) -> None:
    """Place Anthropic cache breakpoints for an OpenAI chat client, which has no way to.

    Automatic caching (the top-level marker) writes only at the last block, so whatever changes
    in the newest user message (the time, retrieved context, an inlined attachment) would cost a
    rewrite of the whole prompt every turn. Explicit breakpoints at the end of the tools, the
    system prompt and the previous turn give each stretch that stays the same its own entry; with
    the automatic one that is the API's limit of four. The translator drops client markers, so
    none are doubled. OpenAI's longest retention ("24h") asks for Anthropic's longest TTL, 1h, for
    those three; the automatic entry ends in the newest message, which only the same turn's next
    step reuses, so it keeps the cheaper 5-minute TTL (a longer TTL may come before a shorter one).
    """
    marker = {"type": "ephemeral", "ttl": "1h"} if retention == "24h" else {"type": "ephemeral"}
    tools = req.get("tools")
    if tools:
        tools[-1]["cache_control"] = dict(marker)
    system = req.get("system")
    if isinstance(system, str) and system:
        req["system"] = [{"type": "text", "text": system, "cache_control": dict(marker)}]
    messages = req.get("messages") or []
    latest_turn = next((i for i in range(len(messages) - 1, -1, -1) if _is_anthropic_user_turn(messages[i])), 0)
    # The nearest earlier message that can carry the marker (an empty reply can't).
    for index in range(latest_turn - 1, -1, -1):
        if _mark_last_anthropic_block(messages[index], marker):
            break
    req["cache_control"] = {"type": "ephemeral"}


# A plan usage limit stops the request; it is never retried on another route (src/chatgpt_auth.py).
# The code is also a header, so a client can tell it from a rate limit without reading the body.
_CHATGPT_LIMIT_CODE = "subscription_sharing_usage_limit_exceeded"
_CHATGPT_UNAVAILABLE_CODE = "subscription_sharing_usage_unavailable"
_ERROR_CODE_HEADER = "X-Model-Gateway-Error-Code"


def _chatgpt_error_response(status: int, error: dict) -> JSONResponse:
    code = str(error.get("code") or "")
    headers = {_ERROR_CODE_HEADER: code} if code.startswith("subscription_sharing_") else None
    return JSONResponse(status_code=status, content={"error": error}, headers=headers)


# Chat Completions fields the API-key Responses route carries over; the plan takes none of them.
_RESPONSES_API_FIELDS = ("temperature", "top_p", "prompt_cache_retention", "service_tier", "safety_identifier", "user")


async def _handle_responses_plan(body: dict, info, model: str, request: Request, is_stream: bool):
    """Serve a Responses client on the owner's ChatGPT plan: the same API under its preview
    rules (src/chatgpt_responses.py), with the plan's tool namespace removed from the output."""
    if not info.api_key:
        return _error_openai(
            401,
            "authentication_error",
            "The ChatGPT plan is signed out: run `model-gateway chatgpt login` "
            "(or Myai → Settings → Models → Sign in with ChatGPT)",
        )
    _apply_gateway_reasoning(body, info, target_api="responses", request=request)
    try:
        upstream = chatgpt_responses.responses_to_plan_request(body, info.provider_model_id)
    except chatgpt_responses.TranslationError as exc:
        return _error_openai(400, "invalid_request_error", str(exc))
    request.state.api_key = info.api_key
    headers = _forward_headers(request, provider=info.provider)
    endpoint = _upstream_endpoint(info, "/responses")
    log.info("Responses %s -> ChatGPT plan (stream=%s)", model, is_stream)
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=upstream, headers=headers, provider=info.provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error_openai(502, "api_error", "Cannot connect to the ChatGPT plan")
    except Exception as exc:  # noqa: BLE001
        await client.aclose()
        return _error_openai(502, "api_error", f"The ChatGPT plan error: {type(exc).__name__}")
    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        refused = upstream_error_openai(resp, err_body.decode(errors="replace"), "ChatGPT")
        try:
            error = json.loads(refused.body)["error"]
        except (ValueError, KeyError, TypeError):
            return refused
        return _chatgpt_error_response(refused.status_code, error)
    if not is_stream:
        try:
            result, error = await chatgpt_responses.plan_sse_to_response(resp.aiter_bytes())
        except httpx.HTTPError as exc:
            result, error = None, {"type": "api_error", "message": f"Provider stream failed: {type(exc).__name__}"}
        finally:
            await resp.aclose()
            await client.aclose()
        if error is not None:
            status = {_CHATGPT_LIMIT_CODE: 429, _CHATGPT_UNAVAILABLE_CODE: 503}.get(error.get("code"), 502)
            return _chatgpt_error_response(status, error)
        return JSONResponse(content=result)

    async def stream_generator():
        try:
            async for chunk in chatgpt_responses.plan_sse_to_responses(resp.aiter_bytes()):
                yield chunk
        except httpx.HTTPError as exc:
            log.warning("ChatGPT plan Responses stream failed for %s: %s", model, exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(stream_generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})


async def _handle_chat_responses(body: dict, info, model: str, request: Request, is_stream: bool):
    """Serve Chat Completions clients through the Responses API (src/chatgpt_responses.py): the
    owner's ChatGPT plan, and tool-using requests to OpenAI models on an API key."""
    plan = info.provider == chatgpt_auth.PROVIDER
    label = "the ChatGPT plan" if plan else "OpenAI"
    if not info.api_key:
        if plan:
            return _error_openai(
                401,
                "authentication_error",
                "The ChatGPT plan is signed out: run `model-gateway chatgpt login` "
                "(or Myai → Settings → Models → Sign in with ChatGPT)",
            )
        return _error_openai(
            401,
            "authentication_error",
            "No API key is set for OpenAI: run `model-gateway admin` → Connections → openai",
        )
    thinking_enabled = _apply_gateway_reasoning(body, info, target_api="responses", request=request)
    try:
        upstream = chatgpt_responses.chat_to_responses_request(body, info.provider_model_id, body.get("reasoning"))
    except chatgpt_responses.TranslationError as exc:
        return _error_openai(400, "invalid_request_error", str(exc))
    if not plan:
        upstream.update({key: body[key] for key in _RESPONSES_API_FIELDS if body.get(key) is not None})
        _drop_openai_reasoning_sampling(upstream, info, _responses_effort(upstream))
        cap = body.get("max_completion_tokens") or body.get("max_tokens")
        if isinstance(cap, int) and cap > 0:
            upstream["max_output_tokens"] = cap
    request.state.api_key = info.api_key
    headers = _forward_headers(request, provider=info.provider)
    endpoint = _upstream_endpoint(info, "/responses")
    log.info("OpenAI chat %s -> %s Responses (stream=%s, thinking=%s)", model, info.provider, is_stream, thinking_enabled)
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=upstream, headers=headers, provider=info.provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error_openai(502, "api_error", f"Cannot connect to {label}")
    except Exception as exc:  # noqa: BLE001
        await client.aclose()
        return _error_openai(502, "api_error", f"{label[0].upper()}{label[1:]} error: {type(exc).__name__}")
    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        refused = upstream_error_openai(resp, err_body.decode(errors="replace"), "ChatGPT" if plan else "OpenAI")
        try:
            error = json.loads(refused.body)["error"]
        except (ValueError, KeyError, TypeError):
            return refused
        return _chatgpt_error_response(refused.status_code, error)

    if not is_stream:
        try:
            result, error = await chatgpt_responses.responses_sse_to_chat_completion(resp.aiter_bytes(), model)
        except httpx.HTTPError as exc:
            result, error = None, {"type": "api_error", "message": f"Provider stream failed: {type(exc).__name__}"}
        finally:
            await resp.aclose()
            await client.aclose()
        if error is not None:
            status = {_CHATGPT_LIMIT_CODE: 429, _CHATGPT_UNAVAILABLE_CODE: 503}.get(error.get("code"), 502)
            return _chatgpt_error_response(status, error)
        return JSONResponse(content=result)

    async def stream_generator():
        try:
            async for event in chatgpt_responses.responses_sse_to_chat(resp.aiter_bytes(), model):
                yield event
        except httpx.TimeoutException as exc:
            log.warning("ChatGPT plan stream timed out for %s: %s", model, exc)
            yield _stream_error_event("Provider stream timed out before completing")
        except httpx.HTTPError as exc:
            log.warning("ChatGPT plan stream failed for %s: %s", model, exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_chat_anthropic(body: dict, info, model: str, request: Request, is_stream: bool):
    """Serve OpenAI Chat Completions clients against native Anthropic models."""
    anthropic_req = openai_chat_to_anthropic(body)
    anthropic_req["model"] = info.provider_model_id
    _default_anthropic_max_tokens(anthropic_req, body, info)
    _inject_anthropic_system_instruction(anthropic_req, info.system_instruction)
    thinking_enabled = _apply_gateway_reasoning(anthropic_req, info, target_api="messages", request=request)
    _normalize_anthropic_adaptive_thinking(anthropic_req, info)
    # Only Anthropic's own API: other hosts of the Messages protocol may not accept the markers.
    if info.provider == "anthropic":
        _mark_anthropic_prompt_cache(anthropic_req, body.get("prompt_cache_retention"))
    request.state.api_key = info.api_key
    headers = _forward_headers(request, protocol="anthropic", provider=info.provider)
    endpoint = _upstream_endpoint(info, "/messages")
    log.info("OpenAI chat %s -> %s native Anthropic (stream=%s, thinking=%s)", model, info.provider, is_stream, thinking_enabled)
    if is_stream:
        anthropic_req["stream"] = True
        return await _chat_anthropic_stream(endpoint, anthropic_req, model, headers, provider=info.provider, request=request)
    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=anthropic_req, headers=headers,
                provider=info.provider, request=request,
            )
        except httpx.ConnectError:
            return JSONResponse(status_code=502, content={"error": {"message": "Cannot connect to Anthropic API", "type": "api_error"}})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=502, content={"error": {"message": f"Anthropic error: {exc}", "type": "api_error"}})
    if resp.status_code >= 400:
        return upstream_error_openai(resp, resp.text, "Anthropic")
    try:
        content = resp.json()
    except ValueError:
        return JSONResponse(status_code=502, content={"error": {"message": f"Anthropic returned invalid JSON: {resp.text[:500]}", "type": "api_error"}})
    return JSONResponse(content=anthropic_to_openai_chat(content, model))


async def _chat_anthropic_stream(endpoint: str, body: dict, model: str, headers: dict, provider: str = "", request: Request | None = None):
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=body, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return JSONResponse(status_code=502, content={"error": {"message": "Cannot connect to Anthropic API", "type": "api_error"}})
    except Exception as exc:  # noqa: BLE001
        await client.aclose()
        return JSONResponse(status_code=502, content={"error": {"message": f"Anthropic error: {exc}", "type": "api_error"}})

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error_openai(resp, err_body.decode(errors="replace"), "Anthropic")

    async def stream_generator():
        try:
            async for event in _anthropic_sse_to_openai_chat(resp.aiter_bytes(), model):
                yield event
        except httpx.TimeoutException as exc:
            log.warning("Anthropic-to-OpenAI chat stream timed out for %s: %s", model, exc)
            yield _stream_error_event("Provider stream timed out before completing")
        except httpx.HTTPError as exc:
            log.warning("Anthropic-to-OpenAI chat stream failed for %s: %s", model, exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _anthropic_sse_to_openai_chat(byte_iter, model: str):
    chat_id = "chatcmpl_" + secrets.token_hex(12)
    created = int(time.time())
    tool_block_indices: dict[int, int] = {}
    usage: dict = {}
    usage_complete = False

    def chunk(delta: dict, finish_reason=None, include_usage: bool = False) -> bytes:
        payload = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if include_usage and usage_complete:
            converted = convert_anthropic_usage_to_openai_chat(usage)
            if converted is not None:
                payload["usage"] = converted
        return f"data: {json.dumps(payload)}\n\n".encode()

    yield chunk({"role": "assistant"})
    buffer = ""
    stop_reason = "stop"
    async for raw in byte_iter:
        buffer += raw.decode("utf-8", errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].lstrip()
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            event_type = data.get("type")
            if event_type == "error":
                raw_error = data.get("error")
                error = raw_error if isinstance(raw_error, dict) else {
                    "type": "api_error",
                    "message": data.get("message") or str(raw_error or "Anthropic stream error"),
                }
                yield f"data: {json.dumps({'error': error})}\n\n".encode()
                return
            if event_type == "message_start":
                initial_usage = (data.get("message") or {}).get("usage")
                if usage_was_reported(initial_usage):
                    usage.update(initial_usage)
            elif event_type == "content_block_start":
                idx = data.get("index", 0)
                block = data.get("content_block") or {}
                if block.get("type") == "tool_use":
                    tool_index = len(tool_block_indices)
                    tool_block_indices[idx] = tool_index
                    yield chunk({"tool_calls": [{
                        "index": tool_index,
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {"name": block.get("name", ""), "arguments": ""},
                    }]})
            elif event_type == "content_block_delta":
                idx = data.get("index", 0)
                delta = data.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta" and delta.get("text"):
                    yield chunk({"content": delta["text"]})
                elif dtype == "thinking_delta" and delta.get("thinking"):
                    yield chunk({"reasoning_content": delta["thinking"]})
                elif dtype == "input_json_delta" and delta.get("partial_json"):
                    tool_index = tool_block_indices.get(idx, idx)
                    yield chunk({"tool_calls": [{"index": tool_index, "function": {"arguments": delta["partial_json"]}}]})
            elif event_type == "message_delta":
                stop_reason = (data.get("delta") or {}).get("stop_reason") or stop_reason
                final_usage = data.get("usage")
                if usage_was_reported(final_usage):
                    usage.update(final_usage)
                    usage_complete = True
            elif event_type == "message_stop":
                finish = "tool_calls" if stop_reason == "tool_use" else "length" if stop_reason == "max_tokens" else "stop"
                yield chunk({}, finish_reason=finish, include_usage=usage_complete)
                yield b"data: [DONE]\n\n"
                return
    yield _stream_error_event("Anthropic stream ended before message_stop").encode()


async def _passthrough_sync(endpoint: str, body: dict, headers: dict, provider: str = "", request: Request | None = None,
                            capture_thought_signatures: bool = False) -> JSONResponse:
    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=body, headers=headers,
                provider=provider, request=request,
            )
        except httpx.ConnectError:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": "Cannot connect to cloud provider", "type": "api_error"}},
            )
        except Exception as e:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": str(e), "type": "api_error"}},
            )

    if resp.status_code != 200:
        return upstream_error_openai(resp, resp.text, "Provider")
    content = resp.json()
    if capture_thought_signatures and isinstance(content, dict):
        for choice in content.get("choices") or ():
            if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                _capture_gemini_thought_signatures(choice["message"])
    return JSONResponse(status_code=resp.status_code, content=content)


async def _passthrough_stream(endpoint: str, body: dict, headers: dict, provider: str = "", request: Request | None = None,
                              capture_thought_signatures: bool = False):
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=body, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return JSONResponse(
            status_code=502,
            content={"error": {"message": "Cannot connect to cloud provider", "type": "api_error"}},
        )
    except Exception as e:
        await client.aclose()
        return JSONResponse(
            status_code=502,
            content={"error": {"message": str(e), "type": "api_error"}},
        )

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error_openai(resp, err_body.decode(errors="replace"), "Provider")

    async def stream_generator():
        nonlocal resp
        try:
            calls: dict[tuple[int, int], dict] = {}  # (choice, tool index) -> merged call
            attempt = 0
            failed_providers: set[str] = set()
            while True:
                # Hold lines back until the model emits real output, so an
                # upstream finish_reason="error" before any output can be retried.
                pending: list[str] = []
                committed = False
                errored = False
                served_provider = (
                    getattr(getattr(request, "state", None), "served_provider", None)
                    or provider
                )
                async for line in resp.aiter_lines():
                    if capture_thought_signatures and line.startswith("data:"):
                        _merge_stream_tool_calls(line, calls)
                    has_output, error_chunk = _inspect_stream_line(line)
                    if error_chunk is not None:
                        log.warning(
                            "Provider stream finish_reason=error for %s on %s (attempt %d, output_sent=%s): %s",
                            body.get("model"), served_provider or "?", attempt + 1, committed or has_output, safe_media_error(error_chunk[:2000]),
                        )
                        if not (committed or has_output) and attempt < STREAM_FINISH_ERROR_RETRIES:
                            errored = True
                            break
                    if committed:
                        yield (line + "\n").encode()
                        continue
                    pending.append(line)
                    if has_output or error_chunk is not None:
                        committed = True
                        for held in pending:
                            yield (held + "\n").encode()
                        pending.clear()
                if not errored:
                    for held in pending:
                        yield (held + "\n").encode()
                    break
                attempt += 1
                if served_provider:
                    failed_providers.add(served_provider)
                calls.clear()
                await resp.aclose()
                retry_kwargs = {"provider": provider, "request": request}
                if failed_providers:
                    retry_kwargs["exclude_providers"] = frozenset(failed_providers)
                try:
                    resp = await _retry_send_stream_with_model_fallback(
                        client, endpoint, json=body, headers=headers,
                        **retry_kwargs,
                    )
                except TypeError:
                    # Test doubles with the legacy signature do not accept exclude_providers.
                    retry_kwargs.pop("exclude_providers", None)
                    resp = await _retry_send_stream_with_model_fallback(
                        client, endpoint, json=body, headers=headers,
                        **retry_kwargs,
                    )
                if resp.status_code != 200:
                    err_body = (await resp.aread()).decode(errors="replace")
                    log.warning("Provider stream retry failed with HTTP %s: %s", resp.status_code, safe_media_error(err_body[:500]))
                    yield _stream_error_event(f"Provider stream retry failed with HTTP {resp.status_code}")
                    return
            for call in calls.values():
                _capture_gemini_thought_signatures({"tool_calls": [call]})
        except httpx.TimeoutException as exc:
            log.warning("OpenAI passthrough stream timed out: %s", exc)
            yield _stream_error_event("Provider stream timed out before completing")
        except httpx.HTTPError as exc:
            log.warning("OpenAI passthrough stream failed: %s", exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


def _inspect_stream_line(line: str) -> tuple[bool, str | None]:
    """Return (carries model output, raw chunk if finish_reason is "error")."""
    if not line.startswith("data:"):
        return False, None
    raw = line[5:].strip()
    try:
        data = json.loads(raw)
    except ValueError:
        return False, None
    has_output = False
    error_chunk = None
    for choice in data.get("choices") or () if isinstance(data, dict) else ():
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "reasoning_text", "reasoning_details", "tool_calls")):
            has_output = True
        if choice.get("finish_reason") == "error":
            error_chunk = raw
    return has_output, error_chunk


def _merge_stream_tool_calls(line: str, calls: dict) -> None:
    """Accumulate streamed tool-call deltas (id, name, arguments, signature)."""
    try:
        data = json.loads(line[5:].strip())
    except ValueError:
        return
    for choice in data.get("choices") or () if isinstance(data, dict) else ():
        if not isinstance(choice, dict):
            continue
        choice_idx = choice.get("index", 0)
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        for item in delta.get("reasoning_details") or ():
            if (
                isinstance(item, dict)
                and item.get("type") == "reasoning.encrypted"
                and isinstance(item.get("data"), str)
                and item["data"]
                and item.get("format") in (None, "google-gemini-v1")
                and isinstance(item.get("id"), str)
                and item["id"]
            ):
                signature_cache.store(item["id"], item["data"])
        for tc in delta.get("tool_calls") or ():
            if not isinstance(tc, dict):
                continue
            tc_idx = tc.get("index")
            if isinstance(tc_idx, int) and not isinstance(tc_idx, bool):
                key = (choice_idx, tc_idx)
            elif isinstance(tc.get("id"), str) and tc["id"]:
                key = (choice_idx, f"id:{tc['id']}")
            else:
                key = next((k for k in reversed(calls) if k[0] == choice_idx), (choice_idx, 0))
            call = calls.setdefault(key, {"function": {"name": "", "arguments": ""}})
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            if tc.get("id"):
                call["id"] = tc["id"]
            if tc.get("thoughtSignature"):
                call["thoughtSignature"] = tc["thoughtSignature"]
            if _google_thought_signature(tc):
                call["extra_content"] = tc["extra_content"]
            call["function"]["name"] += fn.get("name") or ""
            call["function"]["arguments"] += fn.get("arguments") or ""


# ── Helpers ─────────────────────────────────────────────────────────────────


async def _collect_stream(resp: httpx.Response) -> dict:
    """Consume an OpenAI SSE stream and reassemble a complete chat completion.

    Returns a dict shaped like a non-streaming OpenAI response so existing
    translation logic works unchanged.
    """
    content = ""
    reasoning_content = ""
    tool_calls: dict[int, dict] = {}  # index -> {id, function: {name, arguments}}
    finish_reason = None
    saw_finish = False
    usage = {}

    buffer = ""
    async for chunk in resp.aiter_bytes():
        buffer += chunk.decode("utf-8", errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].lstrip()
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue

            if isinstance(data, dict) and (data.get("error") is not None or data.get("type") == "error"):
                raw_error = data.get("error")
                if isinstance(raw_error, dict):
                    message = raw_error.get("message") or raw_error.get("type")
                else:
                    message = data.get("message") or raw_error
                raise ValueError(str(message or "upstream stream error"))

            if usage_has_ledger_data(data.get("usage")):
                usage = {
                    **usage,
                    **data["usage"],
                }

            choice = (data.get("choices") or [{}])[0]
            delta = choice.get("delta", {})
            fr = choice.get("finish_reason")
            if fr:
                finish_reason = fr
                saw_finish = True

            delta_content = delta.get("content")
            if isinstance(delta_content, list):
                # Some upstreams emit content as a list of OpenAI content-part
                # blocks instead of a string. Flatten text + reasoning.
                flat_text, flat_reasoning = _flatten_list_content(delta_content)
                content += flat_text
                reasoning_content += flat_reasoning
            elif delta_content:
                content += delta_content
            reasoning_delta = reasoning_alias_text(delta)
            if reasoning_delta:
                reasoning_content += reasoning_delta

            for tc in delta.get("tool_calls") or []:
                raw_idx = tc.get("index")
                tc_id = tc.get("id", "")
                if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                    idx = raw_idx
                elif tc_id:
                    idx = next((k for k, v in tool_calls.items() if v.get("id") == tc_id), len(tool_calls))
                else:
                    idx = max(tool_calls, default=0)
                fn = tc.get("function", {})
                if idx not in tool_calls:
                    tool_calls[idx] = {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": ""},
                    }
                # Capture Google thought_signature from any tool_call delta
                # (may arrive on first or subsequent deltas)
                if tc.get("extra_content"):
                    tool_calls[idx]["extra_content"] = tc["extra_content"]
                    store_from_extra_content(tc.get("id") or tool_calls[idx].get("id", ""), tc["extra_content"])
                tool_calls[idx]["function"]["arguments"] += fn.get("arguments", "")

    if not saw_finish:
        raise ValueError("upstream stream ended before a finish marker")

    # Assemble response in OpenAI non-streaming shape
    message: dict = {"role": "assistant"}
    if content:
        message["content"] = content
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]

    return {
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or "stop"}],
        "usage": usage,
    }


# ── Anthropic Messages endpoint ─────────────────────────────────────────────


@app.post("/v1/messages")
async def messages(request: Request):
    """Anthropic Messages API — route based on provider protocol.

    Anthropic models: passthrough directly to Anthropic's native Messages API.
    Other providers: translate to OpenAI, forward, translate back.
    """
    auth_error = _require_model_request_auth(request, "/v1/messages")
    if auth_error is not None:
        return auth_error
    try:
        body = await _read_json_body_bounded(request)
    except _RequestBodyTooLarge:
        return _error(413, "invalid_request_error", "Request body exceeds the byte limit")
    except ValueError:
        return _error(400, "invalid_request_error", "Invalid JSON body")

    profile_vision_body = anthropic_to_openai(body, warn_missing_signatures=False)
    profile_error = _prepare_profile_execution(
        request,
        "/v1/messages",
        body,
        protocol="anthropic_messages",
        has_image=_payload_has_image(profile_vision_body) or _payload_has_unsupported_image_file(profile_vision_body),
    )
    if profile_error is not None:
        return profile_error
    tier_error = _take_reasoning_tier(request, body, _error)
    if tier_error is not None:
        return tier_error
    requested = body.get("model")
    model = _redirect_retired_model(request, body)
    resolved = getattr(request.state, "base_route", None)
    fallback_body = copy.deepcopy({**body, "model": requested}) if resolved else None
    response = await _serve_messages(request, body, model)
    if fallback_body is not None:
        retry_model = _retry_after_base_route_exhausted(request, fallback_body, resolved, response, plan=False)
        if retry_model is not None:
            return await _serve_messages(request, fallback_body, retry_model)
    return response


async def _serve_messages(request: Request, body: dict, model: str):
    """Serve an Anthropic Messages request for its resolved route ``model``."""
    is_stream = body.get("stream", False)
    has_tools = bool(body.get("tools"))

    inbound_source = getattr(request.state, "federation_source", None)
    if inbound_source:
        model_error = _validate_inbound_peer_model(request, "/v1/messages", model)
        if model_error is not None:
            return model_error
    info = _resolve_for(request, model)
    if not inbound_source and not info:
        forwarded = await _forward_imported_if_known(request, "/v1/messages", body)
        if forwarded is not None:
            return forwarded
        installing = await _install_on_demand(request, "/v1/messages", model)
        if installing is not None:
            return installing
    if not info:
        return _error(404, "invalid_request_error", _model_error_message(model))
    if (non_chat := _non_chat_model_message(model, info)) is not None:
        return _error(400, "invalid_request_error", non_chat)
    if getattr(info, "api_style", "") == "open_responses":
        return _error(400, "invalid_request_error", _responses_only_error_message(model, "/v1/responses"))
    if info.provider == chatgpt_auth.PROVIDER:
        return _error(400, "invalid_request_error", _chat_only_message(model, "/v1/messages"))
    thinking_error = _thinking_validation_response(request, body, info, _error)
    if thinking_error is not None:
        return thinking_error

    _set_ledger_ctx(request, model, info, is_stream=is_stream)
    cost_error = _cost_limit_error(info, request, _error)
    if cost_error is not None:
        return cost_error
    _strip_gateway_controls(body)
    _inject_anthropic_system_instruction(body, info.system_instruction)
    # Images are inspected on the lossless Anthropic→Chat translation. A vision
    # model keeps the Messages body unchanged. For a text-only one each image
    # becomes a note, in the native body too, so Anthropic routes keep their
    # request semantics (cache controls, tool-choice extensions, metadata).
    vision_chat = anthropic_to_openai(body, warn_missing_signatures=_needs_gemini_thought_signatures(info))
    _, image_error = _prepare_images(vision_chat, model, info, "/v1/messages", _error)
    if image_error:
        return image_error
    if not info.vision and info.protocol == "anthropic":
        _omit_anthropic_images(body)

    # Check/normalize thinking — from request or model config. Native Anthropic
    # requests are normalized here; non-Anthropic requests are normalized after
    # translation to the upstream OpenAI-compatible shape.
    if info.protocol == "anthropic":
        thinking_enabled = _apply_gateway_reasoning(body, info, target_api="messages", request=request)
    else:
        control = _extract_reasoning_control(body, info)
        thinking_enabled = bool(control["enabled"])
    thinking_param = body.get("thinking")

    # Rewrite thinking param for models that require adaptive thinking.
    # Claude Opus 4.6 and earlier:       thinking.type = "enabled" + budget_tokens
    # Opus 4.7+ and Fable 5:             thinking.type = "adaptive" + output_config.effort
    _uses_adaptive_thinking = _uses_adaptive_anthropic_thinking(info.provider_model_id)
    _normalize_anthropic_adaptive_thinking(body, info)

    if not _uses_adaptive_thinking and isinstance(thinking_param, dict) and thinking_param.get("type") == "adaptive":
        # Convert new-style "adaptive" back to "enabled" for older models
        effort = (body.get("output_config") or {}).get("effort", "high")
        budget_map = {"high": 10000, "medium": 5000, "low": 2000}
        body["thinking"] = {"type": "enabled", "budget_tokens": budget_map.get(effort, 10000)}
        body.pop("output_config", None)

    # Attach API key to request.state so _forward_headers can use it
    request.state.api_key = info.api_key

    # Anthropic native passthrough — no translation needed
    if info.protocol == "anthropic":
        body["model"] = info.provider_model_id
        fwd = _forward_headers(request, protocol="anthropic", provider=info.provider)
        endpoint = _upstream_endpoint(info, "/messages")

        log.info("Messages %s -> %s native (stream=%s, tools=%s, thinking=%s)", model, info.provider, is_stream, has_tools, thinking_enabled)
        if has_tools:
            tool_names = [t.get("name", "?") for t in body.get("tools", [])]
            log.info("  Tools: %s", tool_names)

        if is_stream:
            return await _passthrough_anthropic_stream(endpoint, body, fwd, provider=info.provider, request=request)
        return await _passthrough_anthropic_sync(endpoint, body, fwd, provider=info.provider, request=request)

    # Non-Anthropic providers: translate Anthropic → OpenAI → forward → translate back
    openai_req = vision_chat
    openai_req["model"] = info.provider_model_id
    _remap_max_tokens_for_provider(openai_req, info.provider)

    # Preserve common reasoning controls that Anthropic→OpenAI translation may
    # not understand yet, then normalize them for the selected upstream.
    for key in ("reasoning", "reasoning_effort", "thinking", "output_config", "chat_template_kwargs"):
        if key in body and key not in openai_req:
            openai_req[key] = body[key]
    thinking_enabled = _apply_gateway_reasoning(openai_req, info, target_api="chat", request=request) or thinking_enabled
    quirk_error = _apply_openai_request_quirks(openai_req, info)
    if quirk_error:
        return _error(400, "invalid_request_error", quirk_error)
    _drop_openai_reasoning_sampling(openai_req, info, openai_req.get("reasoning_effort"))
    _strip_fireworks_unsupported_message_fields(openai_req, info)
    _drop_unused_prompt_cache_key(openai_req, info)
    _compress_fireworks_inline_images(openai_req, info)
    if _is_openrouter_gemini(info):
        _enable_openrouter_gemini_prompt_cache(openai_req)

    endpoint = _upstream_endpoint(info, "/chat/completions")
    fwd = _forward_headers(request, protocol=info.protocol, provider=info.provider)

    log.info("Messages %s -> %s (stream=%s, tools=%s, thinking=%s)", model, info.provider, is_stream, has_tools, thinking_enabled)
    if has_tools:
        tool_names = [t.get("name", "?") for t in body.get("tools", [])]
        log.info("  Tools: %s", tool_names)

    # Google's OpenAI-compatible endpoint may not include extra_content.google.thought_signature
    # in streaming deltas. For tool requests, use non-streaming upstream to guarantee we capture
    # thought_signatures (Gemini 3 requires them on functionCall parts).
    google_with_tools = (info.provider == "google" or _is_openrouter_gemini(info)) and has_tools

    if is_stream and not google_with_tools:
        return await _handle_streaming(endpoint, openai_req, model, fwd, has_tools, thinking_enabled, info=info, request=request)
    if is_stream and google_with_tools:
        return await _handle_streaming_google(endpoint, openai_req, model, fwd, has_tools, thinking_enabled, info=info, request=request)
    return await _handle_sync(endpoint, openai_req, model, fwd, has_tools, thinking_enabled, info=info, request=request)


# ── Anthropic native passthrough helpers ─────────────────────────────────────


async def _passthrough_anthropic_sync(endpoint: str, body: dict, headers: dict, provider: str = "", request: Request | None = None) -> JSONResponse:
    """Forward request directly to Anthropic Messages API (non-streaming)."""
    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=body, headers=headers,
                provider=provider, request=request,
            )
        except httpx.ConnectError:
            return _error(502, "api_error", "Cannot connect to Anthropic API")
        except Exception as e:
            return _error(502, "api_error", f"Anthropic error: {e}")

    if resp.status_code != 200:
        return upstream_error(resp, resp.text, "Anthropic")
    return JSONResponse(status_code=resp.status_code, content=resp.json())


async def _passthrough_anthropic_stream(endpoint: str, body: dict, headers: dict, provider: str = "", request: Request | None = None):
    """Forward streaming request directly to Anthropic Messages API."""
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=body, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error(502, "api_error", "Cannot connect to Anthropic API")
    except Exception as e:
        await client.aclose()
        return _error(502, "api_error", f"Anthropic error: {e}")

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error(resp, err_body.decode(errors="replace"), "Anthropic")

    async def stream_generator():
        try:
            async for line in resp.aiter_lines():
                yield (line + "\n").encode()
        except httpx.TimeoutException as exc:
            log.warning("Anthropic passthrough stream timed out: %s", exc)
            yield _stream_error_event("Provider stream timed out before completing")
        except httpx.HTTPError as exc:
            log.warning("Anthropic passthrough stream failed: %s", exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_responses_anthropic(
    body: dict, info, model: str, request: Request, *, chat_body: dict | None = None,
):
    """Translate Responses API request to Anthropic Messages, forward, translate back.

    Used when Codex CLI targets an Anthropic model via the Responses API.
    """
    # Responses → Anthropic Messages translation. With images omitted, the
    # handler supplies the image-free Chat request, so reuse it.
    messages_req = (
        openai_chat_to_anthropic(chat_body)
        if chat_body is not None
        else _responses_to_anthropic_messages(body)
    )
    if chat_body is None:
        _inject_anthropic_system_instruction(messages_req, info.system_instruction)
    messages_req["model"] = info.provider_model_id
    _default_anthropic_max_tokens(messages_req, body, info)

    # Keep the same centralized capability validation/provider translation used
    # by Chat and Messages, including legacy booleans and max-only models.
    for key in ("reasoning", "reasoning_effort", "thinking", "output_config", "chat_template_kwargs"):
        if key in body:
            messages_req[key] = copy.deepcopy(body[key])
    _apply_gateway_reasoning(messages_req, info, target_api="messages", request=request)
    _normalize_anthropic_adaptive_thinking(messages_req, info)

    is_stream = body.get("stream", False)
    request.state.api_key = info.api_key
    fwd = _forward_headers(request, protocol="anthropic", provider=info.provider)
    endpoint = _upstream_endpoint(info, "/messages")

    log.info("Responses %s -> %s anthropic (stream=%s)", model, info.provider, is_stream)

    if is_stream:
        # Stream from Anthropic, collect, translate to Responses stream format
        messages_req["stream"] = True
        return await _handle_responses_anthropic_stream(endpoint, messages_req, model, fwd, provider=info.provider, request=request)

    # Non-streaming: forward to Anthropic, translate response to Responses format
    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=messages_req, headers=fwd,
                provider=info.provider, request=request,
            )
        except httpx.ConnectError:
            return _error_openai(502, "api_error", "Cannot connect to Anthropic API")
        except Exception as e:
            return _error_openai(502, "api_error", f"Anthropic error: {e}")

    if resp.status_code != 200:
        return upstream_error_openai(resp, resp.text, "Anthropic")

    anthropic_resp = resp.json()
    result = _anthropic_messages_to_responses(anthropic_resp, model)
    return JSONResponse(content=result)


def _responses_to_anthropic_messages(body: dict) -> dict:
    """Convert OpenAI Responses API request to Anthropic Messages format."""
    system_text = ""
    instructions = body.get("instructions")
    if instructions and isinstance(instructions, str):
        system_text = instructions

    messages = []
    input_items = body.get("input", [])
    if isinstance(input_items, str):
        messages.append({"role": "user", "content": input_items})
    elif isinstance(input_items, list):
        for item in input_items:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue

            item_type = item.get("type", "")
            if item_type == "message":
                role = item.get("role", "user")
                content = item.get("content", "")
                if isinstance(content, str):
                    messages.append({"role": role, "content": content})
                elif isinstance(content, list):
                    anthropic_parts = []
                    for part in content:
                        part_type = part.get("type")
                        if part_type == "input_text":
                            anthropic_parts.append({"type": "text", "text": part.get("text", "")})
                        elif part_type == "input_image" and part.get("image_url"):
                            image_url = part["image_url"]
                            if image_url.startswith("data:") and ";base64," in image_url:
                                header, data = image_url.split(",", 1)
                                media_type = header[5:].split(";", 1)[0]
                                anthropic_parts.append({
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": media_type, "data": data},
                                })
                            else:
                                anthropic_parts.append({
                                    "type": "image",
                                    "source": {"type": "url", "url": image_url},
                                })
                    if anthropic_parts:
                        messages.append({"role": role, "content": anthropic_parts})

            elif item_type == "function_call":
                raw_args = item.get("arguments", "{}")
                if not isinstance(raw_args, str):
                    raw_args = json.dumps(raw_args)
                messages.append({
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": item.get("call_id", item.get("id", "toolu_" + secrets.token_hex(12))),
                        "name": item.get("name", ""),
                        "input": json.loads(raw_args) if isinstance(raw_args, str) else {},
                    }],
                })

            elif item_type == "function_call_output":
                messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": item.get("call_id", ""),
                        "content": item.get("output", "") if isinstance(item.get("output"), str) else json.dumps(item.get("output", "")),
                    }],
                })

    req: dict = {"messages": messages}
    if system_text:
        req["system"] = system_text
    if body.get("max_output_tokens"):
        req["max_tokens"] = body["max_output_tokens"]
    else:
        # Anthropic requires max_tokens — use a generous default
        req["max_tokens"] = 16384
    for key in ("temperature", "top_p", "stream"):
        if key in body:
            req[key] = body[key]

    # Tools
    resp_tools = body.get("tools", [])
    if resp_tools:
        anthropic_tools = []
        for t in resp_tools:
            if t.get("type") == "function":
                anthropic_tools.append({
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "input_schema": t.get("parameters", {}),
                })
        if anthropic_tools:
            req["tools"] = anthropic_tools

    # Tool choice
    tc = body.get("tool_choice")
    if tc:
        if isinstance(tc, str):
            if tc == "required":
                req["tool_choice"] = {"type": "any"}
            elif tc == "none":
                pass  # Anthropic doesn't have a direct "none" — just omit
            else:
                req["tool_choice"] = {"type": tc}
        elif isinstance(tc, dict):
            tc_type = tc.get("type", "")
            if tc_type == "function":
                req["tool_choice"] = {"type": "tool", "name": tc.get("name", "")}
            elif tc_type in ("auto", "required"):
                req["tool_choice"] = {"type": "any" if tc_type == "required" else "auto"}

    return req


def _anthropic_messages_to_responses(resp: dict, model: str) -> dict:
    """Convert Anthropic Messages response to OpenAI Responses API format."""
    now = int(__import__("time").time())
    resp_id = "resp_" + secrets.token_hex(16)
    content = resp.get("content", [])

    output_items = []
    for block in content:
        block_type = block.get("type", "")
        if block_type == "text":
            output_items.append({
                "type": "message",
                "id": "msg_" + secrets.token_hex(16),
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": block.get("text", ""), "annotations": []}],
            })
        elif block_type == "thinking":
            output_items.append({
                "type": "reasoning",
                "id": "rs_" + secrets.token_hex(16),
                "status": "completed",
                "summary": [{"type": "summary_text", "text": block.get("thinking", "")}],
            })
        elif block_type == "tool_use":
            output_items.append({
                "type": "function_call",
                "id": block.get("id", "fc_" + secrets.token_hex(12)),
                "call_id": block.get("id", "call_" + secrets.token_hex(12)),
                "name": block.get("name", ""),
                "arguments": json.dumps(block.get("input", {})),
                "status": "completed",
            })

    if not output_items:
        output_items.append({
            "type": "message",
            "id": "msg_" + secrets.token_hex(16),
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "", "annotations": []}],
        })

    response_usage = anthropic_usage_to_responses(resp.get("usage"))

    return {
        "id": resp_id,
        "object": "response",
        "created_at": now,
        "status": "completed",
        "completed_at": now,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": model,
        "output": output_items,
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": True,
        "temperature": None,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "truncation": "disabled",
        "usage": response_usage,
        "user": None,
        "metadata": {},
    }


async def _handle_responses_anthropic_stream(endpoint: str, messages_req: dict, model: str, headers: dict, provider: str = "", request: Request | None = None):
    """Handle streaming Responses API for Anthropic models.

    Collects Anthropic's SSE stream, then emits it as Responses API events.
    """
    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=messages_req, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error_openai(502, "api_error", "Cannot connect to Anthropic API")
    except Exception as e:
        await client.aclose()
        return _error_openai(502, "api_error", f"Anthropic error: {e}")

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error_openai(resp, err_body.decode(errors="replace"), "Anthropic")

    # Collect the full Anthropic response from the SSE stream
    try:
        anthropic_resp = await _collect_anthropic_stream(resp)
    except Exception as e:
        return _error_openai(502, "api_error", f"Anthropic stream collection failed: {e}")
    finally:
        await resp.aclose()
        await client.aclose()

    result = _anthropic_messages_to_responses(anthropic_resp, model)

    # Emit the same output-level text/reasoning events as other translated paths.
    return StreamingResponse(
        responses_result_events(result),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _collect_anthropic_stream(resp: httpx.Response) -> dict:
    """Consume an Anthropic SSE stream and reassemble a complete Messages response."""
    msg_data: dict = {}
    content_blocks: dict[int, dict] = {}  # index -> block
    usage: dict = {}
    saw_final_usage = False
    saw_message_stop = False

    buffer = ""
    async for chunk in resp.aiter_bytes():
        buffer += chunk.decode("utf-8", errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].lstrip()
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue

            event_type = data.get("type", "")
            if event_type == "error":
                raw_error = data.get("error")
                if isinstance(raw_error, dict):
                    message = raw_error.get("message") or raw_error.get("type")
                else:
                    message = data.get("message") or raw_error
                raise ValueError(str(message or "Anthropic stream error"))

            if event_type == "message_start":
                msg_data = data.get("message", {})
                initial_usage = msg_data.get("usage")
                if usage_was_reported(initial_usage):
                    usage.update(initial_usage)
            elif event_type == "content_block_start":
                block = data.get("content_block", {})
                idx = data.get("index", len(content_blocks))
                content_blocks[idx] = block
            elif event_type == "content_block_delta":
                idx = data.get("index", 0)
                delta = data.get("delta", {})
                if idx in content_blocks:
                    if delta.get("type") == "text_delta":
                        content_blocks[idx]["text"] = content_blocks[idx].get("text", "") + delta.get("text", "")
                    elif delta.get("type") == "thinking_delta":
                        content_blocks[idx]["thinking"] = content_blocks[idx].get("thinking", "") + delta.get("thinking", "")
                    elif delta.get("type") == "input_json_delta":
                        existing = content_blocks[idx].get("_partial_input", "")
                        content_blocks[idx]["_partial_input"] = existing + delta.get("partial_json", "")
            elif event_type == "message_delta":
                delta = data.get("delta", {})
                if "stop_reason" in delta:
                    msg_data["stop_reason"] = delta["stop_reason"]
                usage_update = data.get("usage")
                if usage_was_reported(usage_update):
                    usage.update(usage_update)
                    saw_final_usage = True
            elif event_type == "message_stop":
                saw_message_stop = True

    if not saw_message_stop or not saw_final_usage:
        raise ValueError("Anthropic stream ended before final usage/message_stop")

    # Assemble content blocks, parsing any accumulated JSON input
    content = []
    for idx in sorted(content_blocks):
        block = content_blocks[idx]
        block_type = block.get("type", "")
        if block_type == "text":
            content.append({"type": "text", "text": block.get("text", "")})
        elif block_type == "thinking":
            content.append({"type": "thinking", "thinking": block.get("thinking", "")})
        elif block_type == "tool_use":
            raw_input = block.get("_partial_input", "{}")
            try:
                parsed_input = json.loads(raw_input)
            except json.JSONDecodeError:
                parsed_input = {}
            content.append({
                "type": "tool_use",
                "id": block.get("id", "toolu_" + secrets.token_hex(12)),
                "name": block.get("name", ""),
                "input": parsed_input,
            })

    msg_data["content"] = content
    if usage:
        msg_data["usage"] = usage

    return msg_data


async def _handle_sync(
    endpoint: str, openai_req: dict, model: str, headers: dict, has_tools: bool, thinking_enabled: bool,
    info=None, request: Request | None = None,
) -> JSONResponse:
    """Handle non-streaming Anthropic request.

    Fireworks requires stream=true for max_tokens > 4096, so we always stream
    from the provider and reassemble into a single response.
    """
    provider = getattr(info, "provider", "") if info is not None else ""
    openai_req["stream"] = True
    _maybe_stream_options(openai_req, info if info is not None else SimpleNamespace(quirks=frozenset()))

    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=openai_req, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error(502, "api_error", "Cannot connect to cloud provider")
    except Exception as e:
        await client.aclose()
        return _error(502, "api_error", f"Provider error: {e}")

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error(resp, err_body.decode(errors="replace"), "Provider")

    # Consume SSE stream and reassemble into a single OpenAI-shaped response
    try:
        openai_resp = await _collect_stream(resp)
    except Exception as e:
        return _error(502, "api_error", f"Stream collection failed: {e}")
    finally:
        await resp.aclose()
        await client.aclose()

    result = openai_to_anthropic(openai_resp, model, has_tools=has_tools, thinking_enabled=thinking_enabled)

    # Log cache hit rate
    usage = openai_resp.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if prompt_tokens and cached:
        log.info("Cache hit: %d/%d prompt tokens cached (%.0f%%)", cached, prompt_tokens, cached / prompt_tokens * 100)

    return JSONResponse(content=result)


async def _handle_streaming(
    endpoint: str, openai_req: dict, model: str, headers: dict, has_tools: bool, thinking_enabled: bool,
    info=None, request: Request | None = None,
):
    provider = getattr(info, "provider", "") if info is not None else ""
    openai_req["stream"] = True
    # Request a final usage chunk so the stream translator can capture token
    # counts for the ledger. Without this, OpenAI-compatible providers (e.g.
    # Fireworks) omit usage from the SSE stream and every streaming request
    # records 0 tokens / $0 cost. Skipped for no_stream_options providers.
    _maybe_stream_options(openai_req, info if info is not None else SimpleNamespace(quirks=frozenset()))

    client = httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS)
    try:
        resp = await _retry_send_stream_with_model_fallback(
            client, endpoint, json=openai_req, headers=headers,
            provider=provider, request=request,
        )
    except httpx.ConnectError:
        await client.aclose()
        return _error(502, "api_error", "Cannot connect to cloud provider")
    except Exception as e:
        await client.aclose()
        return _error(502, "api_error", f"Provider error: {e}")

    if resp.status_code != 200:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return upstream_error(resp, err_body.decode(errors="replace"), "Provider")

    async def event_generator():
        try:
            async for event in translate_stream(
                resp.aiter_bytes(), model, has_tools=has_tools, thinking_enabled=thinking_enabled,
            ):
                yield event
        except httpx.TimeoutException as exc:
            log.warning("Messages stream timed out for %s: %s", model, exc)
            yield _stream_error_event("Provider stream timed out before completing")
        except httpx.HTTPError as exc:
            log.warning("Messages stream failed for %s: %s", model, exc)
            yield _stream_error_event(f"Provider stream failed: {type(exc).__name__}")
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_streaming_google(
    endpoint: str, openai_req: dict, model: str, headers: dict, has_tools: bool, thinking_enabled: bool,
    info=None, request: Request | None = None,
):
    """Handle streaming for Google+tools: use non-streaming upstream to guarantee
    thought_signature capture, then generate Anthropic SSE events from the response."""
    provider = getattr(info, "provider", "") if info is not None else ""
    # Force non-streaming upstream to capture extra_content reliably
    openai_req.pop("stream", None)

    async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT_SECONDS) as client:
        try:
            resp = await _retry_post_with_model_fallback(
                client, endpoint, json=openai_req, headers=headers,
                provider=provider, request=request,
            )
        except httpx.ConnectError:
            return _error(502, "api_error", "Cannot connect to Google API")
        except Exception as e:
            return _error(502, "api_error", f"Google error: {e}")

    if resp.status_code != 200:
        return upstream_error(resp, resp.text, "Google")

    openai_resp = resp.json()

    # Capture and cache thought_signatures from all tool_calls
    for tc in (openai_resp.get("choices", [{}])[0].get("message", {}).get("tool_calls") or []):
        ec = tc.get("extra_content")
        if ec:
            tc_id = tc.get("id", "")
            store_from_extra_content(tc_id, ec)
            ts = (ec.get("google") or {}).get("thought_signature")
            if ts:
                log.info("signature_cache: captured thought_signature from non-streaming response for %s", tc_id)

    # Convert to Anthropic format
    anthropic_msg = openai_to_anthropic(openai_resp, model, has_tools=has_tools, thinking_enabled=thinking_enabled)

    # Log cache hit rate
    usage = openai_resp.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if prompt_tokens and cached:
        log.info("Cache hit: %d/%d prompt tokens cached (%.0f%%)", cached, prompt_tokens, cached / prompt_tokens * 100)

    # Generate Anthropic SSE events from the complete response
    msg_id = anthropic_msg["id"]
    content = anthropic_msg.get("content", [])
    stop_reason = anthropic_msg.get("stop_reason", "end_turn")
    anthropic_usage = anthropic_msg.get("usage")
    input_tokens = (anthropic_usage or {}).get("input_tokens", 0)

    def _sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def generate_sse():
        # message_start
        yield _sse("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        })

        # Content blocks
        for idx, block in enumerate(content):
            block_type = block.get("type", "text")

            # content_block_start
            if block_type == "text":
                start_block = {"type": "text", "text": ""}
            elif block_type == "thinking":
                start_block = {"type": "thinking", "thinking": ""}
            elif block_type == "tool_use":
                start_block = {"type": "tool_use", "id": block["id"], "name": block["name"]}
                if block.get("thought_signature"):
                    start_block["thought_signature"] = block["thought_signature"]
            else:
                start_block = dict(block)

            yield _sse("content_block_start", {
                "type": "content_block_start",
                "index": idx,
                "content_block": start_block,
            })

            # content_block_delta — send full content as a single delta
            if block_type == "text":
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "text_delta", "text": block.get("text", "")},
                })
            elif block_type == "thinking":
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                })
            elif block_type == "tool_use":
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(block.get("input", {}))},
                })

            # content_block_stop
            yield _sse("content_block_stop", {
                "type": "content_block_stop",
                "index": idx,
            })

        # message_delta
        message_delta = {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
        }
        if anthropic_usage is not None:
            message_delta["usage"] = anthropic_usage
        yield _sse("message_delta", message_delta)

        # message_stop
        yield _sse("message_stop", {"type": "message_stop"})

    return StreamingResponse(
        generate_sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
