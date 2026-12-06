"""Speech to text and text to speech: OpenAI's ``/v1/audio/transcriptions`` and ``/v1/audio/speech``.

Like the media routes (src/media.py), the gateway authenticates, authorizes the model (and, as
for chat, its provider's ``consumers`` grant and cost limits), records the ledger without
reading the body and forwards each request once to the model's provider
(oMLX's ``audio`` extra on this Mac): no retries, pools, fallbacks or federation. Unlike media,
an audio model is also reachable through an ``stt`` or ``tts`` profile (src/profiles.py), so a
profile-only consumer credential can transcribe and speak without direct model access.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.formparsers import MultiPartException, MultiPartParser

from src import alerts, cost_limits, federation, profiles, providers
from src.auth import AuthIdentity, require_client_auth
from src.request_options import upstream_auth_headers

log = logging.getLogger(__name__)

router = APIRouter()

# OpenAI's own upload limit; the whole multipart body counts, however it is framed or chunked.
MAX_AUDIO_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_JSON_BYTES = 1_000_000
MAX_FORM_FIELDS = 24
_TRUTHY = frozenset({"true", "1", "yes"})
_ERROR_CODE_HEADER = "X-Model-Gateway-Error-Code"
_COST_LIMIT_CODE = "cost_limit_exceeded"
AUDIO_TIMEOUT = httpx.Timeout(600, connect=10)
# Tests replace this with an httpx.MockTransport.
_transport: httpx.AsyncBaseTransport | None = None


def _error(status: int, message: str, code: str | None = None, error_type: str | None = None) -> JSONResponse:
    if error_type is None:
        error_type = "invalid_request_error" if status < 500 else "api_error"
    error = {"message": message, "type": error_type}
    if code:
        error["code"] = code
    return JSONResponse(status_code=status, content={"error": error})


class _Refused(Exception):
    def __init__(self, response: JSONResponse):
        self.response = response


class _TooLarge(MultiPartException):
    """A MultiPartException, so the parser closes the files it spooled before raising it."""


def _too_large() -> _Refused:
    return _Refused(_error(413, "Request body exceeds the byte limit", "request_too_large"))


# Request checks -------------------------------------------------------------


def _authenticate(request: Request) -> AuthIdentity:
    if federation.manager().has_forwarding_headers(request):
        raise _Refused(_error(403, "Audio is not available through federation"))
    return require_client_auth(request)


def _profile_error(exc: profiles.ProfileError) -> _Refused:
    error_type = "authentication_error" if exc.status == 401 else None
    return _Refused(_error(exc.status, exc.message, exc.code, error_type))


def _provider_refused(identity: AuthIdentity, info: providers.ProviderInfo, model: str) -> bool:
    """Whether the provider's ``consumers`` grant excludes this caller, as chat checks it
    (src/server.py ``_provider_permitted``)."""
    if providers.consumer_permitted(identity, info.provider):
        return False
    log.warning("Provider %r refused for this caller (model %r)", info.provider, model)
    return True


def _resolve_profile(
    identity: AuthIdentity, selector: str, modality: str,
) -> tuple[providers.ProviderInfo, profiles.ExecutionProfile]:
    try:
        execution = profiles.resolve_audio_profile(selector, modality=modality, principal=identity.principal)
    except profiles.ProfileError as exc:
        raise _profile_error(exc) from exc
    info = providers.resolve(execution.model)
    if info is not None and _provider_refused(identity, info, execution.model):
        # Not found, as chat answers it, without naming the route behind the profile.
        raise _profile_error(profiles.ProfileError(404, "profile_route_unavailable", "Profile route is unavailable"))
    if info is None or info.modality != modality:
        raise _profile_error(profiles.ProfileError(503, "profile_route_unavailable", "Profile route is unavailable"))
    return info, execution


def _authorize_model(identity: AuthIdentity, model: object, modality: str) -> providers.ProviderInfo:
    # The allowlist comes first, so a name the credential may not use reveals nothing
    # about it (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 1).
    principal = identity.principal
    if principal is not None and (
        not principal.allow_direct_models
        or (principal.models is not None
            and not providers.direct_model_permitted(model, principal.models, principal.namespaces))
    ):
        raise _Refused(_error(403, "Consumer principal is not authorized to invoke this model",
                              "direct_model_access_denied"))
    if not isinstance(model, str) or not model:
        raise _Refused(_error(400, "`model` is required", "missing_required_parameter"))
    info = providers.resolve(model)
    if info is not None and _provider_refused(identity, info, model):
        info = None  # refused as if there were no route, as chat refuses it
    if info is None:
        reason = providers.model_availability(model).get("reason") or "unavailable"
        if reason == "model_not_found":
            raise _Refused(_error(404, f"Model '{model}' not found in gateway", "model_not_found"))
        raise _Refused(_error(404, f"Model '{model}' is unavailable ({reason})", "model_unavailable"))
    if info.modality != modality:
        raise _Refused(_error(400, f"Model '{model}' is a {info.modality} model, not a {modality} model",
                              "wrong_modality"))
    return info


def _resolve(
    identity: AuthIdentity, model: object, modality: str,
) -> tuple[providers.ProviderInfo, profiles.ExecutionProfile | None]:
    """The provider route for ``model``: an ``stt``/``tts`` profile's route, or a direct model."""
    if profiles.is_selector(model):
        return _resolve_profile(identity, model, modality)
    return _authorize_model(identity, model, modality), None


def _content_length_exceeds(request: Request, limit: int) -> bool:
    length = request.headers.get("content-length", "").strip()
    return length.isdigit() and int(length) > limit


async def _bounded_stream(request: Request, limit: int) -> AsyncIterator[bytes]:
    """The request body, refused once it passes ``limit`` bytes whatever Content-Length said."""
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise _TooLarge("Request body exceeds the byte limit")
        yield chunk


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


async def _json_body(request: Request) -> dict:
    if _content_length_exceeds(request, MAX_JSON_BYTES):
        raise _too_large()
    raw = bytearray()
    try:
        async for chunk in _bounded_stream(request, MAX_JSON_BYTES):
            raw.extend(chunk)
    except _TooLarge:
        raise _too_large() from None
    try:
        body = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        # ValueError covers JSONDecodeError, UnicodeDecodeError, NaN/Infinity and over-long integers.
        body = None
    if not isinstance(body, dict):
        raise _Refused(_error(400, "The request body must be a JSON object"))
    return body


async def _audio_form(request: Request) -> tuple[dict[str, str | list[str]], tuple[str, bytes, str | None]]:
    """A transcription upload's text fields (a repeated field, such as
    ``timestamp_granularities[]``, as a list) and its one ``file``."""
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise _Refused(_error(400, "Send the audio as a multipart/form-data upload with a `file` field"))
    if _content_length_exceeds(request, MAX_AUDIO_UPLOAD_BYTES):
        raise _too_large()
    parser = MultiPartParser(request.headers, _bounded_stream(request, MAX_AUDIO_UPLOAD_BYTES),
                             max_files=1, max_fields=MAX_FORM_FIELDS)
    try:
        form = await parser.parse()
    except _TooLarge:
        raise _too_large() from None
    except MultiPartException as exc:
        raise _Refused(_error(400, f"The multipart upload is malformed: {exc}" if str(exc)
                              else "The multipart upload is malformed")) from None
    except ValueError:
        raise _Refused(_error(400, "The multipart upload is malformed")) from None
    try:
        fields: dict[str, str | list[str]] = {}
        upload = None
        for key, value in form.multi_items():
            if isinstance(value, str):
                previous = fields.get(key)
                if previous is None:
                    fields[key] = value
                else:
                    fields[key] = [*previous, value] if isinstance(previous, list) else [previous, value]
            elif key == "file":
                upload = (value.filename or "audio", await value.read(), value.content_type)
            else:
                raise _Refused(_error(400, f"Unexpected file field '{key}'"))
    finally:
        await form.close()
    if upload is None:
        raise _Refused(_error(400, "`file` is required", "missing_required_parameter"))
    return fields, upload


def _set_ledger(request: Request, model: str, info: providers.ProviderInfo,
                execution: profiles.ExecutionProfile | None, *, is_stream: bool = False) -> None:
    request.state.ledger_ctx = {
        "model": model,
        "provider": info.provider,
        "provider_model_id": info.provider_model_id,
        "is_stream": is_stream,
        # Audio bytes carry no token usage: record without reading the body.
        "record_without_body": True,
        "profile_id": getattr(execution, "profile_id", None),
        "profile_namespace": getattr(execution, "namespace", None),
        "profile_version": getattr(execution, "gateway_version", None),
    }


def _cost_limit_error(identity: AuthIdentity, info: providers.ProviderInfo) -> JSONResponse | None:
    """429 when a cost-limit policy matching the provider and caller is exceeded, as chat
    refuses it (src/server.py ``_cost_limit_error``). Audio itself is recorded without a cost
    for now, so only spending the ledger meters can exceed a policy."""
    config = providers._load_config()
    principal = identity.principal
    caller = (cost_limits.CallerScope(source=principal.consumer, credential=principal.credential_id)
              if principal is not None else cost_limits.CallerScope(source=identity.kind))
    blocking = cost_limits.evaluate_for_execution(info.provider, config, caller=caller)
    if blocking is None:
        return None
    alerts.emit_cost_limit_alert(blocking, config, config_path=providers.CONFIG_PATH)
    response = _error(429, blocking.error_message(), _COST_LIMIT_CODE, "rate_limit_error")
    response.headers[_ERROR_CODE_HEADER] = _COST_LIMIT_CODE
    retry_after = blocking.retry_after_seconds()
    if retry_after is not None:
        response.headers["Retry-After"] = str(retry_after)
    return response


# Upstream -------------------------------------------------------------------


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=AUDIO_TIMEOUT, transport=_transport)


def _url(info: providers.ProviderInfo, path: str) -> str:
    return info.base_url.rstrip("/") + path


def _headers(info: providers.ProviderInfo) -> dict[str, str]:
    return upstream_auth_headers(info.api_key, "openai", ())


def _unreachable(info: providers.ProviderInfo, exc: httpx.HTTPError) -> JSONResponse:
    log.warning("audio provider %s failed: %s", info.provider, type(exc).__name__)
    if isinstance(exc, httpx.TimeoutException):
        return _error(504, f"Provider '{info.provider}' timed out")
    return _error(502, f"Provider '{info.provider}' is unreachable")


def _relay(upstream: httpx.Response, content: bytes | None = None) -> Response:
    if upstream.status_code in (401, 403):
        # The gateway's provider key, not the client's: never let a client read it as its own.
        log.warning("audio provider rejected the gateway's key (HTTP %s)", upstream.status_code)
        return _error(502, "The audio provider rejected the gateway's credentials")
    headers = {}
    if retry_after := upstream.headers.get("retry-after"):
        headers["Retry-After"] = retry_after
    return Response(
        content=upstream.content if content is None else content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
        headers=headers,
    )


class _UpstreamStream(StreamingResponse):
    """Relays a streamed upstream response, and always closes it and its client: when the
    stream ends, fails, or the client disconnects before or while it is sent."""

    def __init__(self, upstream: httpx.Response, client: httpx.AsyncClient):
        self._upstream = upstream
        self._http = client
        super().__init__(self._chunks(), status_code=upstream.status_code,
                         media_type=upstream.headers.get("content-type", "application/octet-stream"))

    async def _close(self) -> None:
        try:
            await self._upstream.aclose()
        finally:
            await self._http.aclose()

    async def _chunks(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._upstream.aiter_bytes():
                yield chunk
        except httpx.HTTPError as exc:
            # The status is sent: abort the body so the client sees it incomplete, not finished.
            log.warning("audio provider stream failed: %s", type(exc).__name__)
            raise
        finally:
            await self._close()

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._close()


async def _stream(info: providers.ProviderInfo, path: str, **content) -> Response:
    """POST ``content`` (httpx's ``json``, or ``data`` and ``files``) to ``path`` and relay the
    response as the provider produces it."""
    client = _client()
    try:
        upstream = await client.send(
            client.build_request("POST", _url(info, path), headers=_headers(info), **content),
            stream=True,
        )
    except httpx.HTTPError as exc:
        await client.aclose()
        return _unreachable(info, exc)
    except BaseException:
        await client.aclose()
        raise
    if upstream.is_success:
        return _UpstreamStream(upstream, client)
    # An error is relayed whole, never as a started 200 stream.
    try:
        content = await upstream.aread()
    except httpx.HTTPError as exc:
        return _unreachable(info, exc)
    finally:
        await upstream.aclose()
        await client.aclose()
    return _relay(upstream, content)


# Routes ---------------------------------------------------------------------


@router.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    """Speech to text: a multipart ``file`` upload, forwarded once with the provider's model id;
    the result streamed as it is made when the ``stream`` field asks for it."""
    try:
        identity = _authenticate(request)
        fields, upload = await _audio_form(request)
        info, execution = _resolve(identity, fields.get("model"), "stt")
    except _Refused as refused:
        return refused.response
    model = execution.model if execution is not None else fields["model"]
    requested = fields.get("stream")
    stream = isinstance(requested, str) and requested.strip().lower() in _TRUTHY
    _set_ledger(request, model, info, execution, is_stream=stream)
    if (cost_error := _cost_limit_error(identity, info)) is not None:
        return cost_error
    fields["model"] = info.provider_model_id
    if stream:
        fields["stream"] = "true"
    log.info("transcription %s -> %s%s", model, info.provider, " (stream)" if stream else "")
    if stream:
        return await _stream(info, "/audio/transcriptions", data=fields, files=[("file", upload)])
    try:
        async with _client() as client:
            upstream = await client.post(_url(info, "/audio/transcriptions"), data=fields,
                                         files=[("file", upload)], headers=_headers(info))
    except httpx.HTTPError as exc:
        return _unreachable(info, exc)
    return _relay(upstream)


@router.post("/v1/audio/speech")
async def speech(request: Request):
    """Text to speech: the audio bytes, streamed as they are made when the body asks for ``stream``."""
    try:
        identity = _authenticate(request)
        body = await _json_body(request)
        info, execution = _resolve(identity, body.get("model"), "tts")
    except _Refused as refused:
        return refused.response
    model = execution.model if execution is not None else body["model"]
    stream = bool(body.get("stream"))
    _set_ledger(request, model, info, execution, is_stream=stream)
    if (cost_error := _cost_limit_error(identity, info)) is not None:
        return cost_error
    body["model"] = info.provider_model_id
    log.info("speech %s -> %s%s", model, info.provider, " (stream)" if stream else "")
    if stream:
        return await _stream(info, "/audio/speech", json=body)
    try:
        async with _client() as client:
            upstream = await client.post(_url(info, "/audio/speech"), json=body, headers=_headers(info))
    except httpx.HTTPError as exc:
        return _unreachable(info, exc)
    return _relay(upstream)
