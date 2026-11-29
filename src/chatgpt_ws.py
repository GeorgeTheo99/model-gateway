"""ChatGPT plan requests over pooled WebSocket connections (docs/chatgpt-plan.md, Prompt caching).

Over HTTP each plan request lands on an arbitrary OpenAI machine, so a conversation's prompt is
almost never in the cache there: 16 identical 36k-token requests seconds apart read 0 cached
tokens, with or without ``prompt_cache_key`` (2026-11-29). One WebSocket connection stays on one
machine, and the second turn of a conversation on it read 99% of its prompt from the cache.

Each conversation reuses its own connections, picked by ``prompt_cache_key`` or else by the
request's instructions and first input item. A connection carries one response at a time, so a
second concurrent request in a conversation opens another. The full history is sent every time
(no ``previous_response_id``), so a lost connection costs only its cache. Anything that goes wrong
before the first event returns None, and the caller sends the request over HTTP as before.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.protocol import State

log = logging.getLogger("model-gateway")

ENABLED = os.environ.get("MODEL_GATEWAY_CHATGPT_WEBSOCKET", "1") != "0"
BETA_HEADER = "responses_websockets=2026-02-06"
IDLE_SECONDS = 15 * 60        # an idle conversation's connection closes after this
MAX_AGE_SECONDS = 50 * 60     # below the server's connection lifetime
MAX_IDLE_CONNECTIONS = 32
OPEN_TIMEOUT_SECONDS = 10
FIRST_EVENT_TIMEOUT_SECONDS = 20  # response.created comes at once from a healthy server
UNAVAILABLE_SECONDS = 5 * 60      # after a fresh connection fails, requests use HTTP for this long
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_TERMINAL = ("response.completed", "response.incomplete", "response.failed", "error")
# Over HTTP the plan needs stream: true; a WebSocket always streams and takes no such field.
_HTTP_ONLY_FIELDS = ("stream",)


@dataclass
class _Connection:
    ws: ClientConnection
    opened_at: float = field(default_factory=time.monotonic)
    idle_since: float = field(default_factory=time.monotonic)

    def usable(self, now: float) -> bool:
        return (self.ws.state is State.OPEN and now - self.idle_since < IDLE_SECONDS
                and now - self.opened_at < MAX_AGE_SECONDS)


_idle: dict[str, list[_Connection]] = {}
_closing: set[asyncio.Task] = set()
_unavailable_until = 0.0


def conversation_key(body: dict, authorization: str) -> str:
    """Which conversation a request belongs to, for this credential."""
    explicit = body.get("prompt_cache_key")
    if isinstance(explicit, str) and explicit:
        affinity = ["key", explicit]
    else:
        items = body.get("input")
        first = items[0] if isinstance(items, list) and items else None
        affinity = ["prefix", body.get("instructions"), first]
    material = json.dumps([authorization, *affinity], sort_keys=True, default=str)
    return hashlib.sha256(material.encode()).hexdigest()


def websocket_url(endpoint: str) -> str | None:
    if endpoint.startswith("https://") and endpoint.endswith("/responses"):
        return "wss://" + endpoint[len("https://"):]
    return None


async def _close(conn: _Connection) -> None:
    try:
        await conn.ws.close()
    except Exception:  # noqa: BLE001 - closing is best effort
        pass


def _close_later(conns: list[_Connection]) -> None:
    """Close connections no request holds without making the current request wait."""
    for conn in conns:
        task = asyncio.get_running_loop().create_task(_close(conn))
        _closing.add(task)
        task.add_done_callback(_closing.discard)


async def _connect(url: str, authorization: str) -> ClientConnection:
    return await connect(
        url, additional_headers={"Authorization": authorization, "OpenAI-Beta": BETA_HEADER},
        open_timeout=OPEN_TIMEOUT_SECONDS, close_timeout=2, max_size=MAX_MESSAGE_BYTES,
        ping_timeout=60,  # a slow reader delays pongs; don't end its response for that
    )


def _take(key: str) -> _Connection | None:
    """An idle connection for this conversation; closes every expired idle connection."""
    now = time.monotonic()
    stale: list[_Connection] = []
    for other in list(_idle):
        kept = []
        for conn in _idle[other]:
            (kept if conn.usable(now) else stale).append(conn)
        if kept:
            _idle[other] = kept
        else:
            del _idle[other]
    taken = _idle[key].pop() if key in _idle else None
    if key in _idle and not _idle[key]:
        del _idle[key]
    _close_later(stale)
    return taken


def _give_back(key: str, conn: _Connection) -> None:
    conn.idle_since = time.monotonic()
    _idle.setdefault(key, []).append(conn)
    everything = sorted(((c.idle_since, k, c) for k, conns in _idle.items() for c in conns), key=lambda t: t[0])
    evicted = everything[:max(0, len(everything) - MAX_IDLE_CONNECTIONS)]
    for _, other, oldest in evicted:
        _idle[other].remove(oldest)
        if not _idle[other]:
            del _idle[other]
    _close_later([oldest for _, _, oldest in evicted])


def _parse(message: str | bytes) -> dict:
    data = json.loads(message)
    if not isinstance(data, dict):
        raise ValueError("a WebSocket event must be an object")
    return data


def _is_metadata(event: dict) -> bool:
    """``codex.response.metadata`` and the like: what HTTP sends as response headers, not events."""
    return str(event.get("type") or "").startswith("codex.")


async def _next_event(ws: ClientConnection) -> dict:
    while _is_metadata(event := _parse(await ws.recv())):
        pass
    return event


def _sse(event: dict) -> bytes:
    return f"event: {event.get('type') or 'message'}\ndata: {json.dumps(event)}\n\n".encode()


class WebSocketStream:
    """One response read from a pooled connection, shaped like the httpx stream it replaces."""

    status_code = 200

    def __init__(self, key: str, conn: _Connection, first: dict, read_timeout: float | None):
        self.headers = httpx.Headers({"content-type": "text/event-stream"})
        self._key, self._conn, self._first, self._read_timeout = key, conn, first, read_timeout
        self._finished = False
        self._closed = False

    async def aiter_bytes(self):
        event = self._first
        while True:
            kind = event.get("type")
            if kind in _TERMINAL:
                # Set before the yield: a reader may stop at the terminal event. A failed response
                # leaves the connection usable; an error event may not.
                self._finished = kind != "error"
                yield _sse(event)
                return
            yield _sse(event)
            try:
                async with asyncio.timeout(self._read_timeout):
                    event = await _next_event(self._conn.ws)
            except TimeoutError:
                raise httpx.ReadTimeout("The ChatGPT plan sent nothing in time") from None
            except (ConnectionClosed, ValueError) as exc:
                raise httpx.ReadError(f"The ChatGPT plan's WebSocket failed: {type(exc).__name__}") from None

    async def aread(self) -> bytes:
        return b""

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finished and self._conn.ws.state is State.OPEN:
            _give_back(self._key, self._conn)
        else:
            await _close(self._conn)  # mid-response: closing it stops the response upstream


async def _first_event(conn: _Connection, payload: str) -> dict:
    await conn.ws.send(payload)
    async with asyncio.timeout(FIRST_EVENT_TIMEOUT_SECONDS):
        event = await _next_event(conn.ws)
    if event.get("type") not in ("response.created", "error"):
        # Left over from before, or not this API: the connection can't be trusted.
        raise ValueError(f"unexpected first event {event.get('type')!r}")
    return event


async def open_stream(endpoint: str, body: dict, headers: dict, *, read_timeout: float | None) -> WebSocketStream | None:
    """The plan's response to ``body`` over a pooled WebSocket, or None to send it over HTTP."""
    global _unavailable_until
    url = websocket_url(endpoint)
    authorization = headers.get("Authorization") or ""
    if not ENABLED or url is None or not authorization or time.monotonic() < _unavailable_until:
        return None
    key = conversation_key(body, authorization)
    payload = json.dumps({"type": "response.create",
                          **{name: value for name, value in body.items() if name not in _HTTP_ONLY_FIELDS}})
    conn = _take(key)
    reused = conn is not None
    while True:
        try:
            if conn is None:
                conn = _Connection(await _connect(url, authorization))
            first = await _first_event(conn, payload)
        except asyncio.CancelledError:
            if conn is not None:
                await _close(conn)
            raise
        except (ConnectionClosed, OSError, TimeoutError, WebSocketException, ValueError) as exc:
            if conn is not None:
                await _close(conn)
            if reused and not isinstance(exc, TimeoutError):
                # The server closed it while it sat idle: open a fresh one once. A silent server
                # isn't asked twice; HTTP takes the request.
                conn, reused = None, False
                continue
            _unavailable_until = time.monotonic() + UNAVAILABLE_SECONDS
            log.warning("ChatGPT plan WebSocket unavailable (%s); using HTTP for %d min",
                        type(exc).__name__, UNAVAILABLE_SECONDS // 60)
            return None
        break
    if first.get("type") == "error":
        # Refused before it started (a bad request, an expired token, a usage limit): HTTP gives the
        # same refusal its status code, and the caller's retry and refresh rules apply to it.
        log.warning("ChatGPT plan WebSocket refused the request (%s); sending over HTTP",
                    (first.get("error") or {}).get("code") or first.get("status") or "error")
        await _close(conn)
        return None
    log.info("ChatGPT plan request over WebSocket (%s connection)", "reused" if reused else "new")
    return WebSocketStream(key, conn, first, read_timeout)
