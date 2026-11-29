"""The ChatGPT plan's pooled WebSocket transport (src/chatgpt_ws.py)."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from websockets.exceptions import ConnectionClosedError
from websockets.protocol import State

from src import chatgpt_ws, server
from tests.test_chatgpt_plan import (  # noqa: F401 - fixtures
    MYAI, _chat, _fresh_auth_state, plan_upstream, token_endpoint,
)

ENDPOINT = "https://api.openai.com/v1/responses"
AUTH = {"Authorization": "Bearer plan-token"}
COMPLETED = [{"type": "codex.response.metadata", "headers": {"x-request-id": "r1"}},
             {"type": "response.created", "response": {}},
             {"type": "codex.rate_limits", "primary": {}},
             {"type": "response.output_text.delta", "delta": "ok"},
             {"type": "response.completed", "response": {"usage": {"input_tokens": 100, "output_tokens": 2,
                                                                   "input_tokens_details": {"cached_tokens": 96}}}}]


class FakeWebSocket:
    """Answers each request sent on it with the next scripted list of events."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent: list[dict] = []
        self.pending: list[dict] = []
        self.state = State.OPEN

    async def send(self, message):
        if self.state is not State.OPEN or not self.replies:
            # Out of replies: the server closed the connection.
            self.state = State.CLOSED
            raise ConnectionClosedError(None, None)
        self.sent.append(json.loads(message))
        self.pending = list(self.replies.pop(0))

    async def recv(self):
        if self.state is not State.OPEN or not self.pending:
            self.state = State.CLOSED
            raise ConnectionClosedError(None, None)
        return json.dumps(self.pending.pop(0))

    async def close(self):
        self.state = State.CLOSED


@pytest.fixture
def sockets(monkeypatch):
    """Turn the transport on; each connection opened takes the next FakeWebSocket in ``queue``."""
    state = {"queue": [], "opened": []}

    async def connect(url, authorization):
        state["opened"].append((url, authorization))
        if not state["queue"]:
            raise OSError("no connection")
        return state["queue"].pop(0)

    monkeypatch.setattr(chatgpt_ws, "ENABLED", True)
    monkeypatch.setattr(chatgpt_ws, "_connect", connect)
    return state


async def _read(body, **kwargs):
    stream = await chatgpt_ws.open_stream(ENDPOINT, body, AUTH, read_timeout=5, **kwargs)
    if stream is None:
        return None, None
    try:
        chunks = [chunk async for chunk in stream.aiter_bytes()]
    finally:
        await stream.aclose()
    return stream, b"".join(chunks).decode()


def _body(key=None, first="hi"):
    body = {"model": "gpt-6.1-sol", "store": False, "stream": True, "instructions": "sys",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": first}]}]}
    if key:
        body["prompt_cache_key"] = key
    return body


def test_a_conversation_reuses_its_connection_and_streams_like_http(sockets):
    ws = FakeWebSocket([COMPLETED, COMPLETED])
    sockets["queue"] = [ws]

    async def run():
        first = await _read(_body())
        second = await _read({**_body(), "input": [*_body()["input"], {"type": "message", "role": "user",
                                                                         "content": [{"type": "input_text", "text": "more"}]}]})
        return first, second

    (stream, text), (_, again) = asyncio.run(run())
    assert sockets["opened"] == [("wss://api.openai.com/v1/responses", "Bearer plan-token")]
    assert len(ws.sent) == 2 and stream.status_code == 200
    assert ws.sent[0]["type"] == "response.create" and "stream" not in ws.sent[0]
    assert ws.sent[0]["store"] is False and ws.sent[0]["instructions"] == "sys"
    assert text.startswith("event: response.created\ndata: ") and text == again
    assert "codex." not in text  # HTTP sends these as headers, not events
    assert '"cached_tokens": 96' in text


def test_conversations_and_concurrent_requests_get_their_own_connections(sockets):
    sockets["queue"] = [FakeWebSocket([COMPLETED]) for _ in range(3)]

    async def run():
        one = await chatgpt_ws.open_stream(ENDPOINT, _body(key="a"), AUTH, read_timeout=5)
        two = await chatgpt_ws.open_stream(ENDPOINT, _body(key="a"), AUTH, read_timeout=5)  # while one runs
        await _read(_body(key="b"))
        for stream in (one, two):
            [chunk async for chunk in stream.aiter_bytes()]
            await stream.aclose()
        return {key: len(conns) for key, conns in chatgpt_ws._idle.items()}

    idle = asyncio.run(run())
    assert len(sockets["opened"]) == 3
    assert sorted(idle.values()) == [1, 2]


def test_the_key_names_the_conversation_and_else_its_prefix():
    key = chatgpt_ws.conversation_key
    assert key(_body(key="c1"), "a") == key(_body(key="c1", first="other"), "a")
    assert key(_body(key="c1"), "a") != key(_body(key="c2"), "a")
    assert key(_body(), "a") == key({**_body(), "input": [*_body()["input"], {"x": 1}]}, "a")
    assert key(_body(), "a") != key(_body(first="other"), "a")
    assert key(_body(), "a") != key(_body(), "b")  # a refreshed token opens new connections


def test_a_reader_that_stops_at_the_terminal_event_returns_the_connection(sockets):
    sockets["queue"] = [FakeWebSocket([COMPLETED])]

    async def run():
        stream = await chatgpt_ws.open_stream(ENDPOINT, _body(), AUTH, read_timeout=5)
        async for chunk in stream.aiter_bytes():
            if b"response.completed" in chunk:
                break  # as the translators do
        await stream.aclose()

    asyncio.run(run())
    assert sum(map(len, chatgpt_ws._idle.values())) == 1


def test_an_unfinished_response_closes_its_connection(sockets):
    ws = FakeWebSocket([COMPLETED])
    sockets["queue"] = [ws]

    async def run():
        stream = await chatgpt_ws.open_stream(ENDPOINT, _body(), AUTH, read_timeout=5)
        async for _ in stream.aiter_bytes():
            break  # the client went away
        await stream.aclose()

    asyncio.run(run())
    assert ws.state is State.CLOSED and chatgpt_ws._idle == {}


def test_a_connection_closed_while_idle_is_replaced_once(sockets):
    stale, fresh = FakeWebSocket([COMPLETED]), FakeWebSocket([COMPLETED])
    sockets["queue"] = [stale, fresh]

    async def run():
        await _read(_body())  # stale is now idle and out of replies: the server closed it
        return await _read(_body())

    stream, text = asyncio.run(run())
    assert stream is not None and "response.completed" in text
    assert len(sockets["opened"]) == 2 and len(fresh.sent) == 1


@pytest.mark.parametrize("replies", [[], [[{"type": "error", "status": 400, "error": {"code": "bad"}}]],
                                     [[{"type": "response.output_text.delta", "delta": "stray"}]]])
def test_anything_wrong_before_the_first_event_falls_back_to_http(sockets, replies):
    sockets["queue"] = [FakeWebSocket(replies)] if replies else []
    stream, _ = asyncio.run(_read(_body()))
    assert stream is None and chatgpt_ws._idle == {}


def test_a_failed_connection_sends_requests_over_http_for_a_while(sockets, monkeypatch):
    asyncio.run(_read(_body()))  # no connection to be had
    sockets["queue"] = [FakeWebSocket([COMPLETED])]
    assert asyncio.run(_read(_body()))[0] is None and len(sockets["opened"]) == 1
    monkeypatch.setattr(chatgpt_ws, "_unavailable_until", 0.0)  # the wait is over
    assert asyncio.run(_read(_body()))[0] is not None and len(sockets["opened"]) == 2


def test_a_refusal_is_not_an_outage(sockets):
    refusal = [{"type": "error", "status": 400, "error": {"code": "bad"}}]
    sockets["queue"] = [FakeWebSocket([refusal]), FakeWebSocket([COMPLETED])]
    assert asyncio.run(_read(_body()))[0] is None
    assert asyncio.run(_read(_body()))[0] is not None


def test_a_usage_limit_on_the_websocket_is_the_plans_429(plan_upstream, sockets, monkeypatch):
    import httpx

    from tests.test_chatgpt_plan import _AsyncClient

    limit = {"type": "usage_limit_error", "code": "subscription_sharing_usage_limit_exceeded", "message": "Limit reached"}
    sockets["queue"] = [FakeWebSocket([[{"type": "error", "status": 429, "error": limit}]])]
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": limit})

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _AsyncClient(transport=httpx.MockTransport(handler), **kw))
    result = _chat(MYAI, stream=True)
    assert result.status_code == 429 and len(calls) == 1
    assert result.headers["x-model-gateway-error-code"] == "subscription_sharing_usage_limit_exceeded"


def test_a_mid_stream_failure_is_an_httpx_error(sockets):
    sockets["queue"] = [FakeWebSocket([COMPLETED[:4]])]

    async def run():
        stream = await chatgpt_ws.open_stream(ENDPOINT, _body(), AUTH, read_timeout=5)
        try:
            [chunk async for chunk in stream.aiter_bytes()]
        finally:
            await stream.aclose()

    import httpx
    with pytest.raises(httpx.ReadError):
        asyncio.run(run())
    assert chatgpt_ws._idle == {}


@pytest.mark.parametrize("stream", [True, False])
def test_plan_chat_runs_over_the_websocket(plan_upstream, sockets, stream):
    seen, _ = plan_upstream
    ws = FakeWebSocket([COMPLETED])
    sockets["queue"] = [ws]
    result = _chat(MYAI, stream)
    assert result.status_code == 200
    assert seen == []  # nothing over HTTP
    assert ws.sent[0]["model"] == "gpt-6.1-sol" and ws.sent[0]["instructions"] == "sys"
    if stream:
        assert '"content": "ok"' in result.text and result.text.rstrip().endswith("data: [DONE]")
    else:
        assert result.json()["choices"][0]["message"]["content"] == "ok"
        assert result.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 96


def test_plan_chat_falls_back_to_http_without_a_websocket(plan_upstream, sockets):
    seen, _ = plan_upstream
    result = _chat(MYAI, True)
    assert result.status_code == 200 and len(seen) == 1 and len(sockets["opened"]) == 1


def test_openai_key_requests_stay_on_http(plan_upstream, sockets):
    seen, _ = plan_upstream
    result = TestClient(server.app).post(
        "/v1/chat/completions", headers={"Authorization": f"Bearer {MYAI}"},
        json={"model": "gpt-6.1-sol", "stream": True, "reasoning_effort": "high",
              "tools": [{"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}],
              "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]})
    assert result.status_code == 200 and len(seen) == 1 and sockets["opened"] == []


@pytest.mark.parametrize(("provider", "kept"), [("openai", True), ("openrouter", True), ("omlx", False),
                                                ("fireworks", False), ("databricks", False)])
def test_prompt_cache_key_reaches_only_upstreams_that_use_it(provider, kept):
    from types import SimpleNamespace

    request = {"model": "m", "messages": [], "prompt_cache_key": "conv-1"}
    server._drop_unused_prompt_cache_key(request, SimpleNamespace(provider=provider))
    assert ("prompt_cache_key" in request) is kept
