"""Tests for direct Google -> OpenRouter credit-depletion failover and route coexistence."""

import json

import httpx
import yaml
from fastapi.testclient import TestClient

from src import directory, providers, server, shipped, upstream

ADMIN = {"Authorization": "Bearer admin"}
_RealAsyncClient = httpx.AsyncClient


def _google_and_openrouter_snapshot(corrections):
    neon = {
        "id": "gemini-4-neon",
        "name": "Gemini 4 Neon",
        "reasoning": True,
        "tool_call": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high", "xhigh"]}],
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "limit": {"context": 1048576, "output": 65536},
        "cost": {"input": 3.0, "output": 15.0, "cache_read": 0.15},
        "canonical_model_id": "google/gemini-4-neon",
        "release_date": "2026-11-18",
    }
    argon = {
        "id": "gemini-4-argon",
        "name": "Gemini 4 Argon",
        "reasoning": True,
        "tool_call": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high", "xhigh"]}],
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "limit": {"context": 1048576, "output": 65536},
        "cost": {"input": 2.0, "output": 10.0, "cache_read": 0.1},
        "canonical_model_id": "google/gemini-4-argon",
        "release_date": "2026-11-18",
    }
    return directory.build_snapshot(
        {
            "google": {"models": {"gemini-4-neon": neon, "gemini-4-argon": argon}},
            "openrouter": {
                "models": {
                    "google/gemini-4-neon": {**neon, "id": "google/gemini-4-neon"},
                    "google/gemini-4-argon": {**argon, "id": "google/gemini-4-argon"},
                }
            },
        },
        {
            "google/gemini-4-neon": {"name": "Gemini 4 Neon", "release_date": "2026-11-18"},
            "google/gemini-4-argon": {"name": "Gemini 4 Argon", "release_date": "2026-11-18"},
        },
        corrections,
        fetched_at="2026-11-19T00:00:00Z",
    )


def _configure(monkeypatch, tmp_path, *, include_openrouter=True, owner_rows=None):
    corrections = directory.load_corrections()
    snapshot = _google_and_openrouter_snapshot(corrections)
    provider_cfg = {
        "google": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_key": "google-secret-key",
        }
    }
    if include_openrouter:
        provider_cfg["openrouter"] = {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "openrouter-secret-key",
        }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"auth": {"admin_keys": ["admin"]}, "providers": provider_cfg}, sort_keys=False)
    )
    info_path = tmp_path / "model-info.json"
    info_path.write_text(json.dumps({"llm": list(owner_rows or [])}))
    monkeypatch.setattr(providers, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(providers, "MODEL_INFO_PATH", info_path)
    monkeypatch.setattr(shipped, "_packaged", lambda: {})
    monkeypatch.setattr(
        shipped,
        "_directory",
        lambda config, ready, keep, config_path=None: directory.layer(
            config, ready=ready, keep=keep, snapshot=snapshot, corrections=corrections
        ),
    )
    providers.reload()


def test_is_google_credits_exhausted_distinguishes_credits_from_rate_limits():
    assert providers.is_google_credits_exhausted(402, "")
    assert providers.is_google_credits_exhausted(402, "Payment Required")
    assert providers.is_google_credits_exhausted(429, '{"error":{"message":"Your prepayment credits are depleted."}}')
    assert providers.is_google_credits_exhausted(
        429, "You exceeded your current quota, please check your plan and billing details."
    )
    assert providers.is_google_credits_exhausted(403, "Your prepayment credits are depleted")
    # Transient RPM/TPM 429 and unrelated auth/server errors must NOT trip credit backoff.
    assert not providers.is_google_credits_exhausted(
        429, "Resource has been exhausted (e.g. check quota). Quota exceeded for requests per minute."
    )
    assert not providers.is_google_credits_exhausted(403, "API key not valid. Please pass a valid API key.")
    assert not providers.is_google_credits_exhausted(503, "Service unavailable")


def test_google_and_openrouter_directory_rows_coexist_with_aliases_and_overrides(monkeypatch, tmp_path):
    owner_override = {
        "name": "gemini-4-neon",
        "quirks": ["openrouter_ai_studio_flex"],
        "zdr": False,
        "shipped_base": {"quirks": ["openrouter_zdr"], "zdr": True},
    }
    _configure(monkeypatch, tmp_path, owner_rows=[owner_override])
    models = providers._load_models()
    assert "gemini-4-neon-google" in models
    assert "gemini-4-neon" in models
    assert "gemini-4-neon-or" in models
    assert "gneon" in models
    assert "gemini-4-argon-google" in models
    assert "gemini-4-argon" in models
    assert "gemini4" in models

    # Bare names and their aliases prefer direct Google ahead of OpenRouter.
    assert providers.base_model_route("gemini-4-neon") == "gemini-4-neon-google"
    assert providers.base_model_route("gneon") == "gemini-4-neon-google"
    assert providers.base_model_route("gemini-4-argon") == "gemini-4-argon-google"
    assert providers.base_model_route("gemini4") == "gemini-4-argon-google"
    # Provider-pinned names stay pinned.
    assert providers.base_model_route("gemini-4-neon-or") is None
    assert providers.base_model_route("gemini-4-neon-google") is None

    # After Google credits deplete, bare names & aliases fall back to OpenRouter.
    providers.note_provider_credits_exhausted("google")
    assert providers.base_model_route("gemini-4-neon") is None
    assert providers.base_model_route("gneon") is None
    assert providers.base_model_route("gemini-4-argon") is None
    # Sparse owner override on OpenRouter gemini-4-neon is preserved.
    resolved = providers.resolve("gemini-4-neon")
    assert resolved is not None
    assert resolved.provider == "openrouter"
    assert "openrouter_ai_studio_flex" in resolved.quirks


def test_chat_completions_fails_over_from_google_to_openrouter_on_402_and_recovers(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setattr(upstream, "_RETRY_MAX", 1)
    calls: list[tuple[str, str]] = []
    google_depleted = {"value": True}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        host = request.url.host
        calls.append((host, body["model"]))
        if host == "generativelanguage.googleapis.com":
            if google_depleted["value"]:
                return httpx.Response(
                    402,
                    json={"error": {"message": "Your prepayment credits are depleted.", "status": "RESOURCE_EXHAUSTED"}},
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-google",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from google"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-or",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from openrouter"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=httpx.MockTransport(handler), **kw))
    client = TestClient(server.app)

    # First call: tries Google, gets 402, immediately retries on OpenRouter.
    r1 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200, r1.text
    assert r1.json()["choices"][0]["message"]["content"] == "from openrouter"
    assert calls == [
        ("generativelanguage.googleapis.com", "gemini-4-neon"),
        ("openrouter.ai", "google/gemini-4-neon"),
    ]

    # Second call (by alias gneon): skips Google during credit backoff, goes straight to OpenRouter.
    r2 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gneon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r2.status_code == 200, r2.text
    assert calls[-1] == ("openrouter.ai", "google/gemini-4-neon")
    assert len(calls) == 3

    # Pinned gemini-4-neon-google still hits Google and surfaces the 402 (never silently switches).
    r3 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon-google", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r3.status_code == 402
    assert calls[-1] == ("generativelanguage.googleapis.com", "gemini-4-neon")

    # Once credits are topped up and a direct Google call succeeds, bare names resume using Google.
    google_depleted["value"] = False
    r4 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon-google", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r4.status_code == 200
    assert not providers.provider_credits_exhausted("google")
    r5 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r5.status_code == 200
    assert r5.json()["choices"][0]["message"]["content"] == "from google"


def test_streaming_429_prepayment_depleted_fails_fast_without_retrying(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setattr(upstream, "_RETRY_429_ATTEMPTS", 6)
    sleeps: list[float] = []

    async def fake_sleep(delay, request=None):
        sleeps.append(delay)

    monkeypatch.setattr(upstream, "_sleep_or_disconnect", fake_sleep)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(
                429,
                json={"error": {"message": "Your prepayment credits are depleted.", "status": "RESOURCE_EXHAUSTED"}},
            )
        sse = (
            'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=httpx.MockTransport(handler), **kw))
    client = TestClient(server.app)

    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert res.status_code == 200, res.text
    assert "ok" in res.text
    assert calls == ["generativelanguage.googleapis.com", "openrouter.ai"]
    assert sleeps == []


def test_responses_and_messages_endpoints_fail_over_from_google_to_openrouter(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(402, json={"error": {"message": "Your prepayment credits are depleted."}})
        req_body = json.loads(request.content.decode())
        if req_body.get("stream"):
            sse = (
                'data: {"id":"chatcmpl-or","object":"chat.completion.chunk","model":"google/gemini-4-neon",'
                '"choices":[{"index":0,"delta":{"role":"assistant","content":"or reply"},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-or",
                "object": "chat.completion",
                "model": "google/gemini-4-neon",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "or reply"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=httpx.MockTransport(handler), **kw))
    client = TestClient(server.app)

    # /v1/responses fails over to OpenRouter
    r_resp = client.post(
        "/v1/responses",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "input": "hello", "stream": False},
    )
    assert r_resp.status_code == 200, r_resp.text
    assert calls == ["generativelanguage.googleapis.com", "openrouter.ai"]

    # Reset backoff and verify /v1/messages also fails over cleanly
    providers.clear_provider_credits_exhausted("google")
    calls.clear()
    r_msg = client.post(
        "/v1/messages",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "max_tokens": 64, "messages": [{"role": "user", "content": "hello"}]},
    )
    assert r_msg.status_code == 200, r_msg.text
    assert r_msg.json()["content"][0]["text"] == "or reply"
    assert calls == ["generativelanguage.googleapis.com", "openrouter.ai"]


def test_google_only_install_returns_402_instead_of_404_when_depleted(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, include_openrouter=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"message": "Your prepayment credits are depleted."}})

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=httpx.MockTransport(handler), **kw))
    client = TestClient(server.app)
    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 402
    assert "prepayment credits are depleted" in res.text.lower()


def test_transient_google_429_does_not_mark_credits_exhausted(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setattr(upstream, "_RETRY_429_ATTEMPTS", 2)
    monkeypatch.setattr(upstream, "_sleep_or_disconnect", lambda delay, request=None: _noop_sleep())
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "Quota exceeded for quota metric requests per minute."}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-google",
                "object": "chat.completion",
                "model": "gemini-4-neon",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "retried ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=httpx.MockTransport(handler), **kw))
    client = TestClient(server.app)

    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 200, res.text
    assert res.json()["choices"][0]["message"]["content"] == "retried ok"
    assert calls == ["generativelanguage.googleapis.com", "generativelanguage.googleapis.com"]
    assert not providers.provider_credits_exhausted("google")


async def _noop_sleep():
    return None


def test_canonical_model_listing_reflects_active_google_vs_openrouter_fallback(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    client = TestClient(server.app)

    def neon_row():
        res = client.get("/v1/models/canonical?include=display_name", headers=ADMIN)
        assert res.status_code == 200, res.text
        return next(item for item in res.json()["data"] if item["id"] == "gemini-4-neon")

    assert neon_row()["owned_by"] == "google"
    assert neon_row()["display_name"] == "Gemini 4 Neon (Google)"

    providers.note_provider_credits_exhausted("google")
    assert neon_row()["owned_by"] == "openrouter"
    assert neon_row()["display_name"] == "Gemini 4 Neon (OpenRouter)"
