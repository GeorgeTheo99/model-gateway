"""Video input is a capability of the serving route, not a model name or image flag."""
import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from src import providers, server

client = TestClient(server.app)
URI = "data:video/mp4;base64,AAECAw=="
VIDEO = {"type": "video_url", "video_url": {"url": URI}}


def _chat(*, provider=None):
    body = {"model": "demo", "messages": [{"role": "user", "content": [VIDEO]}]}
    if provider:
        body["model_gateway"] = {"video_provider": provider}
    return body


def _route(monkeypatch, provider, kind):
    info = providers.ProviderInfo(
        provider=provider, base_url="https://provider.invalid/v1", api_key="", provider_model_id="demo-upstream",
        quirks=frozenset({"openrouter_zdr"}) if provider == "openrouter" else frozenset(),
        vision=True, video_input=kind,
    )
    monkeypatch.setattr(server, "resolve", lambda model: info)
    monkeypatch.setattr(server, "base_model_route", lambda *args, **kwargs: "demo-route")


def test_discovery_is_opt_in_and_follows_the_serving_route(monkeypatch):
    monkeypatch.setattr(server, "effective_model_inventory", lambda: [
        {"name": "demo", "provider": "openai", "video_input": "video_read", "available": True, "zdr": True},
        {"name": "demo-plan", "provider": "chatgpt", "vision": True, "available": True},
        {"name": "movie", "provider": "openrouter", "video_input": "video_url", "available": True},
    ])
    monkeypatch.setattr(providers, "base_model_route", lambda name, **kw: "demo-plan" if name == "demo" else None)
    plain = client.get("/v1/models/canonical").json()["data"]
    assert not any("video_input" in row for row in plain)
    rich = client.get("/v1/models/canonical?include=video_input,zero_data_retention").json()["data"]
    assert rich[0]["zero_data_retention"] is False
    assert [(row["owned_by"], row["video_input"]) for row in rich] == [
        ("chatgpt", ""), ("chatgpt", ""), ("openrouter", "video_url"),
    ]


@pytest.mark.parametrize("provider", ["google", "openrouter", "moonshot"])
@pytest.mark.parametrize("stream", [False, True])
def test_inline_video_is_preserved_in_the_provider_wire_format(monkeypatch, provider, stream):
    _route(monkeypatch, provider, "video_url")

    async def capture(endpoint, body, headers, **kwargs):
        state = kwargs["request"].state
        assert state.disable_model_fallback and not state.pool_ctx
        assert "model_gateway" not in body
        if provider == "openrouter":
            assert body["provider"] == {"zdr": True, "allow_fallbacks": False}
        return JSONResponse(body["messages"][0]["content"][0])

    monkeypatch.setattr(server, "_passthrough_stream" if stream else "_passthrough_sync", capture)
    reply = client.post("/v1/chat/completions", json={**_chat(provider=provider), "stream": stream})
    assert reply.status_code == 200
    expected = {"type": "image_url", "image_url": {"url": URI}} if provider == "google" else VIDEO
    assert reply.json() == expected


@pytest.mark.parametrize("provider", ["google", "openrouter", "moonshot"])
@pytest.mark.parametrize("value", [None, {}, {"url": "https://example.org/clip.mp4"}, {"url": "data:video/mp4;base64,!?"}])
def test_reject_invalid_inline_video(monkeypatch, provider, value):
    _route(monkeypatch, provider, "video_url")
    body = _chat()
    body["messages"][0]["content"] = [{"type": "video_url", "video_url": value}]
    assert client.post("/v1/chat/completions", json=body).status_code == 400


def test_video_fails_closed_for_unverified_routes_and_alternate_representations(monkeypatch):
    monkeypatch.setattr(server, "_forward_imported_if_known", lambda *args: pytest.fail("forwarded to peer"))
    monkeypatch.setattr(server, "_resolve_for", lambda *args: None)
    body = _chat()
    body["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": URI}}]
    assert client.post("/v1/chat/completions", json=body).status_code == 404
    reference = {"type": "input_video_reference", "file_id": "file"}
    assert client.post("/v1/responses", json={"model": "demo", "input": [
        {"role": "user", "content": [reference]},
    ]}).status_code == 404


def test_a_frame_only_review_also_honors_the_provider_pin(monkeypatch):
    _route(monkeypatch, "openrouter", "")
    body = _chat(provider="google")
    body["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAECAw=="}}]
    assert client.post("/v1/chat/completions", json=body).status_code == 409
    body["model_gateway"]["video_provider"] = "openrouter"

    async def capture(endpoint, body, headers, **kwargs):
        assert kwargs["request"].state.disable_model_fallback
        assert not kwargs["request"].state.pool_ctx
        assert body["provider"] == {"zdr": True, "allow_fallbacks": False}
        assert "model_gateway" not in body
        return JSONResponse({"ok": True})

    monkeypatch.setattr(server, "_passthrough_sync", capture)
    response = client.post("/v1/chat/completions", json=body)
    assert response.json() == {"ok": True}


def test_private_video_disables_router_fallbacks(monkeypatch):
    _route(monkeypatch, "openrouter", "video_url")
    assert client.post("/v1/chat/completions", json={**_chat(), "models": ["other"]}).status_code == 400
    assert not server.catalog.video_input({"video_input": "video_url", "vision": False}, "google")


def test_provider_error_cannot_put_inline_media_in_the_ledger():
    assert "inline media omitted" in server._sse_error_from_line('data: {"error":{"message":"' + URI + '"}}')


def test_no_silent_drop_or_cross_provider_retry(monkeypatch):
    _route(monkeypatch, "anthropic", "")
    assert client.post("/v1/chat/completions", json=_chat()).status_code == 400
    _route(monkeypatch, "google", "video_url")
    assert client.post("/v1/chat/completions", json=_chat(provider="openrouter")).status_code == 409
    calls = []

    async def refused(*args, **kwargs):
        calls.append(1)
        return JSONResponse({"error": "credits"}, status_code=402)

    monkeypatch.setattr(server, "_passthrough_sync", refused)
    monkeypatch.setattr(server, "_retry_after_base_route_exhausted", lambda *a, **k: pytest.fail("retried"))
    assert client.post("/v1/chat/completions", json=_chat()).status_code == 402
    assert calls == [1]


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_client_reads_keep_native_responses_and_provider_policy(monkeypatch, provider):
    _route(monkeypatch, provider, "video_read")
    payload = {
        "model": "demo", "store": False,
        "tools": [{"type": "video_read", "execution": "client"}],
        "input": [{"role": "user", "content": [
            {"type": "input_video_reference", "execution": "client", "video_id": "clip"},
        ]}],
    }

    async def capture(endpoint, body, headers, is_stream, **kwargs):
        assert endpoint.endswith("/responses")
        assert body["tools"] == payload["tools"] and body["input"] == payload["input"]
        assert body["store"] is False
        if provider == "openrouter":
            assert body["provider"] == {"zdr": True, "allow_fallbacks": False}
        return JSONResponse({"ok": True})

    monkeypatch.setattr(server, "_handle_openai_responses_passthrough", capture)
    assert client.post("/v1/responses", json=payload).json() == {"ok": True}
    _route(monkeypatch, "chatgpt", "")
    monkeypatch.setattr(server, "_provider_permitted", lambda *args: True)  # even with plan access
    assert client.post("/v1/responses", json=payload).status_code == 400
