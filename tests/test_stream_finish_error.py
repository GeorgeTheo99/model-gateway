"""Upstream finish_reason="error" handling in the OpenAI passthrough stream."""

import asyncio
import json
import logging
from types import SimpleNamespace

import httpx

import src.providers as providers_module
import src.responses as responses_module
import src.server as server_module
import src.translator as translator_module
import src.upstream as upstream_module

ERROR_CHUNK = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}'
ROLE_CHUNK = 'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}'
TEXT_CHUNK = 'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}'
REASONING_TEXT_CHUNK = 'data: {"choices":[{"index":0,"delta":{"reasoning_text":"hmm"},"finish_reason":null}]}'
REASONING_DETAILS_CHUNK = 'data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.text","text":"hmm"}]},"finish_reason":null}]}'
STOP_CHUNK = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}'


def _sse(*lines: str) -> bytes:
    return ("\n\n".join(lines) + "\n\ndata: [DONE]\n\n").encode()


def _run(monkeypatch, bodies: list[bytes], *, provider: str = "") -> tuple[str, int]:
    calls = {"n": 0}

    async def fake_send(client, endpoint, *, json, headers, provider="", request=None, exclude_providers=frozenset()):
        body = bodies[min(calls["n"], len(bodies) - 1)]
        calls["n"] += 1
        return httpx.Response(200, content=body)

    monkeypatch.setattr(server_module, "_retry_send_stream_with_model_fallback", fake_send)

    async def run():
        resp = await server_module._passthrough_stream(
            "http://up/chat/completions", {"model": "gemini", "stream": True}, {},
            provider=provider,
        )
        chunks = [c async for c in resp.body_iterator]
        return b"".join(c if isinstance(c, bytes) else c.encode() for c in chunks).decode()

    return asyncio.run(run()), calls["n"]


def _finish_reasons(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            for choice in json.loads(line[5:]).get("choices", []):
                if choice.get("finish_reason"):
                    out.append(choice["finish_reason"])
    return out


def test_retries_error_before_any_output(monkeypatch):
    text, sends = _run(monkeypatch, [_sse(ROLE_CHUNK, ERROR_CHUNK), _sse(ROLE_CHUNK, TEXT_CHUNK, STOP_CHUNK)])
    assert sends == 2
    assert _finish_reasons(text) == ["stop"]
    assert '"content":"hi"' in text
    assert text.count('"role":"assistant"') == 1


def test_passes_error_through_after_output(monkeypatch):
    text, sends = _run(monkeypatch, [_sse(TEXT_CHUNK, ERROR_CHUNK)])
    assert sends == 1
    assert _finish_reasons(text) == ["error"]


def test_passes_error_through_after_reasoning_text_or_details(monkeypatch):
    for chunk in (REASONING_TEXT_CHUNK, REASONING_DETAILS_CHUNK):
        text, sends = _run(monkeypatch, [_sse(chunk, ERROR_CHUNK)])
        assert sends == 1
        assert _finish_reasons(text) == ["error"]


def test_passes_error_through_when_retries_exhausted(monkeypatch):
    monkeypatch.setattr(server_module, "STREAM_FINISH_ERROR_RETRIES", 2)
    text, sends = _run(monkeypatch, [_sse(ERROR_CHUNK)])
    assert sends == 3
    assert _finish_reasons(text) == ["error"]


def test_normal_stream_unchanged(monkeypatch):
    body = _sse(ROLE_CHUNK, TEXT_CHUNK, STOP_CHUNK)
    text, sends = _run(monkeypatch, [body])
    assert sends == 1
    assert text.replace("\n", "") == body.decode().replace("\n", "")


def test_retries_rotate_to_next_healthy_pool_workspace(monkeypatch, caplog):
    """finish_reason=error before output should fail over to another healthy pool workspace."""
    sent_to: list[str] = []

    async def fake_send_stream(client, endpoint, *, json, headers, provider="", request=None, fast_failover=False):
        sent_to.append(provider)
        if len(sent_to) == 1:
            return httpx.Response(200, content=_sse(ROLE_CHUNK, ERROR_CHUNK))
        return httpx.Response(200, content=_sse(ROLE_CHUNK, TEXT_CHUNK, STOP_CHUNK))

    monkeypatch.setattr(upstream_module, "_retry_send_stream", fake_send_stream)
    monkeypatch.setattr(upstream_module, "is_tripped", lambda p: p == "ws-tripped")
    monkeypatch.setattr(providers_module, "pool_candidates", lambda model_key: ["ws-tripped", "ws-a", "ws-b"])

    def fake_resolve(model_key, provider_override=None):
        p = provider_override or "ws-a"
        return SimpleNamespace(
            provider=p,
            base_url=f"https://{p}.example/ai-gateway/mlflow/v1",
            api_key=f"tok-{p}",
            protocol="openai",
            api_style="",
            endpoint_suffix=None,
            provider_model_id="system.ai.gemini-4-carbon",
        )

    monkeypatch.setattr(providers_module, "resolve", fake_resolve)

    req = SimpleNamespace(
        state=SimpleNamespace(
            ledger_ctx={"provider": "ws-a", "provider_model_id": "system.ai.gemini-4-carbon"},
            pool_ctx=upstream_module.PoolContext(
                model_key="system.ai.gemini-4-carbon",
                provider="ws-a",
                base_url="https://ws-a.example/ai-gateway/mlflow/v1",
                api_key="tok-ws-a",
                protocol="openai",
                api_style="",
                provider_model_id="system.ai.gemini-4-carbon",
            ),
            disable_model_fallback=True,
        ),
        is_disconnected=lambda: asyncio.sleep(0, result=False),
    )

    async def run():
        resp = await server_module._passthrough_stream(
            "https://ws-a.example/ai-gateway/mlflow/v1/chat/completions",
            {"model": "system.ai.gemini-4-carbon", "stream": True},
            {"Authorization": "Bearer tok-ws-a"},
            provider="ws-a",
            request=req,
        )
        chunks = [c async for c in resp.body_iterator]
        return b"".join(c if isinstance(c, bytes) else c.encode() for c in chunks).decode()

    with caplog.at_level(logging.WARNING, logger="model-gateway"):
        text = asyncio.run(run())

    assert sent_to == ["ws-a", "ws-b"]
    assert _finish_reasons(text) == ["stop"]
    assert req.state.ledger_ctx["provider"] == "ws-b"
    assert any("finish_reason=error" in rec.message and "on ws-a" in rec.message for rec in caplog.records)


def test_signature_cache_warning_suppressed_when_disabled(caplog):
    anthropic_body = {
        "model": "claude-opus-4-6",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "toolu_no_sig_1", "name": "bash", "input": {"command": "ls"}},
                ],
            },
        ],
    }
    responses_body = {
        "model": "gpt-6-astra",
        "input": [
            {"type": "function_call", "call_id": "call_no_sig_1", "name": "bash", "arguments": "{}"},
        ],
    }
    with caplog.at_level(logging.WARNING, logger="model-gateway"):
        translator_module.anthropic_to_openai(anthropic_body, warn_missing_signatures=False)
        responses_module.responses_to_chat(responses_body, warn_missing_signatures=False)
    assert not [r for r in caplog.records if "NO cached thought_signature" in r.message]

    with caplog.at_level(logging.WARNING, logger="model-gateway"):
        translator_module.anthropic_to_openai(anthropic_body, warn_missing_signatures=True)
    assert any("NO cached thought_signature" in r.message for r in caplog.records)
