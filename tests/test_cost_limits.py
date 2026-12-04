"""Tests for per-provider cost limits (rolling, calendar, interval, lifetime) and fallbacks."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from src import cost_limits, directory, ledger, providers, server, shipped

ADMIN = {"Authorization": "Bearer admin"}
_RealAsyncClient = httpx.AsyncClient


def _record_spend(provider: str, cost_usd: float, *, ts: float | None = None, model: str = "gemini-4-neon-google"):
    ledger.init()
    with ledger._connect() as conn:
        ledger._ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO requests (
                id, ts, endpoint, method, model, provider, provider_model_id,
                status, latency_ms, is_stream, input_tokens, output_tokens,
                usage_reported, cost_usd, pricing_complete
            ) VALUES (hex(randomblob(8)), ?, '/v1/chat/completions', 'POST', ?, ?, ?, 200, 10, 0, 100, 50, 1, ?, 1)
            """,
            (ts if ts is not None else datetime.now().timestamp(), model, provider, model, cost_usd),
        )


def _snapshot(corrections):
    neon = {
        "id": "gemini-4-neon",
        "name": "Gemini 4 Neon",
        "reasoning": True,
        "tool_call": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high", "xhigh"]}],
        "modalities": {"input": ["text"], "output": ["text"]},
        "limit": {"context": 1048576, "output": 65536},
        "cost": {"input": 3.0, "output": 15.0},
        "canonical_model_id": "google/gemini-4-neon",
        "release_date": "2026-11-18",
    }
    return directory.build_snapshot(
        {
            "google": {"models": {"gemini-4-neon": neon}},
            "openrouter": {"models": {"google/gemini-4-neon": {**neon, "id": "google/gemini-4-neon"}}},
            "fireworks-ai": {"models": {"accounts/fireworks/models/gemini-4-neon": {**neon, "id": "accounts/fireworks/models/gemini-4-neon"}}},
        },
        {"google/gemini-4-neon": {"name": "Gemini 4 Neon", "release_date": "2026-11-18"}},
        corrections,
        fetched_at="2026-11-19T00:00:00Z",
    )


def _configure(monkeypatch, tmp_path, *, google_limits=None, openrouter_limits=None, include_openrouter=True, include_fireworks=False):
    corrections = directory.load_corrections()
    snapshot = _snapshot(corrections)
    provider_cfg: dict = {
        "google": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_key": "google-secret-key",
            **({"cost_limits": google_limits} if google_limits is not None else {}),
        }
    }
    if include_openrouter:
        provider_cfg["openrouter"] = {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "openrouter-secret-key",
            **({"cost_limits": openrouter_limits} if openrouter_limits is not None else {}),
        }
    if include_fireworks:
        provider_cfg["fireworks"] = {
            "base_url": "https://api.fireworks.ai/inference/v1",
            "api_key": "fireworks-secret-key",
        }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"auth": {"admin_keys": ["admin"]}, "providers": provider_cfg}, sort_keys=False)
    )
    info_path = tmp_path / "model-info.json"
    info_path.write_text(json.dumps({"llm": []}))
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


# ── Window boundary math & validation ────────────────────────────────────────


def test_window_bounds_rolling_calendar_interval_and_lifetime():
    tz = ZoneInfo("America/New_York")
    # Wednesday 2026-12-09 14:30:00 EST
    now = datetime(2026, 12, 9, 14, 30, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds({"window": "rolling_hours", "hours": 6, "limit_usd": 5}, now=now)
    assert start == pytest.approx(now - 6 * 3600)
    assert reset is None

    start, reset = cost_limits.window_bounds({"window": "rolling_days", "days": 7, "limit_usd": 20}, now=now)
    assert start == pytest.approx(now - 7 * 86400)
    assert reset is None

    start, reset = cost_limits.window_bounds({"window": "calendar_day", "timezone": "America/New_York", "limit_usd": 5}, now=now)
    assert start == datetime(2026, 12, 9, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 10, 0, 0, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds(
        {"window": "calendar_week", "week_start": "monday", "timezone": "America/New_York", "limit_usd": 15}, now=now
    )
    assert start == datetime(2026, 12, 7, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 14, 0, 0, 0, tzinfo=tz).timestamp()

    # Calendar month with reset_day=15 on Dec 9 -> started Nov 15, resets Dec 15
    start, reset = cost_limits.window_bounds(
        {"window": "calendar_month", "reset_day": 15, "timezone": "America/New_York", "limit_usd": 50}, now=now
    )
    assert start == datetime(2026, 11, 15, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 15, 0, 0, 0, tzinfo=tz).timestamp()

    # Calendar month with reset_day=31 in Feb 2026 (28 days) clamps cleanly
    feb_now = datetime(2026, 2, 20, 12, 0, 0, tzinfo=tz).timestamp()
    start, reset = cost_limits.window_bounds(
        {"window": "calendar_month", "reset_day": 31, "timezone": "America/New_York", "limit_usd": 50}, now=feb_now
    )
    assert start == datetime(2026, 1, 31, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 2, 28, 0, 0, 0, tzinfo=tz).timestamp()

    # 10-day repeating interval anchored at 2026-11-15 -> cycles: Nov 15..25, Nov 25..Dec 5, Dec 5..Dec 15
    start, reset = cost_limits.window_bounds(
        {"window": "interval", "interval_days": 10, "anchor_date": "2026-11-15", "timezone": "America/New_York", "limit_usd": 20},
        now=now,
    )
    assert start == datetime(2026, 12, 5, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 15, 0, 0, 0, tzinfo=tz).timestamp()

    # Lifetime with and without `since`
    start, reset = cost_limits.window_bounds({"window": "lifetime", "limit_usd": 85}, now=now)
    assert start is None and reset is None
    start, reset = cost_limits.window_bounds(
        {"window": "lifetime", "since": "2026-12-01", "timezone": "America/New_York", "limit_usd": 85}, now=now
    )
    assert start == datetime(2026, 12, 1, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset is None


def test_validation_rejects_bad_cost_limits():
    with pytest.raises(ValueError, match="non-empty list"):
        cost_limits.validate_provider_cost_limits("google", {"rules": []})
    with pytest.raises(ValueError, match="same provider"):
        cost_limits.validate_provider_cost_limits(
            "google", {"fallback_provider": "gemini", "rules": [{"window": "calendar_day", "limit_usd": 5}]}
        )
    with pytest.raises(ValueError, match="hours"):
        cost_limits.validate_provider_cost_limits("google", {"rules": [{"window": "rolling_hours", "limit_usd": 5}]})
    with pytest.raises(ValueError, match="anchor_date"):
        cost_limits.validate_provider_cost_limits(
            "google", {"rules": [{"window": "interval", "interval_days": 14, "limit_usd": 10}]}
        )
    with pytest.raises(ValueError, match="unknown timezone"):
        cost_limits.validate_provider_cost_limits(
            "google", {"rules": [{"window": "calendar_day", "timezone": "Mars/Phobos", "limit_usd": 5}]}
        )
    with pytest.raises(ValueError, match="positive number"):
        cost_limits.validate_provider_cost_limits("google", {"rules": [{"window": "calendar_day", "limit_usd": 0}]})


# ── Routing, fallbacks, blocking, and endpoints ──────────────────────────────


def test_provider_cost_limit_fallback_and_pinned_block(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        google_limits={
            "on_exceeded": "fallback",
            "rules": [
                {"label": "24h cap", "window": "rolling_hours", "hours": 24, "limit_usd": 5.0},
                {"label": "Monthly cap", "window": "calendar_month", "limit_usd": 20.0},
            ],
        },
    )
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        req_body = json.loads(request.content.decode())
        calls.append((request.url.host, req_body["model"]))
        if req_body.get("stream"):
            sse = (
                'data: {"id":"c1","object":"chat.completion.chunk","model":"' + req_body["model"] + '",'
                '"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": req_body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"from {request.url.host}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=httpx.MockTransport(handler), **kw))
    client = TestClient(server.app)

    # Under limit ($2 spent in rolling 24h): bare name routes to Google.
    _record_spend("google", 2.0)
    r1 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200
    assert calls[-1] == ("generativelanguage.googleapis.com", "gemini-4-neon")

    # Exceed rolling 24h limit ($2 + $3.50 = $5.50 >= $5.00): bare name & alias fall back to OpenRouter
    # across Chat Completions, Responses, and Messages.
    _record_spend("google", 3.5)
    for endpoint, payload in [
        ("/v1/chat/completions", {"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False}),
        ("/v1/chat/completions", {"model": "gneon", "messages": [{"role": "user", "content": "hi"}], "stream": False}),
        ("/v1/responses", {"model": "gemini-4-neon", "input": "hi", "stream": False}),
        ("/v1/messages", {"model": "gemini-4-neon", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}),
    ]:
        res = client.post(endpoint, headers=ADMIN, json=payload)
        assert res.status_code == 200, f"{endpoint} failed: {res.text}"
        assert calls[-1] == ("openrouter.ai", "google/gemini-4-neon")

    # /v1/models/canonical now labels gemini-4-neon as openrouter.
    canon = client.get("/v1/models/canonical?include=display_name", headers=ADMIN).json()["data"]
    neon = next(row for row in canon if row["id"] == "gemini-4-neon")
    assert neon["owned_by"] == "openrouter"

    # Pinned gemini-4-neon-google refuses with 429 provider_cost_limit_exceeded instead of silently switching.
    pinned = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon-google", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert pinned.status_code == 429
    assert pinned.headers["x-model-gateway-error-code"] == "provider_cost_limit_exceeded"
    assert "24h cap" in pinned.json()["error"]["message"]


def test_explicit_fallback_provider_overrides_default_ranking(monkeypatch, tmp_path):
    # Default ranking is google -> fireworks -> openrouter.
    # Setting fallback_provider: openrouter skips fireworks and goes straight to openrouter.
    _configure(
        monkeypatch,
        tmp_path,
        include_openrouter=True,
        include_fireworks=True,
        google_limits={
            "on_exceeded": "fallback",
            "fallback_provider": "openrouter",
            "rules": [{"window": "lifetime", "limit_usd": 1.0}],
        },
    )
    _record_spend("google", 1.25)
    assert providers.base_model_route("gemini-4-neon") is None  # OpenRouter's gemini-4-neon answers as named
    assert providers.resolve_base_model("gemini-4-neon") == "gemini-4-neon"


def test_on_exceeded_block_refuses_bare_name_instead_of_falling_back(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        google_limits={
            "on_exceeded": "block",
            "rules": [{"window": "calendar_day", "limit_usd": 1.0}],
        },
    )
    _record_spend("google", 1.50)
    client = TestClient(server.app)
    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 429
    assert res.headers["x-model-gateway-error-code"] == "provider_cost_limit_exceeded"
    assert int(res.headers["retry-after"]) >= 1


def test_all_providers_over_limit_returns_429_not_404_and_avoids_cycles(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        google_limits={
            "on_exceeded": "fallback",
            "fallback_provider": "openrouter",
            "rules": [{"window": "lifetime", "limit_usd": 1.0}],
        },
        openrouter_limits={
            "on_exceeded": "fallback",
            "fallback_provider": "google",
            "rules": [{"window": "lifetime", "limit_usd": 2.0}],
        },
    )
    _record_spend("google", 5.0)
    _record_spend("openrouter", 5.0)
    client = TestClient(server.app)
    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 429
    assert res.headers["x-model-gateway-error-code"] == "provider_cost_limit_exceeded"


def test_rolling_window_ignores_old_spend_outside_window(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        google_limits={
            "on_exceeded": "block",
            "rules": [{"window": "rolling_hours", "hours": 24, "limit_usd": 5.0}],
        },
    )
    # Spend from 48 hours ago should not count against a 24h rolling window.
    old_ts = datetime.now().timestamp() - 48 * 3600
    _record_spend("google", 10.0, ts=old_ts)
    status = cost_limits.evaluate_provider("google", providers._load_config())
    assert status.exceeded is False
    assert status.rules[0].spent_usd == 0.0


# ── Admin API ────────────────────────────────────────────────────────────────


def test_admin_api_get_put_delete_provider_cost_limits(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setenv("MODEL_GATEWAY_ADMIN_WRITES", "true")
    client = TestClient(server.app)

    # Initially null
    r0 = client.get("/admin/api/providers/google/cost-limits", headers=ADMIN)
    assert r0.status_code == 200
    assert r0.json() == {"provider": "google", "cost_limits": None}

    # Set limits via PUT
    _record_spend("google", 3.25)
    body = {
        "on_exceeded": "fallback",
        "fallback_provider": "openrouter",
        "rules": [
            {"label": "Daily rolling", "window": "rolling_hours", "hours": 24, "limit_usd": 5.0},
            {"label": "Billing cycle", "window": "interval", "interval_days": 30, "anchor_date": "2026-12-01", "limit_usd": 25.0},
        ],
    }
    r1 = client.put("/admin/api/providers/google/cost-limits", headers=ADMIN, json=body)
    assert r1.status_code == 200, r1.text
    payload = r1.json()
    assert payload["reloaded"] is True
    assert payload["cost_limits"]["exceeded"] is False
    assert payload["cost_limits"]["rules"][0]["spent_usd"] == pytest.approx(3.25)
    assert payload["cost_limits"]["rules"][0]["remaining_usd"] == pytest.approx(1.75)

    # GET /admin/api/providers surfaces live cost_limits status
    provs = {p["id"]: p for p in client.get("/admin/api/providers", headers=ADMIN).json()["providers"]}
    assert provs["google"]["cost_limits"]["on_exceeded"] == "fallback"
    assert provs["openrouter"]["cost_limits"] is None

    # Invalid rule rejected with 400
    bad = client.put(
        "/admin/api/providers/google/cost-limits",
        headers=ADMIN,
        json={"rules": [{"window": "rolling_hours", "limit_usd": -1}]},
    )
    assert bad.status_code == 400

    # DELETE clears limits
    r2 = client.delete("/admin/api/providers/google/cost-limits", headers=ADMIN)
    assert r2.status_code == 200
    assert r2.json()["cost_limits"] is None
    assert client.get("/admin/api/providers/google/cost-limits", headers=ADMIN).json()["cost_limits"] is None
