"""Tests for unified cost-limit policies (provider, source, source+provider, global) and fallbacks."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from src import cost_limits, directory, ledger, providers, server, shipped

ADMIN = {"Authorization": "Bearer admin"}
PI = {"Authorization": "Bearer pi-key"}
MYAI = {"Authorization": "Bearer myai-key"}
MYAI_STAGING = {"Authorization": "Bearer myai-staging-key"}
DESSECKER = {"Authorization": "Bearer dessecker-key"}
_RealAsyncClient = httpx.AsyncClient


def _record_spend(
    provider: str,
    cost_usd: float,
    *,
    ts: float | None = None,
    model: str = "gemini-4-neon-google",
    caller_source: str | None = "admin",
    caller_credential: str | None = None,
):
    ledger.init()
    with ledger._connect() as conn:
        ledger._ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO requests (
                id, ts, endpoint, method, model, provider, provider_model_id,
                status, latency_ms, is_stream, input_tokens, output_tokens,
                usage_reported, cost_usd, pricing_complete, caller_source, caller_credential
            ) VALUES (hex(randomblob(8)), ?, '/v1/chat/completions', 'POST', ?, ?, ?, 200, 10, 0, 100, 50, 1, ?, 1, ?, ?)
            """,
            (
                ts if ts is not None else datetime.now().timestamp(),
                model,
                provider,
                model,
                cost_usd,
                caller_source,
                caller_credential,
            ),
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
            "fireworks-ai": {
                "models": {"accounts/fireworks/models/gemini-4-neon": {**neon, "id": "accounts/fireworks/models/gemini-4-neon"}}
            },
        },
        {"google/gemini-4-neon": {"name": "Gemini 4 Neon", "release_date": "2026-11-18"}},
        corrections,
        fetched_at="2026-11-19T00:00:00Z",
    )


def _configure(
    monkeypatch,
    tmp_path,
    *,
    policies=None,
    google_inline_limits=None,
    include_openrouter=True,
    include_fireworks=False,
    include_local=False,
):
    corrections = directory.load_corrections()
    snapshot = _snapshot(corrections)
    provider_cfg: dict = {
        "google": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_key": "google-secret-key",
            **({"cost_limits": google_inline_limits} if google_inline_limits is not None else {}),
        }
    }
    if include_openrouter:
        provider_cfg["openrouter"] = {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "openrouter-secret-key",
        }
    if include_fireworks:
        provider_cfg["fireworks"] = {
            "base_url": "https://api.fireworks.ai/inference/v1",
            "api_key": "fireworks-secret-key",
        }
    cfg: dict = {
        "auth": {
            "admin_keys": ["admin"],
            "consumer_credentials": [
                {"id": "pi-runtime", "consumer": "pi", "key": "pi-key", "namespaces": ["pi"], "permissions": ["profiles:invoke"], "allow_direct_models": True},
                {"id": "myai-runtime", "consumer": "myai", "key": "myai-key", "namespaces": ["myai"], "permissions": ["profiles:invoke"], "allow_direct_models": True},
                {"id": "myai-staging", "consumer": "myai", "key": "myai-staging-key", "namespaces": ["myai"], "permissions": ["profiles:invoke"], "allow_direct_models": True},
                {"id": "dessecker-runtime", "consumer": "dessecker", "key": "dessecker-key", "namespaces": ["myai"], "permissions": ["profiles:invoke"], "allow_direct_models": True},
            ],
        },
        "providers": provider_cfg,
    }
    if policies is not None:
        cfg["cost_limits"] = policies
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    llm_rows = []
    if include_local:
        llm_rows.append(
            {
                "name": "local-tiny",
                "provider": "omlx",
                "provider_model_id": "local-tiny",
                "omlx_id": "local-tiny",
                "context": 8192,
                "max_output_tokens": 1024,
            }
        )
    info_path = tmp_path / "model-info.json"
    info_path.write_text(json.dumps({"llm": llm_rows}))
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


def _mock_transport(calls: list[tuple[str, str]]):
    def handler(request: httpx.Request) -> httpx.Response:
        req_body = json.loads(request.content.decode())
        calls.append((request.url.host, req_body["model"]))
        if req_body.get("stream"):
            sse = (
                'data: {"id":"c1","object":"chat.completion.chunk","model":"' + req_body["model"] + '",'
                '"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":100000,"completion_tokens":100000,"total_tokens":200000}}\n\n'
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
                # 100k input @ $3/M ($0.30) + 100k output @ $15/M ($1.50) = $1.80
                "usage": {"prompt_tokens": 100000, "completion_tokens": 100000, "total_tokens": 200000},
            },
        )

    return httpx.MockTransport(handler)


# ── Window boundary math & validation ────────────────────────────────────────


def test_window_bounds_rolling_calendar_interval_and_lifetime():
    tz = ZoneInfo("America/New_York")
    now = datetime(2026, 12, 9, 14, 30, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds({"window": "rolling_hours", "hours": 6, "limit_usd": 5}, now=now)
    assert start == pytest.approx(now - 6 * 3600) and reset is None

    start, reset = cost_limits.window_bounds({"window": "rolling_days", "days": 7, "limit_usd": 20}, now=now)
    assert start == pytest.approx(now - 7 * 86400) and reset is None

    start, reset = cost_limits.window_bounds({"window": "calendar_day", "timezone": "America/New_York", "limit_usd": 5}, now=now)
    assert start == datetime(2026, 12, 9, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 10, 0, 0, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds(
        {"window": "calendar_week", "week_start": "monday", "timezone": "America/New_York", "limit_usd": 15}, now=now
    )
    assert start == datetime(2026, 12, 7, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 14, 0, 0, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds(
        {"window": "calendar_month", "reset_day": 15, "timezone": "America/New_York", "limit_usd": 50}, now=now
    )
    assert start == datetime(2026, 11, 15, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 15, 0, 0, 0, tzinfo=tz).timestamp()

    feb_now = datetime(2026, 2, 20, 12, 0, 0, tzinfo=tz).timestamp()
    start, reset = cost_limits.window_bounds(
        {"window": "calendar_month", "reset_day": 31, "timezone": "America/New_York", "limit_usd": 50}, now=feb_now
    )
    assert start == datetime(2026, 1, 31, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 2, 28, 0, 0, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds(
        {"window": "interval", "interval_days": 10, "anchor_date": "2026-11-15", "timezone": "America/New_York", "limit_usd": 20},
        now=now,
    )
    assert start == datetime(2026, 12, 5, 0, 0, 0, tzinfo=tz).timestamp()
    assert reset == datetime(2026, 12, 15, 0, 0, 0, tzinfo=tz).timestamp()

    start, reset = cost_limits.window_bounds({"window": "lifetime", "limit_usd": 85}, now=now)
    assert start is None and reset is None
    start, reset = cost_limits.window_bounds(
        {"window": "lifetime", "since": "2026-12-01", "timezone": "America/New_York", "limit_usd": 85}, now=now
    )
    assert start == datetime(2026, 12, 1, 0, 0, 0, tzinfo=tz).timestamp() and reset is None


def test_validation_rejects_invalid_policies():
    with pytest.raises(ValueError, match="non-empty list"):
        cost_limits.validate_policy({"id": "bad", "provider": "google", "rules": []})
    with pytest.raises(ValueError, match="same provider"):
        cost_limits.validate_policy(
            {"id": "bad", "provider": "google", "fallback_provider": "gemini", "rules": [{"window": "calendar_day", "limit_usd": 5}]}
        )
    with pytest.raises(ValueError, match="requires a single provider scope"):
        cost_limits.validate_policy(
            {"id": "bad", "source": "pi", "on_exceeded": "fallback", "rules": [{"window": "calendar_day", "limit_usd": 5}]}
        )
    with pytest.raises(ValueError, match="invalid source"):
        cost_limits.validate_policy({"id": "bad", "source": "bad source!", "rules": [{"window": "calendar_day", "limit_usd": 5}]})
    with pytest.raises(ValueError, match="hours"):
        cost_limits.validate_policy({"id": "bad", "provider": "google", "rules": [{"window": "rolling_hours", "limit_usd": 5}]})
    with pytest.raises(ValueError, match="anchor_date"):
        cost_limits.validate_policy(
            {"id": "bad", "provider": "google", "rules": [{"window": "interval", "interval_days": 14, "limit_usd": 10}]}
        )
    with pytest.raises(ValueError, match="unknown timezone"):
        cost_limits.validate_policy(
            {"id": "bad", "provider": "google", "rules": [{"window": "calendar_day", "timezone": "Mars/Phobos", "limit_usd": 5}]}
        )
    with pytest.raises(ValueError, match="positive number"):
        cost_limits.validate_policy({"id": "bad", "provider": "google", "rules": [{"window": "calendar_day", "limit_usd": 0}]})


# ── Per-provider fallback & block ────────────────────────────────────────────


def test_provider_policy_fallback_across_endpoints_and_pinned_block(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {
                "id": "google-caps",
                "provider": "google",
                "on_exceeded": "fallback",
                "rules": [
                    {"label": "24h cap", "window": "rolling_hours", "hours": 24, "limit_usd": 5.0},
                    {"label": "Monthly cap", "window": "calendar_month", "limit_usd": 20.0},
                ],
            }
        ],
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=_mock_transport(calls), **kw))
    client = TestClient(server.app)

    _record_spend("google", 2.0)
    r1 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200
    assert calls[-1] == ("generativelanguage.googleapis.com", "gemini-4-neon")

    # After r1 ($1.80 recorded) + $2.00 + $2.00 = $5.80 >= $5.00 -> bare & alias fall back to OpenRouter.
    _record_spend("google", 2.0)
    for endpoint, payload in [
        ("/v1/chat/completions", {"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False}),
        ("/v1/chat/completions", {"model": "gneon", "messages": [{"role": "user", "content": "hi"}], "stream": False}),
        ("/v1/responses", {"model": "gemini-4-neon", "input": "hi", "stream": False}),
        ("/v1/messages", {"model": "gemini-4-neon", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}),
    ]:
        res = client.post(endpoint, headers=ADMIN, json=payload)
        assert res.status_code == 200, f"{endpoint} failed: {res.text}"
        assert calls[-1] == ("openrouter.ai", "google/gemini-4-neon")

    canon = client.get("/v1/models/canonical?include=display_name", headers=ADMIN).json()["data"]
    assert next(row for row in canon if row["id"] == "gemini-4-neon")["owned_by"] == "openrouter"

    pinned = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon-google", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert pinned.status_code == 429
    assert pinned.headers["x-model-gateway-error-code"] == "cost_limit_exceeded"
    assert "google-caps" in pinned.json()["error"]["message"]


def test_legacy_inline_provider_cost_limits_still_work(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        google_inline_limits={
            "on_exceeded": "block",
            "rules": [{"window": "calendar_day", "limit_usd": 1.0}],
        },
    )
    _record_spend("google", 1.5)
    client = TestClient(server.app)
    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 429
    assert res.headers["x-model-gateway-error-code"] == "cost_limit_exceeded"
    assert int(res.headers["retry-after"]) >= 1


def test_explicit_fallback_provider_and_cycle_protection(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        include_openrouter=True,
        include_fireworks=True,
        policies=[
            {
                "id": "g-to-or",
                "provider": "google",
                "on_exceeded": "fallback",
                "fallback_provider": "openrouter",
                "rules": [{"window": "lifetime", "limit_usd": 1.0}],
            }
        ],
    )
    _record_spend("google", 1.5)
    # Skips fireworks (which ranks ahead of openrouter) because fallback_provider is openrouter.
    assert providers.resolve_base_model("gemini-4-neon") == "gemini-4-neon"

    # Now add a mutual fallback cycle where both google and openrouter are over limit -> returns 429, no infinite loop.
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {"id": "g-to-or", "provider": "google", "on_exceeded": "fallback", "fallback_provider": "openrouter", "rules": [{"window": "lifetime", "limit_usd": 1.0}]},
            {"id": "or-to-g", "provider": "openrouter", "on_exceeded": "fallback", "fallback_provider": "google", "rules": [{"window": "lifetime", "limit_usd": 1.0}]},
        ],
    )
    _record_spend("google", 2.0)
    _record_spend("openrouter", 2.0)
    client = TestClient(server.app)
    res = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 429
    assert res.headers["x-model-gateway-error-code"] == "cost_limit_exceeded"


# ── Per-source, per-credential, per-(source, provider), and global caps ──────


def test_per_source_provider_fallback_isolates_callers_and_records_real_spend(monkeypatch, tmp_path):
    """When pi exceeds its (pi, google) limit, pi falls back to OpenRouter while myai still uses Google."""
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {
                "id": "pi-google-daily",
                "source": "pi",
                "provider": "google",
                "on_exceeded": "fallback",
                "fallback_provider": "openrouter",
                "rules": [{"window": "rolling_hours", "hours": 24, "limit_usd": 1.5}],
            }
        ],
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=_mock_transport(calls), **kw))
    client = TestClient(server.app)

    # First pi request uses Google and records $1.80 in ledger.db under caller_source='pi', caller_credential='pi-runtime'.
    r1 = client.post(
        "/v1/chat/completions",
        headers=PI,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200, r1.text
    assert calls[-1] == ("generativelanguage.googleapis.com", "gemini-4-neon")

    # Second pi request sees $1.80 >= $1.50 and automatically falls back to OpenRouter!
    r2 = client.post(
        "/v1/chat/completions",
        headers=PI,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r2.status_code == 200, r2.text
    assert calls[-1] == ("openrouter.ai", "google/gemini-4-neon")

    # Meanwhile myai is unaffected and still routes to Google!
    r3 = client.post(
        "/v1/chat/completions",
        headers=MYAI,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r3.status_code == 200, r3.text
    assert calls[-1] == ("generativelanguage.googleapis.com", "gemini-4-neon")

    # /v1/models/canonical reflects each caller's active route!
    pi_canon = next(r for r in client.get("/v1/models/canonical", headers=PI).json()["data"] if r["id"] == "gemini-4-neon")
    myai_canon = next(r for r in client.get("/v1/models/canonical", headers=MYAI).json()["data"] if r["id"] == "gemini-4-neon")
    assert pi_canon["owned_by"] == "openrouter"
    assert myai_canon["owned_by"] == "google"


def test_per_source_and_per_credential_block_caps(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {
                "id": "dessecker-monthly",
                "source": "dessecker",
                "on_exceeded": "block",
                "rules": [{"window": "calendar_month", "limit_usd": 10.0}],
            },
            {
                "id": "myai-staging-cap",
                "source": "credential:myai-staging",
                "on_exceeded": "block",
                "rules": [{"window": "lifetime", "limit_usd": 2.0}],
            },
        ],
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=_mock_transport(calls), **kw))
    client = TestClient(server.app)

    _record_spend("openrouter", 12.0, caller_source="dessecker", caller_credential="dessecker-runtime")
    _record_spend("google", 3.0, caller_source="myai", caller_credential="myai-staging")

    # dessecker is blocked across all providers (google AND openrouter).
    d_res = client.post(
        "/v1/chat/completions",
        headers=DESSECKER,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert d_res.status_code == 429
    assert "dessecker-monthly" in d_res.json()["error"]["message"]

    # myai-staging credential is blocked, while myai-runtime (same consumer!) still succeeds.
    st_res = client.post(
        "/v1/chat/completions",
        headers=MYAI_STAGING,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert st_res.status_code == 429
    assert "myai-staging-cap" in st_res.json()["error"]["message"]

    ok_res = client.post(
        "/v1/chat/completions",
        headers=MYAI,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert ok_res.status_code == 200


def test_global_cap_blocks_cloud_but_allows_free_local_omlx(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        include_local=True,
        policies=[
            {
                "id": "global-monthly",
                "on_exceeded": "block",
                "rules": [{"window": "calendar_month", "limit_usd": 5.0}],
            }
        ],
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=_mock_transport(calls), **kw))
    client = TestClient(server.app)

    _record_spend("google", 3.0, caller_source="pi")
    _record_spend("openrouter", 3.0, caller_source="myai")

    cloud = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert cloud.status_code == 429
    assert "global-monthly" in cloud.json()["error"]["message"]

    local = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "local-tiny", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert local.status_code == 200, local.text


def test_block_policy_overrides_fallback_policy_on_same_provider(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {"id": "google-fb", "provider": "google", "on_exceeded": "fallback", "rules": [{"window": "lifetime", "limit_usd": 1.0}]},
            {"id": "pi-google-hard", "source": "pi", "provider": "google", "on_exceeded": "block", "rules": [{"window": "lifetime", "limit_usd": 1.0}]},
        ],
    )
    _record_spend("google", 2.0, caller_source="pi", caller_credential="pi-runtime")
    client = TestClient(server.app)
    res = client.post(
        "/v1/chat/completions",
        headers=PI,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert res.status_code == 429
    assert "pi-google-hard" in res.json()["error"]["message"]


def test_rolling_window_ignores_old_spend(monkeypatch, tmp_path):
    _configure(
        monkeypatch,
        tmp_path,
        policies=[{"id": "g-24h", "provider": "google", "on_exceeded": "block", "rules": [{"window": "rolling_hours", "hours": 24, "limit_usd": 5.0}]}],
    )
    _record_spend("google", 10.0, ts=datetime.now().timestamp() - 48 * 3600)
    assert cost_limits.evaluate_for_execution("google", providers._load_config()) is None


# ── Unified Admin API (/admin/api/cost-limits) ───────────────────────────────


def test_admin_api_cost_limits_crud_and_filters(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setenv("MODEL_GATEWAY_ADMIN_WRITES", "true")
    client = TestClient(server.app)

    assert client.get("/admin/api/cost-limits", headers=ADMIN).json() == {"cost_limits": []}

    _record_spend("google", 3.25, caller_source="pi", caller_credential="pi-runtime")
    _record_spend("openrouter", 4.0, caller_source="dessecker", caller_credential="dessecker-runtime")

    # PUT per-(source, provider) policy
    r1 = client.put(
        "/admin/api/cost-limits/pi-google",
        headers=ADMIN,
        json={
            "source": "pi",
            "provider": "google",
            "on_exceeded": "fallback",
            "fallback_provider": "openrouter",
            "rules": [
                {"label": "Daily rolling", "window": "rolling_hours", "hours": 24, "limit_usd": 5.0},
                {"label": "30-day cycle", "window": "interval", "interval_days": 30, "anchor_date": "2026-12-01", "limit_usd": 25.0},
            ],
        },
    )
    assert r1.status_code == 200, r1.text
    p1 = r1.json()["cost_limit"]
    assert p1["id"] == "pi-google"
    assert p1["source"] == "pi" and p1["provider"] == "google"
    assert p1["rules"][0]["spent_usd"] == pytest.approx(3.25)
    assert p1["rules"][0]["remaining_usd"] == pytest.approx(1.75)

    # PUT per-source policy (no provider)
    r2 = client.put(
        "/admin/api/cost-limits/dessecker-cap",
        headers=ADMIN,
        json={
            "source": "dessecker",
            "rules": [{"window": "calendar_month", "limit_usd": 10.0}],
        },
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["cost_limit"]["on_exceeded"] == "block"
    assert r2.json()["cost_limit"]["rules"][0]["spent_usd"] == pytest.approx(4.0)

    # List all + filter by provider / source
    all_rows = client.get("/admin/api/cost-limits", headers=ADMIN).json()["cost_limits"]
    assert {row["id"] for row in all_rows} == {"pi-google", "dessecker-cap"}
    by_prov = client.get("/admin/api/cost-limits?provider=google", headers=ADMIN).json()["cost_limits"]
    assert [row["id"] for row in by_prov] == ["pi-google"]
    by_src = client.get("/admin/api/cost-limits?source=dessecker", headers=ADMIN).json()["cost_limits"]
    assert [row["id"] for row in by_src] == ["dessecker-cap"]

    # GET single policy & 404 for unknown
    assert client.get("/admin/api/cost-limits/pi-google", headers=ADMIN).status_code == 200
    assert client.get("/admin/api/cost-limits/nope", headers=ADMIN).status_code == 404

    # GET /admin/api/providers includes google's policies summary
    provs = {p["id"]: p for p in client.get("/admin/api/providers", headers=ADMIN).json()["providers"]}
    assert [p["id"] for p in provs["google"]["cost_limits"]] == ["pi-google"]
    assert provs["openrouter"]["cost_limits"] is None

    # Invalid payload returns 400
    assert client.put(
        "/admin/api/cost-limits/bad",
        headers=ADMIN,
        json={"source": "pi", "on_exceeded": "fallback", "rules": [{"window": "calendar_day", "limit_usd": 5}]},
    ).status_code == 400

    # DELETE removes policy
    d1 = client.delete("/admin/api/cost-limits/pi-google", headers=ADMIN)
    assert d1.status_code == 200 and d1.json()["deleted"] == "pi-google"
    assert client.delete("/admin/api/cost-limits/pi-google", headers=ADMIN).status_code == 404


# ── Account groups, soft alerts, and CloudEvents publishing ──────────────────


def test_account_groups_separate_personal_vs_gtlabs_and_soft_alert_deduplicates(monkeypatch, tmp_path):
    from src import alerts

    corrections = directory.load_corrections()
    snapshot = _snapshot(corrections)
    cfg_path = tmp_path / "config.yaml"
    cfg = {
        "auth": {"admin_keys": ["admin"]},
        "providers": {
            "google": {
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "api_key": "google-secret-key",
                "account": "personal",
            },
            "openrouter": {
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "openrouter-secret-key",
                "account": "personal",
            },
            "fireworks": {
                "base_url": "https://api.fireworks.ai/inference/v1",
                "api_key": "fireworks-secret-key",
                "account": "gtlabs",
            },
        },
        "alerts": {
            "macos_notification": True,
            "webhooks": [{"id": "pi-jobs-hook", "url": "http://127.0.0.1:8790/api/hooks/7"}],
        },
        "cost_limits": [
            {
                "id": "personal-soft-200",
                "account": "personal",
                "on_exceeded": "alert",
                "rules": [{"window": "calendar_month", "limit_usd": 200.0}],
            },
            {
                "id": "personal-hard-500",
                "account": "personal",
                "on_exceeded": "block",
                "rules": [{"window": "calendar_month", "limit_usd": 500.0}],
            },
            {
                "id": "gtlabs-hard-100",
                "account": "gtlabs",
                "on_exceeded": "block",
                "rules": [{"window": "calendar_month", "limit_usd": 100.0}],
            },
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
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

    webhook_deliveries: list[tuple[str, dict, dict]] = []
    macos_deliveries: list[tuple[str, str]] = []

    def fake_post(url, *, content, headers, timeout):
        webhook_deliveries.append((url, json.loads(content.decode()), dict(headers)))
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(alerts.httpx, "post", fake_post)
    monkeypatch.setattr(alerts, "_send_macos_notification", lambda title, msg: macos_deliveries.append((title, msg)) or None)

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=_mock_transport(calls), **kw))
    # Run sink dispatch synchronously in tests so assertions are deterministic.
    orig_emit = alerts.emit_cost_limit_alert
    monkeypatch.setattr(
        alerts,
        "emit_cost_limit_alert",
        lambda policy_eval, config, **kw: orig_emit(policy_eval, config, **{**kw, "async_dispatch": False}),
    )

    client = TestClient(server.app)

    # Spend $199 on personal (google + openrouter): crossing $200 via a real $1.80 request triggers soft alert
    # ONCE without blocking!
    _record_spend("google", 100.0)
    _record_spend("openrouter", 99.0)
    r1 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200, r1.text
    assert len(webhook_deliveries) == 1
    url, ce, hdrs = webhook_deliveries[0]
    assert url == "http://127.0.0.1:8790/api/hooks/7"
    assert ce["specversion"] == "1.0"
    assert ce["type"] == "com.model-gateway.cost_limit.exceeded"
    assert ce["subject"] == "personal-soft-200"
    assert ce["data"]["action"] == "alert"
    assert ce["data"]["account"] == "personal"
    assert hdrs["Content-Type"].startswith("application/cloudevents+json")
    assert hdrs["ce-type"] == "com.model-gateway.cost_limit.exceeded"
    assert len(macos_deliveries) == 1

    # Second request still succeeds AND does not duplicate the soft alert in the same billing month!
    r2 = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r2.status_code == 200
    assert len(webhook_deliveries) == 1
    assert len(macos_deliveries) == 1

    # Push personal over $500 hard cap -> personal providers blocked with 429, while gtlabs (fireworks) still works!
    _record_spend("openrouter", 310.0)
    r_hard = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r_hard.status_code == 429
    assert "personal-hard-500" in r_hard.json()["error"]["message"]
    assert len(webhook_deliveries) == 2
    assert webhook_deliveries[1][1]["subject"] == "personal-hard-500"

    r_gtlabs = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon-fw", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r_gtlabs.status_code == 200, r_gtlabs.text

    # Push gtlabs over $100 -> gtlabs blocked separately.
    _record_spend("fireworks", 105.0)
    r_gtlabs_blocked = client.post(
        "/v1/chat/completions",
        headers=ADMIN,
        json={"model": "gemini-4-neon-fw", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r_gtlabs_blocked.status_code == 429
    assert "gtlabs-hard-100" in r_gtlabs_blocked.json()["error"]["message"]


def test_admin_api_alerts_list_ndjson_ack_config_and_test(monkeypatch, tmp_path):
    from src import alerts

    _configure(monkeypatch, tmp_path)
    monkeypatch.setenv("MODEL_GATEWAY_ADMIN_WRITES", "true")
    monkeypatch.setattr(alerts, "_send_macos_notification", lambda title, msg: None)
    client = TestClient(server.app)

    # Configure alerts via PUT /admin/api/alerts/config
    r_cfg = client.put(
        "/admin/api/alerts/config",
        headers=ADMIN,
        json={
            "macos_notification": True,
            "webhooks": [{"id": "pi-jobs", "url": "http://127.0.0.1:8790/api/hooks/1"}],
        },
    )
    assert r_cfg.status_code == 200, r_cfg.text
    assert r_cfg.json()["alerts"]["macos_notification"] is True
    assert r_cfg.json()["alerts"]["webhooks"][0]["id"] == "pi-jobs"

    # Trigger a test alert (mock webhook transport)
    monkeypatch.setattr(alerts.httpx, "post", lambda *a, **kw: httpx.Response(200))
    r_test = client.post("/admin/api/alerts/test", headers=ADMIN, json={"message": "hello alerts"})
    assert r_test.status_code == 200, r_test.text
    ev = r_test.json()["event"]
    assert ev["specversion"] == "1.0"
    assert ev["type"] == "com.model-gateway.alert.test"
    assert "macos_notification" in r_test.json()["delivered"]
    assert "webhook:pi-jobs" in r_test.json()["delivered"]

    # GET /admin/api/alerts (JSON and NDJSON for pi-jobs watch)
    listed = client.get("/admin/api/alerts?unacknowledged=true", headers=ADMIN).json()["alerts"]
    assert len(listed) == 1 and listed[0]["id"] == ev["id"]

    ndjson = client.get("/admin/api/alerts?format=ndjson", headers=ADMIN)
    assert ndjson.status_code == 200
    lines = [json.loads(line) for line in ndjson.text.strip().splitlines()]
    assert len(lines) == 1 and lines[0]["id"] == ev["id"]

    # Acknowledge alert
    ack = client.post(f"/admin/api/alerts/{ev['id']}/ack", headers=ADMIN)
    assert ack.status_code == 200
    assert client.get("/admin/api/alerts?unacknowledged=true", headers=ADMIN).json()["alerts"] == []


def test_admin_models_reports_live_routing_and_active_fallbacks(monkeypatch, tmp_path):
    # Normal Tier 1 (Google direct active, OpenRouter standby)
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {
                "id": "google-monthly",
                "provider": "google",
                "on_exceeded": "fallback",
                "fallback_provider": "openrouter",
                "rules": [{"window": "calendar_month", "limit_usd": 40.0}],
            }
        ],
    )
    client = TestClient(server.app)

    r_ok = client.get("/admin/api/models", headers=ADMIN)
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["active_fallbacks"] == []
    neon = next(m for m in body["models"] if m["name"] == "gemini-4-neon")
    assert neon["effective_provider"] == "google"
    assert neon["effective_route"] == "gemini-4-neon-google"
    assert neon["on_fallback"] is False
    assert neon["active_tier"] == 1
    assert [(t["tier"], t["provider"], t["active"], t["state"]) for t in neon["ranked_routes"]] == [
        (1, "google", True, "ready"),
        (2, "openrouter", False, "ready"),
    ]
    pinned = next(m for m in body["models"] if m["name"] == "gemini-4-neon-google")
    assert pinned["effective_provider"] == "google"
    assert pinned["on_fallback"] is False
    assert pinned["ranked_routes"] == []

    # Cost-limit fallback active -> OpenRouter becomes Tier 2 active, surfaced in active_fallbacks
    _record_spend("google", 45.0)
    r_fb = client.get("/admin/api/models", headers=ADMIN).json()
    neon_fb = next(m for m in r_fb["models"] if m["name"] == "gemini-4-neon")
    assert neon_fb["effective_provider"] == "openrouter"
    assert neon_fb["on_fallback"] is True
    assert neon_fb["active_tier"] == 2
    assert neon_fb["fallback_from"] == "google"
    assert neon_fb["fallback_reason"] == "cost_limit_fallback"
    assert neon_fb["fallback_policy_id"] == "google-monthly"
    assert len(r_fb["active_fallbacks"]) == 1
    assert r_fb["active_fallbacks"][0]["from_provider"] == "google"
    assert r_fb["active_fallbacks"][0]["to_provider"] == "openrouter"
    assert r_fb["active_fallbacks"][0]["reason"] == "cost_limit_fallback"
    assert "gemini-4-neon" in r_fb["active_fallbacks"][0]["models"]

    # Credit-exhaustion backoff -> surfaces credits_exhausted with until_ts
    _configure(monkeypatch, tmp_path)
    providers.note_provider_credits_exhausted("google")
    try:
        r_cr = client.get("/admin/api/models", headers=ADMIN).json()
        neon_cr = next(m for m in r_cr["models"] if m["name"] == "gemini-4-neon")
        assert neon_cr["effective_provider"] == "openrouter"
        assert neon_cr["on_fallback"] is True
        assert neon_cr["fallback_reason"] == "credits_exhausted"
        assert neon_cr["fallback_until"] is not None
        assert r_cr["active_fallbacks"][0]["reason"] == "credits_exhausted"
        assert r_cr["active_fallbacks"][0]["until_ts"] is not None
    finally:
        providers.clear_provider_credits_exhausted("google")

    # Hard block policy -> stays on Google (no silent fallback) and marks Tier 1 cost_limit_block
    _configure(
        monkeypatch,
        tmp_path,
        policies=[
            {
                "id": "google-block-50",
                "provider": "google",
                "on_exceeded": "block",
                "rules": [{"window": "calendar_month", "limit_usd": 50.0}],
            }
        ],
    )
    _record_spend("google", 55.0)
    r_blk = client.get("/admin/api/models", headers=ADMIN).json()
    assert r_blk["active_fallbacks"] == []
    neon_blk = next(m for m in r_blk["models"] if m["name"] == "gemini-4-neon")
    assert neon_blk["effective_provider"] == "google"
    assert neon_blk["on_fallback"] is False
    assert neon_blk["ranked_routes"][0]["state"] == "cost_limit_block"

