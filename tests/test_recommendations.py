"""A catalog change is not a promotion. One owner choice, caller-specific visibility."""
import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from src import admin, chatgpt_auth, config_io, directory, providers, recommendations as rec, server


ADMIN = {"Authorization": "Bearer fixture-admin"}
URL = "/admin/api/recommendations"
MODELS = "/v1/models/canonical"


def route(name, provider="chatgpt", **extra):
    return {"name": name, "provider": provider, "available": True, "vision": True,
            "origin": {"profile": "models.dev", "sol_candidate": True},
            "provider_model_id": name.removesuffix("-chatgpt"), **extra}


def passed(*rows):
    return {"smoke": {r["name"]: {"key": directory.smoke_key(r), "ok": True} for r in rows}}


def test_only_stable_tested_sol_on_plan_and_never_paid_or_another_family():
    old, new = route("gpt-6.9-sol-chatgpt"), route("gpt-6.10-sol-chatgpt")
    others = [route("gpt-7-astra-chatgpt"), route("gpt-8-sol-chatgpt", "openai"),
              route("gpt-9-sol-chatgpt", vision=False), route("gpt-10-sol-chatgpt", origin={}),
              route("gpt-11-sol-chatgpt", available=False), route("gpt-12-sol-preview-chatgpt"),
              route("gpt-13-sol-chatgpt", provider_model_id="gpt-13-astra")]
    rows = [old, new, *others]
    state = passed(*rows)
    for expected in (new, old):
        assert rec.resolve({}, rec.candidates(rows, state)) == {rec.PLAN: expected["name"]}
        state["smoke"][expected["name"]]["ok"] = False
    assert rec.resolve({}, rec.candidates(rows, state)) == {}


def test_no_unapproved_upgrade_or_incompatible_cross_provider_move():
    row = route("glm-5.4-or", "openrouter", vision=False)
    state = passed(row)
    options = rec.candidates([row], state)
    assert rec.resolve({}, options) == {}
    assert row["name"] in options["open.text"] and not options["open.vision"]
    assert not options["cloud.openrouter"] and not options["local.best"]
    config = {"catalog": {"recommendations": {"open.text": {"model": row["name"], "provider": "fireworks"}}}}
    assert not rec.resolve(config, options)
    state["holds"] = {"hold": {"provider": "openrouter", "model_id": row["provider_model_id"], "status": "pending"}}
    assert not rec.candidates([row], state)["open.text"]
    assert not rec.candidates([row], {})["open.text"]


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_GATEWAY_ADMIN_WRITES", "true")
    monkeypatch.setenv("MODEL_GATEWAY_ADMIN_KEY", "fixture-admin")
    info = tmp_path / "model-info.json"
    info.write_text(json.dumps({"allow_empty": True, "llm": []}))
    for module in (config_io, providers):
        monkeypatch.setattr(module, "MODEL_INFO_PATH", info)
        monkeypatch.setattr(module, "MODEL_INFO_SOURCE_PATH", None)
    rows = [route("glm-5.3-fw", "fireworks"), route("glm-5.4-or", "openrouter"),
            route("gpt-6.1-sol-chatgpt"), route("gpt-6.2-sol-chatgpt"), route("gpt-6.3-astra-chatgpt")]
    state = passed(*rows)
    monkeypatch.setattr(directory, "load_state", lambda *a: state)
    monkeypatch.setattr(providers, "effective_model_inventory", lambda: rows)
    monkeypatch.setattr(server, "effective_model_inventory", lambda: rows)
    providers.reload()
    return TestClient(server.app), rows


def current(client):
    response = client.get(MODELS + "?include=display_name,recommendations", headers=ADMIN)
    assert response.status_code == 200
    return response.json()["recommendations"]


def test_promote_persist_rollback_and_scope(gateway, monkeypatch):
    client, rows = gateway
    assert "recommendations" not in client.get(MODELS, headers=ADMIN).json()
    assert current(client) == {rec.PLAN: "gpt-6.2-sol-chatgpt"}
    change = {"open.text": {"model": "glm-5.3-fw", "expected": None}}
    assert client.post(URL, json=change).status_code in (401, 403)
    invalid = {**change, "cloud.openai": change["open.text"]}
    assert client.post(URL, headers=ADMIN, json=invalid).status_code == 409
    assert "open.text" not in current(client)  # the batch is atomic
    assert client.post(URL, headers=ADMIN, json=change).status_code == 200
    assert client.post(URL, headers=ADMIN, json=change).status_code == 409  # stale view
    for target, prior in [("glm-5.4-or", "glm-5.3-fw"), ("glm-5.3-fw", "glm-5.4-or")]:
        changes = {"open.text": {"model": target, "expected": prior}}
        if target == "glm-5.4-or":
            changes["cloud.openrouter"] = {"model": target, "expected": None}
        result = client.post(URL, headers=ADMIN, json=changes)
        assert result.status_code == 200, result.text
        providers.reload()
        assert current(client)["open.text"] == target
        assert current(client)["cloud.openrouter"] == "glm-5.4-or"
        view = client.get("/admin/api/directory", headers=ADMIN).json()["recommendations"]
        assert view["choices"]["open.text"]["previous"] == prior
        assert {target, prior} <= rec.keep(providers._load_config(), {})
    rows[0]["available"] = False
    assert "open.text" not in current(client)
    monkeypatch.setattr(server, "_provider_permitted", lambda request, provider: provider != "chatgpt")
    assert current(client) == {"cloud.openrouter": "glm-5.4-or"}


def test_owner_can_pin_and_resume_sol_only(gateway):
    client, _ = gateway
    for name, code in [("gpt-6.3-astra-chatgpt", 409), ("gpt-6.1-sol-chatgpt", 200), (None, 200)]:
        change = {rec.PLAN: {"model": name, "expected": current(client)[rec.PLAN]}}
        assert client.post(URL, headers=ADMIN, json=change).status_code == code
        assert current(client)[rec.PLAN] == (name if name and code == 200 else "gpt-6.2-sol-chatgpt")


def test_background_check_probes_the_effective_inventory_and_publishes(monkeypatch):
    sol = route("gpt-6.2-sol-chatgpt")
    monkeypatch.setattr(admin, "effective_model_inventory", lambda: [sol])
    probe = AsyncMock(return_value={sol["name"]: (directory.smoke_key(sol), None)})
    monkeypatch.setattr(rec, "test_new_sol", probe)
    asyncio.run(admin._check_sol())
    probe.assert_awaited_once_with([sol])
    assert rec.resolve({}, rec.candidates([sol], directory.load_state())) == {rec.PLAN: sol["name"]}


@pytest.mark.parametrize("status", [200, 429])
def test_probe_once_and_never_disable_existing_plan(monkeypatch, status):
    old, candidate = route("gpt-6.1-sol-chatgpt"), route("gpt-6.2-sol-chatgpt")
    rows = [old, candidate, route("gpt-6.3-astra-chatgpt")]
    state = passed(old)
    monkeypatch.setattr(directory, "load_state", lambda: state)
    monkeypatch.setattr(chatgpt_auth, "refresh", AsyncMock(return_value=None))
    monkeypatch.setattr(chatgpt_auth, "access_token", lambda: "fixture")
    calls = []

    async def send(self, request):
        assert str(request.url) == chatgpt_auth.RESOURCE + "/responses"
        calls.append(json.loads(request.content)["model"])
        event = {"type": "response.completed", "response": {"status": "completed", "output": [{"type": "message"}]}}
        return httpx.Response(status, content=f"data: {json.dumps(event)}\n\n".encode())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    result = asyncio.run(rec.test_new_sol(rows))
    assert calls == ["gpt-6.2-sol"]
    if status == 200:
        assert result == {candidate["name"]: (directory.smoke_key(candidate), None)}
        state.update(passed(*rows))
        assert not asyncio.run(rec.test_new_sol(rows))
        assert len(calls) == 1
    else:
        assert not result
        assert rec.resolve({}, rec.candidates(rows, state))[rec.PLAN] == old["name"]
