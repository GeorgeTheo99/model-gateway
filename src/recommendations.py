"""Gateway-owned defaults. A recommendation is not an alias or a rewrite of a saved model."""
from __future__ import annotations

import re

import httpx

from src import catalog, chatgpt_auth, chatgpt_responses, directory

PLAN = "cloud.chatgpt"
PROVIDERS = ("chatgpt", "openai", "anthropic", "openrouter", "fireworks", "moonshot")
SLOTS = ("open.text", "open.vision", "local.best", "local.fast",
         *(f"{role}.{provider}" for role in ("cloud", "voice") for provider in PROVIDERS))
_SOL = re.compile(r"gpt-([0-9]+(?:\.[0-9]+)?)-sol-chatgpt")


def settings(config: dict) -> dict:
    choices = (config.get("catalog") or {}).get("recommendations", {})
    if not isinstance(choices, dict):
        raise ValueError("catalog.recommendations must be a mapping")
    for slot, choice in choices.items():
        if (slot not in SLOTS or not isinstance(choice, dict) or not {"model", "provider"} <= choice.keys()
                or choice.keys() - {"model", "provider", "previous"}
                or not all(isinstance(v, str) and 0 < len(v) <= 256 for v in choice.values())):
            raise ValueError(f"Invalid recommendation for {slot!r}")
    return choices


def sol_version(name: str) -> tuple[int, ...]:
    match = _SOL.fullmatch(name)
    return tuple(int(part) for part in match[1].split(".")) if match else ()


def keep(config: dict, state: dict) -> set[str]:
    """Don't retire a manual choice, its rollback target, or the last two tested Sol releases."""
    names = {choice[key] for choice in settings(config).values() for key in ("model", "previous") if key in choice}
    tested = [name for name, record in (state.get("smoke") or {}).items() if sol_version(name) and record.get("ok")]
    return names.union(sorted(tested, key=sol_version)[-2:])


def _sol(row: dict) -> bool:
    name = row["name"]
    return bool(sol_version(name) and row.get("provider") == "chatgpt" and row.get("vision")
                and row.get("provider_model_id") == name.removesuffix("-chatgpt")
                and (row.get("origin") or {}).get("sol_candidate"))


def _ready(row: dict, held: set) -> bool:
    return bool(row.get("name") and row.get("available") and row.get("enabled", True)
                and catalog.modality(row) == "chat" and not row.get("spot_of") and not row.get("pool")
                and (row.get("provider"), row.get("provider_model_id")) not in held
                and not (row.get("origin") or {}).get("smoke_error"))


def _holds(state: dict) -> set:
    return {(h.get("provider"), h.get("model_id")) for h in (state.get("holds") or {}).values()
            if h.get("status") == "pending"}


def _passed(row: dict, state: dict) -> bool:
    record = (state.get("smoke") or {}).get(row["name"], {})
    return bool(record.get("ok") and record.get("key") == directory.smoke_key(row))


def candidates(inventory: list[dict], state: dict) -> dict[str, dict[str, dict]]:
    """Routes the owner can promote. A plan route can never come from a paid API or vice versa."""
    result = {slot: {} for slot in SLOTS}
    held = _holds(state)
    for row in inventory:
        if not _ready(row, held):
            continue
        name = row["name"]
        provider = catalog.canonical_provider(row.get("provider") or "")
        if provider in catalog.LOCAL_PROVIDERS:
            if row.get("vision"):
                for slot in ("local.best", "local.fast"):
                    result[slot][name] = row
            continue
        if provider == "chatgpt":
            if _sol(row) and _passed(row, state):
                result[PLAN][name] = row
            if row.get("vision") and name.endswith("-chatgpt"):
                result["voice.chatgpt"][name] = row
            continue
        if (row.get("origin") or {}).get("profile") == "models.dev" and not _passed(row, state):
            continue
        if provider in PROVIDERS and row.get("vision"):
            for role in ("cloud", "voice"):
                result[f"{role}.{provider}"][name] = row
        if name == row.get("base_model"):
            continue  # Open Best binds provider-specific names only, never a ranked base model
        if name.startswith(("glm-", "kimi-", "qwen", "deepseek-", "gpt-oss-", "llama-", "mistral-", "gemma")):
            result["open.text"][name] = row
            if row.get("vision"):
                result["open.vision"][name] = row
    return result


def resolve(config: dict, options: dict) -> dict[str, str]:
    choices = settings(config)
    active = {}
    for slot, choice in choices.items():
        row = options[slot].get(choice["model"])
        if row and row.get("provider") == choice["provider"]:
            active[slot] = choice["model"]
    if PLAN not in choices and options[PLAN]:
        active[PLAN] = max(options[PLAN], key=sol_version)
    return active


def view(config: dict, inventory: list[dict]) -> dict:
    options = candidates(inventory, directory.load_state())
    return {"choices": settings(config), "active": resolve(config, options),
            "options": {slot: sorted(rows) for slot, rows in options.items()},
            "routes": {name: {"provider": row["provider"], "zdr": bool(row.get("zdr")), "pricing": row.get("pricing")}
                       for rows in options.values() for name, row in rows.items()}}


async def test_new_sol(inventory: list[dict]) -> dict:
    """Probe only the newest stable plan Sol. No API key, fallback, user data or retry loop.

    Record successes only: a quota or sign-in error must not disable an existing plan route.
    """
    state = directory.load_state()
    held = _holds(state)
    newest = max((r for r in inventory if _ready(r, held) and _sol(r)),
                 key=lambda r: sol_version(r["name"]), default=None)
    if not newest or _passed(newest, state):
        return {}
    token = await chatgpt_auth.refresh() or chatgpt_auth.access_token()
    if not token:
        return {}
    body = chatgpt_responses.chat_to_responses_request(
        {"messages": [{"role": "user", "content": "Reply with OK."}]}, newest["provider_model_id"], None)
    async with httpx.AsyncClient(timeout=30) as client:
        async with client.stream("POST", chatgpt_auth.RESOURCE + "/responses", json=body,
                                 headers={"Authorization": f"Bearer {token}"}) as response:
            if response.status_code != 200:
                return {}
            result, error = await chatgpt_responses.plan_sse_to_response(response.aiter_bytes())
    if error or not result or result.get("status") != "completed" or not result.get("output"):
        return {}
    return {newest["name"]: (directory.smoke_key(newest), None)}
