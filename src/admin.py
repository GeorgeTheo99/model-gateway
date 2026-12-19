"""Admin API and lightweight UI for model-gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from src.auth import (
    admin_writes_enabled,
    auth_mode,
    require_admin_auth,
    require_admin_or_scope,
    require_admin_writes,
    validate_credential_separation,
)
from src.catalog import canonical_provider, entry_routable_ids
from src.config_lock import config_write_lock
from src.providers import (
    MODEL_INFO_PATH,
    effective_model_inventory,
    catalog_status,
    config_validation,
    model_status,
    provider_endpoint,
    provider_status,
    standalone_provider_status,
    summarize_active_fallbacks,
    unmatched_model_names,
    workspace_pool_status,
    registry_transaction as provider_registry_transaction,
    reload as reload_provider_registry,
    restore_registry as restore_provider_registry,
    routable_ids,
    snapshot_registry as snapshot_provider_registry,
)
from src import alerts, bundle, chatgpt_auth, config_io, cost_limits, custom_providers, databricks_models, directory, discovery, federation, inflight, ledger, local_runtime, onboarding, profiles, recommendations, shipped
from src.version import CAPABILITIES, VERSION

log = logging.getLogger("model-gateway")

router = APIRouter()
_STARTED_AT = time.time()


@router.get("/admin", response_class=HTMLResponse)
async def admin_ui():
    return HTMLResponse(_ADMIN_HTML)


def _require_provider_scope(principal, provider_id: object) -> None:
    """Confine a scoped (non-admin) principal to its provider allowlist."""
    if principal is None:
        return
    # canonical_provider maps an empty name to the local provider; never allow that.
    raw = provider_id.strip().lower() if isinstance(provider_id, str) else ""
    if not raw or canonical_provider(raw) not in {canonical_provider(p) for p in principal.providers}:
        raise HTTPException(status_code=403, detail="Credential is not authorized for this provider")


def _credential_status() -> dict:
    """Legacy keys to retire (ADR 0001) and allowlist names that match nothing
    (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 1)."""
    try:
        consumers, legacy_keys, _admins = validate_credential_separation()
    except (OSError, UnicodeError, ValueError):
        return {"deprecated_legacy_client_keys": 0, "unmatched_model_allowlists": {}}
    unmatched = {}
    try:
        for _token, principal in consumers:
            if principal.models is None:
                continue
            names = [name for name in unmatched_model_names(principal.models)
                     if federation.manager().resolve_imported(name) is None]
            if names:
                unmatched[principal.credential_id] = names
    except Exception:  # noqa: BLE001 — admin status must stay available to recover a broken catalog
        unmatched = {}
    return {"deprecated_legacy_client_keys": len(legacy_keys), "unmatched_model_allowlists": unmatched}


@router.get("/admin/api/status")
async def admin_status(request: Request):
    principal = require_admin_or_scope(request, "providers:manage", "models:register", "local_ai:manage")
    mode = auth_mode()
    if principal is not None:
        return {
            "service": "model-gateway",
            "status": "ok",
            "writes_enabled": mode.writes_enabled,
            "version": VERSION,
            "capabilities": dict.fromkeys(CAPABILITIES, True),
        }
    return {
        "service": "model-gateway",
        "status": "ok",
        "pid": os.getpid(),
        "uptime_seconds": round(time.time() - _STARTED_AT, 3),
        "model_info_path": str(MODEL_INFO_PATH),
        "config_path": str(config_io.CONFIG_PATH),
        "writes_enabled": mode.writes_enabled,
        "version": VERSION,
        "capabilities": dict.fromkeys(CAPABILITIES, True),
        "catalog": catalog_status(),
        "auth": {
            "client_auth_enabled": mode.client_auth_enabled,
            "admin_auth_enabled": mode.admin_auth_enabled,
            "client_key_count": mode.client_key_count,
            "admin_key_configured": mode.admin_key_configured,
            "unsafe_admin_without_key": mode.unsafe_admin_without_key,
            "warning": mode.warning,
            **_credential_status(),
        },
    }


@router.get("/admin/api/providers")
async def admin_providers(request: Request):
    principal = require_admin_or_scope(request, "providers:manage")
    rows = provider_status()
    if principal is not None:
        allowed = {canonical_provider(p) for p in principal.providers}
        rows = [row for row in rows if canonical_provider(row.get("id")) in allowed]
    return {"providers": rows}


@router.get("/admin/api/local-ai")
async def admin_local_ai(request: Request):
    """Gateway-owned local AI: eligibility, ownership, and setup progress."""
    require_admin_or_scope(request, "local_ai:manage")
    model = request.query_params.get("model") or None
    available = await run_in_threadpool(local_runtime.models)
    if model is not None and model not in available:
        return _bad_request(f"Unknown local model; available: {', '.join(sorted(available))}")
    try:
        return await run_in_threadpool(local_runtime.status, model)
    except (ValueError, yaml.YAMLError, OSError) as exc:
        return _local_ai_error(exc, status=503)


@router.post("/admin/api/local-ai")
async def admin_local_ai_action(request: Request):
    """Body: {action: add|cancel, model?}. Add queues a one-shot setup job
    outside the gateway (``model`` defaults to the best one this Mac can run); the
    first add restarts the gateway when it finishes, later ones reload its catalog."""
    require_admin_or_scope(request, "local_ai:manage")
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict) or body.get("action") not in {"add", "cancel"}:
        return _bad_request("action must be 'add' or 'cancel'")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        return _bad_request("model must be a string")
    try:
        if body["action"] == "add":
            return await run_in_threadpool(local_runtime.start_add, model)
        return await run_in_threadpool(local_runtime.cancel)
    except (ValueError, yaml.YAMLError, OSError, RuntimeError) as exc:
        return _local_ai_error(exc, status=409)


@router.post("/admin/api/local-ai/pins")
async def admin_pin_local_model(request: Request):
    """Body: {name, repo, revision, context?, max_output_tokens?, vision?}. Pin a Hugging Face MLX
    repository at a revision as a local model (docs/adr/0003 section 6). Full admin only, with
    ``local_ai.open_models: true``; ``add`` installs it."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict) or set(body) - {"name", "repo", "revision", "context", "max_output_tokens", "vision"}:
        return _bad_request("Body is {name, repo, revision, context?, max_output_tokens?, vision?}")
    if any(not isinstance(body.get(key), str) for key in ("name", "repo", "revision")):
        return _bad_request("name, repo and revision must be strings")
    options = {key: body[key] for key in ("context", "max_output_tokens", "vision") if key in body}
    try:
        return await run_in_threadpool(lambda: local_runtime.pin_model(body["name"], body["repo"], body["revision"],
                                                                       **options))
    except local_runtime.PinError as exc:
        return _bad_request(str(exc), status=exc.status)
    except (ValueError, yaml.YAMLError, OSError, RuntimeError) as exc:
        return _local_ai_error(exc, status=409)


@router.delete("/admin/api/local-ai/pins/{name}")
async def admin_unpin_local_model(name: str, request: Request):
    """Forget a pinned model that is not installed. Full admin only."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        await run_in_threadpool(local_runtime.unpin_model, name)
    except local_runtime.PinError as exc:
        return _bad_request(str(exc), status=exc.status)
    except (ValueError, yaml.YAMLError, OSError, RuntimeError) as exc:
        return _local_ai_error(exc, status=409)
    return {"unpinned": name}


def _local_ai_error(exc: Exception, *, status: int) -> JSONResponse:
    """A refusal or failure keeps ``status``; an invalid config or state file is 422. Messages are safe."""
    invalid = not isinstance(exc, (local_runtime.LocalRuntimeError, OSError, RuntimeError))
    return _bad_request(local_runtime.safe_message(exc), status=422 if invalid else status)


@router.get("/admin/api/models")
async def admin_models(request: Request):
    require_admin_auth(request)
    models = model_status()
    return {"models": models, "active_fallbacks": summarize_active_fallbacks(models)}


@router.get("/admin/api/workspace-pools")
async def admin_workspace_pools(request: Request):
    """Workspace routing state plus bounded, redacted recent activity."""
    require_admin_auth(request)
    pools = workspace_pool_status()
    for pool in pools:
        for member in pool["members"]:
            member["recent"] = _recent_activity(member["id"])
    standalone = standalone_provider_status()
    for provider in standalone:
        provider["recent"] = _recent_activity(provider["id"])
    states = {"healthy": 0, "degraded": 0, "down": 0}
    workspace_ids = set()
    for pool in pools:
        states[pool["state"]] += 1
        workspace_ids.update(member["id"] for member in pool["members"])
    return {
        "summary": {
            "pools": len(pools),
            "workspaces": len(workspace_ids),
            "standalone_providers": len(standalone),
            **states,
        },
        "pools": pools,
        "standalone_providers": standalone,
    }


def _recent_activity(provider_id: str) -> dict:
    """Bounded, redacted recent-request summary for a single provider."""
    recent = ledger.recent(limit=100, provider=provider_id)
    failures = [
        row for row in recent
        if row.get("error") or (row.get("status") is not None and row["status"] >= 400)
    ]
    rate_limits = sum(1 for row in recent if row.get("status") == 429)
    return {
        "requests": len(recent),
        "failures": len(failures),
        "rate_limits": rate_limits,
        "last_status": recent[0].get("status") if recent else None,
        "last_request_at": recent[0].get("ts") if recent else None,
        "last_failure_status": failures[0].get("status") if failures else None,
        "last_failure_at": failures[0].get("ts") if failures else None,
    }
    states = {"healthy": 0, "degraded": 0, "down": 0}
    workspace_ids = set()
    for pool in pools:
        states[pool["state"]] += 1
        workspace_ids.update(member["id"] for member in pool["members"])
    return {
        "summary": {
            "pools": len(pools),
            "workspaces": len(workspace_ids),
            **states,
        },
        "pools": pools,
    }


@router.get("/admin/api/presets")
async def admin_presets(request: Request):
    """Read-only gateway-owned model aggregate/preset definitions."""
    require_admin_auth(request)
    if not MODEL_INFO_PATH.exists():
        return {"auto_models": {}, "model_presets": {}, "routing_profiles": {}}
    with open(MODEL_INFO_PATH) as f:
        data = json.load(f)
    return {
        "auto_models": data.get("auto_models") or {},
        "model_presets": data.get("model_presets") or {},
        "routing_profiles": data.get("routing_profiles") or {},
    }


@router.get("/admin/api/config/validation")
async def admin_config_validation(request: Request):
    require_admin_auth(request)
    return config_validation()


def _reload_registry_transactionally(provider_snapshot) -> str | None:
    """Eagerly load and validate a new registry, restoring live state on error."""
    with provider_registry_transaction():
        reload_provider_registry()
        try:
            snapshot_provider_registry()
            # Local import avoids the admin ↔ server module cycle at import time.
            from src.auth import validate_credential_separation
            validate_credential_separation()
        except Exception as exc:  # noqa: BLE001 — malformed registries must roll back
            restore_provider_registry(provider_snapshot)
            return str(exc)
        return None


def _apply_registry_mutation(mutate, extra_paths=None, *, precondition=None):
    """Check preconditions and mutate under one lock, publishing after validation.

    ``extra_paths`` is an optional callable, evaluated under the lock, naming
    additional files (such as a provider key file) the mutation may write.
    """
    with config_write_lock(config_io.CONFIG_PATH):
        if precondition is not None:
            precondition()
        provider_snapshot = snapshot_provider_registry()
        file_snapshot = config_io.snapshot_writable_files(extra_paths() if extra_paths else ())
        try:
            result = mutate()
        except Exception:
            config_io.restore_writable_files(file_snapshot)
            restore_provider_registry(provider_snapshot)
            raise
        reload_error = _reload_registry_transactionally(provider_snapshot)
        if reload_error is None:
            return result, None
        try:
            config_io.restore_writable_files(file_snapshot)
        except Exception as exc:  # noqa: BLE001
            return None, f"{reload_error}; file rollback failed: {exc}"
        return None, f"{reload_error}; changes rolled back"


@router.post("/admin/api/reload")
async def admin_reload(request: Request):
    require_admin_auth(request)
    require_admin_writes()
    # Validate federation before invalidating the live provider registry. A
    # malformed shared YAML/federation block must leave both registries intact.
    with config_write_lock(config_io.CONFIG_PATH):
        try:
            federation_config = federation.load_config(config_io.CONFIG_PATH)
        except federation.FederationConfigError as exc:
            return _bad_request(str(exc))
        provider_snapshot = snapshot_provider_registry()
        reload_error = _reload_registry_transactionally(provider_snapshot)
        if reload_error is not None:
            return _bad_request(f"Provider registry reload rejected: {reload_error}")
    federation_status = await federation.reconfigure(config=federation_config)
    catalogs = await _regenerate_catalogs()
    discovery.refresh()
    _spawn(_discover_databricks_and_test(stale_only=True))  # a workspace `workspace add` just configured
    return {
        "status": "ok",
        "message": "provider registry and federation reloaded",
        "catalogs": catalogs,
        "federation": federation_status,
    }


LOCAL_AI_POLL_SECONDS = 5.0


def _reload_for_local_ai() -> str | None:
    """Reload the registry after the local AI models changed; an error leaves the old one live."""
    with config_write_lock(config_io.CONFIG_PATH):
        return _reload_registry_transactionally(snapshot_provider_registry())


async def watch_local_ai(poll_seconds: float = LOCAL_AI_POLL_SECONDS) -> None:
    """Reload the catalog when local AI adds or removes a model
    (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 3).

    The setup job and ``local-ai remove`` bump ``local_runtime.generation()``
    instead of restarting this gateway.
    """
    seen = await run_in_threadpool(local_runtime.generation)
    while True:
        await asyncio.sleep(poll_seconds)
        current = await run_in_threadpool(local_runtime.generation)
        if current == seen:
            continue
        try:
            error = await run_in_threadpool(_reload_for_local_ai)
        except Exception as exc:  # noqa: BLE001 — the watcher must outlive any one reload
            error = str(exc)
        if error is not None:
            log.warning("local AI models changed but the registry reload failed: %s", error)
            continue  # retried at the next poll
        seen = current
        try:
            log.info("local AI models changed; catalog reloaded (exports: %s)", await _regenerate_catalogs())
            discovery.refresh()
        except Exception as exc:  # noqa: BLE001
            log.warning("local AI catalog exports not refreshed: %s", exc)


_background: set[asyncio.Task] = set()


def _spawn(coroutine) -> None:
    """Run a background coroutine, logging instead of losing its failure."""
    async def run() -> None:
        try:
            await coroutine
        except Exception as exc:  # noqa: BLE001
            log.warning("background task failed: %s", exc)

    task = asyncio.create_task(run())
    _background.add(task)
    task.add_done_callback(_background.discard)


def sync_local_ai_pins_soon() -> None:
    """Pin the local models registered profiles use, without holding up the caller: an oMLX
    reload can take minutes while it preloads a pinned model."""
    async def run() -> None:
        try:
            await run_in_threadpool(local_runtime.sync_pins)
        except Exception as exc:  # noqa: BLE001 — pins catch up on the next change
            log.warning("local AI pins not updated: %s", local_runtime.safe_message(exc))

    task = asyncio.create_task(run())
    _background.add(task)
    task.add_done_callback(_background.discard)


# One export at a time, so a slower older render never overwrites a newer one.
_catalog_export_lock = asyncio.Lock()


async def _regenerate_catalogs() -> str:
    """Re-render the downstream alias catalog (model-aliases.json) after a
    config change, including every admin provider/model write. Best-effort:
    catalog drift is never allowed to fail a reload or a saved change."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "export_catalogs.py"
    if not script.exists():
        return "skipped (script missing)"
    async with _catalog_export_lock:
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(script), "--config", str(config_io.CONFIG_PATH),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
            text = out.decode(errors="replace")
            if proc.returncode == 0:
                return "skipped (no exportable models)" if "skipped:" in text else "regenerated"
            return f"failed: {text[:200]}"
        except Exception as exc:  # noqa: BLE001 — reload must survive catalog errors
            return f"failed: {exc}"
        finally:
            # A timed-out or cancelled exporter must not write a stale file later.
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()


@router.get("/admin/api/usage")
async def admin_usage(request: Request):
    """Aggregate usage/cost by provider, requested model, route, endpoint, and status.

    ``by_catalog_model`` regroups every recorded alias and upstream ID under its
    catalog model, and ``series`` holds per-bucket totals (hourly for windows of
    two days or less, otherwise daily, in the gateway's local time).

    Query params:
      since   - epoch seconds (inclusive)
      until   - epoch seconds (exclusive)
      window  - '<N>h' or '<N>d', e.g. '24h', '7d', '90d' (sets `since`)
    """
    require_admin_auth(request)
    since, until = _time_bounds(request.query_params)
    return await run_in_threadpool(_usage_report, since, until)


def _usage_report(since: float | None, until: float | None) -> dict:
    summary = ledger.summary(since=since, until=until)
    start, bucket = _series_plan(since, until, summary.get("first_ts"))
    rows = ledger.usage_rows(since=since, until=until, bucket=bucket)
    inventory = model_status()
    namer = _catalog_namer(inventory)
    return {
        "range": {"since": since, "until": until, "bucket": bucket},
        "summary": summary,
        "by_catalog_model": _by_catalog_model(rows, namer, inventory),
        "series": _series(rows, start, until, bucket, namer),
        "by_provider": ledger.aggregate(since=since, until=until, group_by="provider"),
        # Retain requested-model aggregation for API compatibility. The dashboard
        # uses by_route so aliases for one configured model appear only once.
        "by_model": ledger.aggregate(since=since, until=until, group_by="model"),
        "by_route": ledger.aggregate(since=since, until=until, group_by="route"),
        "by_endpoint": ledger.aggregate(since=since, until=until, group_by="endpoint"),
        "by_status": ledger.aggregate(since=since, until=until, group_by="status"),
    }


@router.get("/admin/api/requests")
async def admin_requests(request: Request):
    """Recent redacted ledger rows (no prompt/completion content)."""
    require_admin_auth(request)
    limit = 50
    try:
        limit = max(1, min(500, int(request.query_params.get("limit", 50))))
    except ValueError:
        pass
    return {"requests": ledger.recent(limit=limit)}


def _time_bounds(params) -> tuple[float | None, float | None]:
    """Parse window ('<N>h' or '<N>d', e.g. '24h', '90d') / since / until query params."""
    import time as _time

    since = None
    until = None
    window = params.get("window")
    if window:
        units = {"h": 3600, "d": 86400}
        try:
            secs = int(window[:-1]) * units[window[-1].lower()]
            since = _time.time() - secs
        except (KeyError, ValueError):
            pass
    if params.get("since"):
        try:
            since = float(params["since"])
        except ValueError:
            pass
    if params.get("until"):
        try:
            until = float(params["until"])
        except ValueError:
            pass
    return since, until


@router.get("/admin/api/requests/{request_id}")
async def admin_request_detail(request_id: str, request: Request):
    """One redacted ledger row by id, for the request drill-down panel."""
    require_admin_auth(request)
    row = ledger.get_request(request_id)
    if row is None:
        return _bad_request(f"request {request_id!r} not found", status=404)
    return {"request": row}


@router.get("/admin/api/providers/{provider_id}/stats")
async def admin_provider_stats(provider_id: str, request: Request):
    """Per-provider config + usage/cost + recent requests for a window."""
    require_admin_auth(request)
    since, until = _time_bounds(request.query_params)
    rows = [p for p in provider_status() if p.get("id") == provider_id]
    provider = rows[0] if rows else None
    if provider:
        usage = ledger.summary(since=since, until=until, provider=provider_id)
        recent = ledger.recent(limit=25, provider=provider_id)
    else:
        usage = {}
        recent = []
    return {"provider": provider, "usage": usage, "recent": recent}


@router.get("/admin/api/models/{model_name}/stats")
async def admin_model_stats(model_name: str, request: Request):
    """Per-model config + usage/cost + recent requests for a window.

    Query params: window ('1h','24h','7d','30d'), since/until epoch seconds.
    Matches ledger rows by every routable identifier for the model (name,
    alias, provider_model_id, omlx_id) so stats follow whichever alias the
    caller sent. Requires admin auth.
    """
    require_admin_auth(request)
    since, until = _time_bounds(request.query_params)
    return await run_in_threadpool(_model_stats, model_name, since, until)


def _model_stats(model_name: str, since: float | None, until: float | None) -> dict:
    # Resolve the model config from model_status (find by name).
    rows = [m for m in model_status() if (m.get("name") or m.get("id")) == model_name]
    model = rows[0] if rows else None
    # Only query the ledger when the model actually exists; an unknown name
    # would otherwise fall back to a self-named id and return NULL-filled rows.
    series = None
    if model:
        ids = routable_ids(model_name)
        usage = ledger.summary(since=since, until=until, models=ids) if ids else {}
        recent = ledger.recent(limit=25, models=ids) if ids else []
        if ids:
            start, bucket = _series_plan(since, until, usage.get("first_ts"))
            rows = ledger.usage_rows(since=since, until=until, bucket=bucket, models=ids)
            series = _series(rows, start, until, bucket)
    else:
        ids = []
        usage = {}
        recent = []
    return {
        "model": model,
        "routable_ids": ids,
        "usage": usage,
        "series": series,
        "recent": recent,
    }


# ── Usage regrouped by catalog model ─────────────────────────────────────────

_USAGE_SUMS = (
    "requests", "ok", "errors", "input_tokens", "output_tokens", "cached_read_tokens",
    "cache_write_tokens", "reasoning_tokens", "usage_reported_requests", "known_cost_requests",
    "unknown_cost_requests", "partial_pricing_requests", "latency_ms_sum", "latency_count",
)
_HOURLY_MAX_SECONDS = 2 * 86400
_DAILY_MAX_SECONDS = 180 * 86400


def _catalog_namer(inventory: list[dict]):
    """Return ``name(recorded model) -> catalog name | None`` for ledger rows.

    The ledger records whichever alias or upstream ID a client sent; routable
    IDs are unique across the catalog, and model stats match the same IDs.
    Names the catalog no longer routes (retired or renamed) stay unmapped.
    """
    by_id = {
        ident: row["name"]
        for row in inventory if row.get("name")
        for ident in [row["name"], *(row.get("routable_ids") or [])]
    }
    return lambda model: by_id.get(model) if model else None


def _by_catalog_model(rows: list[dict], namer, inventory: list[dict]) -> list[dict]:
    """Ledger rows summed per catalog model (or per recorded name when unmapped), costliest first."""
    catalog = {row["name"]: row for row in inventory if row.get("name")}
    groups: dict[str, dict] = {}
    for row in rows:
        name = namer(row.get("model"))
        key = name or row.get("model") or ""
        group = groups.get(key)
        if group is None:
            entry = catalog.get(name) if name else None
            group = groups[key] = {
                "model": key or None,
                "in_catalog": entry is not None,
                "locality": entry.get("locality") if entry else None,
                "providers": [],
                "cost_usd": None,
                "last_ts": None,
                **dict.fromkeys(_USAGE_SUMS, 0),
            }
        for field in _USAGE_SUMS:
            group[field] += row.get(field) or 0
        if row.get("cost_usd") is not None:
            group["cost_usd"] = (group["cost_usd"] or 0) + row["cost_usd"]
        group["last_ts"] = max(group["last_ts"] or 0, row.get("last_ts") or 0) or None
        if row.get("provider") and row["provider"] not in group["providers"]:
            group["providers"].append(row["provider"])
    result = []
    for group in groups.values():
        count = group.pop("latency_count")
        total = group.pop("latency_ms_sum")
        group["avg_latency_ms"] = round(total / count, 1) if count else None
        if group["cost_usd"] is not None:
            group["cost_usd"] = round(group["cost_usd"], 6)
        result.append(group)
    result.sort(key=lambda g: (-(g["cost_usd"] or 0), -g["requests"]))
    return result


def _series_plan(since: float | None, until: float | None, first_ts: float | None) -> tuple[float | None, str]:
    """Where a gap-filled series starts and its bucket size.

    Windows up to 180 days are filled from their start; longer ones (and all
    time) from the first recorded request, so a huge window never expands into
    empty buckets. Hourly up to two days, monthly beyond 180 days.
    """
    end = until if until is not None else time.time()
    start = since if since is not None and end - since <= _DAILY_MAX_SECONDS else first_ts
    span = end - start if start is not None else 0
    bucket = "hour" if span <= _HOURLY_MAX_SECONDS else "day" if span <= _DAILY_MAX_SECONDS else "month"
    return start, bucket


def _bucket_labels(start: float, end: float, bucket: str) -> list[str]:
    """Every local-time bucket label from ``start`` to ``end``, matching :func:`ledger.usage_rows`."""
    first, last = datetime.fromtimestamp(start), datetime.fromtimestamp(end)
    if bucket == "month":
        months = (last.year - first.year) * 12 + last.month - first.month
        return [f"{first.year + (first.month - 1 + i) // 12:04d}-{(first.month - 1 + i) % 12 + 1:02d}"
                for i in range(months + 1)]
    if bucket == "hour":
        current, step, fmt = first.replace(minute=0, second=0, microsecond=0), timedelta(hours=1), "%Y-%m-%dT%H:00"
    else:
        current, step, fmt = first.replace(hour=0, minute=0, second=0, microsecond=0), timedelta(days=1), "%Y-%m-%d"
    labels = []
    while current <= last:
        labels.append(current.strftime(fmt))
        current += step
    return labels


def _series(rows: list[dict], start: float | None, until: float | None, bucket: str, namer=None) -> dict:
    """Per-bucket requests/errors/cost, gap-filled; with ``namer`` also cost per catalog model."""
    end = until if until is not None else time.time()
    labels = set(_bucket_labels(start, end, bucket)) if start is not None else set()
    labels.update(row["bucket"] for row in rows)
    order = sorted(labels)
    index = {label: i for i, label in enumerate(order)}
    points = [{"t": label, "requests": 0, "errors": 0, "cost_usd": 0.0} for label in order]
    by_model: dict[str, list[float]] = {}
    for row in rows:
        point = points[index[row["bucket"]]]
        point["requests"] += row["requests"] or 0
        point["errors"] += row["errors"] or 0
        point["cost_usd"] += row["cost_usd"] or 0
        if namer is not None and row.get("cost_usd"):
            key = namer(row.get("model")) or row.get("model") or ""
            by_model.setdefault(key, [0.0] * len(order))[index[row["bucket"]]] += row["cost_usd"]
    for point in points:
        point["cost_usd"] = round(point["cost_usd"], 6)
    result = {"bucket": bucket, "points": points}
    if namer is not None:
        result["cost_by_model"] = {key: [round(v, 6) for v in values] for key, values in by_model.items()}
    return result


# ── Running now ──────────────────────────────────────────────────────────────

# Tests replace this with an httpx.MockTransport; None uses the network.
_runtime_transport: httpx.AsyncBaseTransport | None = None
_RUNTIME_TIMEOUT = httpx.Timeout(3.0)


async def _probe(url: str, api_key: str = "") -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=_RUNTIME_TIMEOUT, transport=_runtime_transport) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
    if not isinstance(data, dict):
        raise TypeError("unexpected response")
    return data


def _probe_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "timed out"
    if isinstance(exc, httpx.HTTPError):
        return "not reachable"
    return "unexpected response"


def _served_by(inventory: list[dict], provider: str) -> dict[str, list[str]]:
    """Upstream model ID -> catalog names, for models routed to ``provider``."""
    served: dict[str, list[str]] = {}
    for row in inventory:
        if provider in (row.get("declared_providers") or [row.get("provider")]) and row.get("enabled", True):
            upstream = row.get("omlx_id") or row.get("provider_model_id") or row.get("name")
            served.setdefault(upstream, []).append(row["name"])
    return served


async def _omlx_runtime(inventory: list[dict], endpoint: tuple[str, str] | None) -> dict:
    """Which models oMLX holds in memory, read from its ``/v1/models/status``."""
    served = _served_by(inventory, "omlx")
    if not served or endpoint is None:
        return {"configured": False}
    base_url, api_key = endpoint
    try:
        data = await _probe(base_url.removesuffix("/v1") + "/v1/models/status", api_key)
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        return {"configured": True, "reachable": False, "error": _probe_error(exc)}
    models = []
    for row in data.get("models") or []:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        loaded, loading = row.get("loaded") is True, row.get("is_loading") is True
        size = row.get("resident_estimated_size") or row.get("estimated_size") or row.get("actual_size") or 0
        # Runtime helpers with no weights (document converters) are not models in memory.
        if row["id"] not in served and not ((loaded or loading) and size):
            continue
        models.append({
            "id": row["id"],
            "catalog_models": served.get(row["id"], []),
            "loaded": loaded,
            "loading": loading,
            "size_bytes": size if isinstance(size, int) else None,
            "last_access": row.get("last_access") if isinstance(row.get("last_access"), (int, float)) else None,
            "pinned": row.get("pinned") is True,
        })
    memory, limit = data.get("current_model_memory"), data.get("final_ceiling")
    return {
        "configured": True,
        "reachable": True,
        "models": models,
        "memory_bytes": memory if isinstance(memory, int) else None,
        "memory_limit_bytes": limit if isinstance(limit, int) else None,
    }


async def _media_runtime(inventory: list[dict], endpoint: tuple[str, str] | None) -> dict:
    """media-gen's scheduler: the model it has loaded and whether a generation is running."""
    served = _served_by(inventory, "media")
    if not served or endpoint is None:
        return {"configured": False}
    try:
        data = await _probe(endpoint[0].removesuffix("/v1") + "/health")
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        return {"configured": True, "reachable": False, "error": _probe_error(exc)}
    scheduler = data.get("scheduler") if isinstance(data.get("scheduler"), dict) else {}
    loaded = scheduler.get("loaded_model") if isinstance(scheduler.get("loaded_model"), str) else None
    queued = scheduler.get("queued")
    return {
        "configured": True,
        "reachable": True,
        "state": scheduler.get("state") if isinstance(scheduler.get("state"), str) else None,
        "loaded_model": loaded,
        "catalog_models": served.get(loaded, []) if loaded else [],
        "busy": bool(scheduler.get("running")),
        "queued": queued if isinstance(queued, int) else 0,
    }


@router.get("/admin/api/runtime")
async def admin_runtime(request: Request):
    """What is running now: gateway requests in progress, models in local memory, media generation.

    Local runtimes are asked directly (3 s timeout each); an unreachable runtime
    is reported, never treated as idle.
    """
    require_admin_auth(request)
    inventory, omlx_endpoint, media_endpoint = await run_in_threadpool(
        lambda: (model_status(), provider_endpoint("omlx"), provider_endpoint("media")))
    namer = _catalog_namer(inventory)
    local, media = await asyncio.gather(
        _omlx_runtime(inventory, omlx_endpoint), _media_runtime(inventory, media_endpoint))
    in_flight = [
        {**row, "catalog_model": namer(row["model"])}
        for row in inflight.snapshot()
    ]
    return {"checked_at": time.time(), "in_flight": in_flight, "local": local, "media": media}


# ── Provider management (writeable) ──────────────────────────────────────────


@router.post("/admin/api/providers/{provider_id}")
async def admin_upsert_provider(provider_id: str, request: Request):
    """Create or update a provider block in config.yaml.

    Body: {base_url, protocol?, api_key?, default_headers?}. ``api_key`` is
    write-only (None preserves the existing key; "" removes it) and is stored
    in a mode-0600 key file. Reloads the provider registry after writing.
    A scoped credential may only set or clear the key of an existing
    allowlisted provider; adding providers and endpoint, protocol, or header
    changes need a full admin.
    """
    principal = require_admin_or_scope(request, "providers:manage")
    _require_provider_scope(principal, provider_id)
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict):
        return _bad_request("Invalid JSON body")
    base_url, protocol = body.get("base_url", ""), body.get("protocol")
    if not isinstance(base_url, (str, type(None))) or not isinstance(protocol, (str, type(None))):
        return _bad_request("base_url and protocol must be strings")

    def scoped_precondition():
        # Runs under the write lock and resolves the provider the way routing
        # does, so a synonym, workspace, env, or built-in definition cannot be
        # mistaken for a new provider and redirected.
        nonlocal base_url, protocol
        import src.providers as providers

        canonical = canonical_provider(provider_id)
        if provider_id != canonical:
            raise HTTPException(status_code=403, detail=f"Use the canonical provider id {canonical!r}")
        config = config_io.load_config_full()
        location = providers._find_provider_location(config, canonical)
        if location is not None and location[:2] != ("providers", canonical):
            raise HTTPException(status_code=403, detail="Only a full admin can change this provider's definition")
        if location is None and not providers._provider_defaults(canonical) and not providers._provider_env_config(canonical):
            # Defining a provider chooses where traffic goes; that stays with the owner.
            raise HTTPException(status_code=403, detail="Only a full admin can add a provider")
        effective = providers._effective_provider_config(config, canonical)
        current_url = str(effective.get("base_url") or "")
        current_protocol = effective.get("protocol") or "openai"
        requested_url = base_url or current_url
        if (
            not current_url
            or requested_url.rstrip("/") != current_url.rstrip("/")
            or (protocol is not None and protocol != current_protocol)
            or body.get("default_headers") is not None
            or "account" in body
        ):
            raise HTTPException(
                status_code=403,
                detail="Only a full admin can change an existing provider's endpoint, protocol, headers, or account",
            )
        # Write back only what is already effective, never request values.
        base_url, protocol = current_url, None

    names_before = set(_catalog_names())
    account_kwargs = {"account": body.get("account")} if "account" in body else {}
    try:
        result, reload_error = _apply_registry_mutation(lambda: config_io.upsert_provider(
            provider_id,
            base_url=base_url,
            api_key=body.get("api_key"),
            protocol=protocol,
            default_headers=body.get("default_headers"),
            **account_kwargs,
        ), extra_paths=lambda: (
            # Setting writes the key file; clearing may delete the provider's own one.
            [path for path in [config_io.api_key_file_target(provider_id)] if path]
            if isinstance(body.get("api_key"), str) and body["api_key"].strip()
            else config_io.managed_key_files(provider_id) if isinstance(body.get("api_key"), str) else []
        ), precondition=scoped_precondition if principal is not None else None)
    except (ValueError, OSError) as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    result["reloaded"] = True
    result["catalogs"] = await _regenerate_catalogs()
    # A new key unlocks the provider's curated models.
    result["auto_added_models"] = [n for n in _catalog_names(shipped_only=True) if n not in names_before]
    return result


@router.delete("/admin/api/providers/{provider_id}")
async def admin_delete_provider(provider_id: str, request: Request):
    """Remove a provider. Refuses if enabled models depend on it."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        result, reload_error = _apply_registry_mutation(
            lambda: config_io.delete_provider(provider_id),
            extra_paths=lambda: config_io.managed_key_files(provider_id),
        )
    except KeyError as exc:
        return _bad_request(str(exc), status=404)
    except ValueError as exc:
        return _bad_request(str(exc), status=409)
    except OSError as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    result["catalogs"] = await _regenerate_catalogs()
    return result


@router.get("/admin/api/cost-limits")
async def admin_list_cost_limits(request: Request):
    """List all cost-limit policies with live spend evaluation. Optional filters: provider, account, source."""
    require_admin_auth(request)
    import src.providers as providers_mod

    provider = request.query_params.get("provider") or None
    account = request.query_params.get("account") or None
    source = request.query_params.get("source") or None
    policies = cost_limits.evaluate_all(
        providers_mod._load_config(), provider=provider, account=account, source=source,
    )
    return {"cost_limits": [p.to_dict() for p in policies]}


@router.get("/admin/api/cost-limits/{policy_id}")
async def admin_get_cost_limit(policy_id: str, request: Request):
    """Get one cost-limit policy by id with live spend evaluation."""
    require_admin_auth(request)
    import src.providers as providers_mod

    try:
        pid = cost_limits.validate_policy_id(policy_id)
    except ValueError as exc:
        return _bad_request(str(exc))
    for policy in cost_limits.evaluate_all(providers_mod._load_config()):
        if policy.policy_id == pid:
            return {"cost_limit": policy.to_dict()}
    return _bad_request(f"Cost-limit policy {policy_id!r} not found", status=404)


@router.put("/admin/api/cost-limits/{policy_id}")
async def admin_put_cost_limit(policy_id: str, request: Request):
    """Create or replace a cost-limit policy (per-provider, per-account, per-source, or global)."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict):
        return _bad_request("Body must be a JSON object")
    try:
        saved, reload_error = _apply_registry_mutation(
            lambda: config_io.upsert_cost_limit(policy_id, body),
        )
    except (ValueError, OSError) as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    import src.providers as providers_mod

    evaluated = cost_limits.evaluate_policy(saved, config=providers_mod._load_config())
    return {"cost_limit": evaluated.to_dict(), "reloaded": True}


@router.delete("/admin/api/cost-limits/{policy_id}")
async def admin_delete_cost_limit(policy_id: str, request: Request):
    """Delete a cost-limit policy by id."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        result, reload_error = _apply_registry_mutation(
            lambda: config_io.delete_cost_limit(policy_id),
        )
    except KeyError as exc:
        return _bad_request(str(exc), status=404)
    except (ValueError, OSError) as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    return {**result, "reloaded": True}


@router.get("/admin/api/alerts")
async def admin_list_alerts(request: Request):
    """List persisted CloudEvents 1.0 alerts (JSON, or ``?format=ndjson`` for pi-jobs watch triggers)."""
    require_admin_auth(request)
    try:
        limit = int(request.query_params.get("limit", "50"))
    except ValueError:
        return _bad_request("limit must be an integer")
    unacked = request.query_params.get("unacknowledged", "").strip().lower() in ("1", "true", "yes")
    since_raw = request.query_params.get("since")
    since = None
    if since_raw is not None and since_raw.strip():
        try:
            since = float(since_raw)
        except ValueError:
            return _bad_request("since must be an epoch timestamp in seconds")
    events = ledger.list_alerts(limit=limit, unacknowledged_only=unacked, since=since)
    fmt = request.query_params.get("format", "json").strip().lower()
    if fmt == "ndjson":
        lines = "\n".join(json.dumps(ev, separators=(",", ":")) for ev in events)
        return Response(content=(lines + "\n") if lines else "", media_type="application/x-ndjson")
    return {"alerts": events}


@router.get("/admin/api/alerts/stream")
async def admin_stream_alerts(request: Request):
    """Real-time Server-Sent Events (SSE) stream of CloudEvents 1.0 alerts."""
    require_admin_auth(request)
    sub = alerts.subscribe()
    _, queue = sub

    async def event_stream():
        try:
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=25.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield f"id: {event.get('id', '')}\nevent: {event.get('type', 'alert')}\ndata: {json.dumps(event)}\n\n"
        finally:
            alerts.unsubscribe(sub)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/admin/api/alerts/config")
async def admin_get_alerts_config(request: Request):
    """Return masked alert delivery configuration (macOS notifications, webhooks, command)."""
    require_admin_auth(request)
    import src.providers as providers_mod

    return {"alerts": alerts.masked_alerts_config(providers_mod._load_config())}


@router.put("/admin/api/alerts/config")
async def admin_put_alerts_config(request: Request):
    """Update alert delivery configuration (macos_notification, webhooks, command)."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if body is not None and not isinstance(body, dict):
        return _bad_request("Body must be a JSON object or null")
    payload = body.get("alerts") if isinstance(body, dict) and set(body) == {"alerts"} else body
    try:
        saved, reload_error = _apply_registry_mutation(
            lambda: config_io.set_alerts_config(payload),
        )
    except (ValueError, OSError) as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    return {"alerts": saved, "reloaded": True}


@router.post("/admin/api/alerts/test")
async def admin_test_alert(request: Request):
    """Emit a test CloudEvent through all configured alert sinks."""
    require_admin_auth(request)
    require_admin_writes()
    message = None
    try:
        raw = await request.body()
        if raw.strip():
            body = json.loads(raw)
            if isinstance(body, dict) and isinstance(body.get("message"), str):
                message = body["message"]
    except Exception:
        return _bad_request("Invalid JSON body")
    import src.providers as providers_mod

    result = await run_in_threadpool(
        lambda: alerts.send_test_alert(
            providers_mod._load_config(), config_path=providers_mod.CONFIG_PATH, message=message,
        )
    )
    return result


@router.post("/admin/api/alerts/{alert_id:path}/ack")
async def admin_ack_alert(alert_id: str, request: Request):
    """Acknowledge a stored alert by its CloudEvents id."""
    require_admin_auth(request)
    require_admin_writes()
    if not ledger.acknowledge_alert(alert_id):
        return _bad_request(f"Alert {alert_id!r} not found", status=404)
    return {"acknowledged": alert_id}


@router.post("/admin/api/providers/{provider_id}/validate")
async def admin_validate_provider(provider_id: str, request: Request):
    """Lightweight upstream validation: authenticated GET {base_url}/models.

    Read-only upstream probe. Returns {ok, status_code, model_count?, error?}.
    """
    principal = require_admin_or_scope(request, "providers:manage")
    _require_provider_scope(principal, provider_id)
    require_admin_writes()
    import httpx
    import src.providers as providers

    provider_id = providers._canonical_provider(provider_id.strip().lower())
    config = providers._load_config()
    block = providers._effective_provider_config(config, provider_id)
    if not block:
        return _bad_request(f"provider {provider_id!r} not configured", status=404)
    base_url = block.get("base_url", "")
    api_key = block.get("api_key", "")
    protocol = block.get("protocol", "openai")
    if not base_url or not api_key:
        return _bad_request("provider missing base_url or api_key")

    headers = {"Authorization": f"Bearer {api_key}"}
    if protocol == "anthropic":
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    url = f"{base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, headers=headers)
        ok = resp.status_code == 200
        model_count = None
        if ok:
            try:
                data = resp.json()
                items = data.get("data") if isinstance(data, dict) else data
                model_count = len(items) if isinstance(items, list) else None
            except Exception:  # noqa: BLE001
                pass
        return {"ok": ok, "status_code": resp.status_code, "model_count": model_count, "error": None if ok else resp.text[:300]}
    except httpx.HTTPError as exc:
        return {"ok": False, "status_code": None, "model_count": None, "error": str(exc)}


@router.post("/admin/api/providers/{provider_id}/discover")
async def admin_discover_provider_models(provider_id: str, request: Request):
    """List upstream model ids from the provider's /models endpoint.

    Read-only upstream probe (no config writes). Marks which ids are already
    registered in the catalog so the UI can offer only new ones. A models:register
    credential may list its own providers' models (built-in providers only), to add one.
    """
    principal = require_admin_or_scope(request, "models:register")
    require_admin_writes()
    import src.providers as providers
    from src.onboarding_generation import discover_models

    provider_id = providers._canonical_provider(provider_id.strip().lower())
    _require_provider_scope(principal, provider_id)
    if principal is not None and not _ownable_provider(provider_id):
        return _onboarding_refusal(400, "unsupported_provider", "Models can't be added to this provider here")
    if provider_id == databricks_models.PROVIDER:
        if principal is not None:  # it reaches every workspace, whatever the credential's allowlist
            return _onboarding_refusal(403, "unsupported_provider", "Only an admin key lists Databricks workspaces")
        return await _discover_databricks_models()
    config = providers._load_config()
    block = providers._effective_provider_config(config, provider_id)
    if not block:
        return _bad_request(f"provider {provider_id!r} not configured", status=404)
    base_url = block.get("base_url", "")
    if not base_url:
        return _bad_request("provider missing base_url")

    result = await asyncio.to_thread(
        discover_models, base_url, block.get("api_key") or None, block.get("protocol") or "openai",
        block.get("quirks") or (),
    )
    registered: set[str] = set()
    for entry in {id(v): v for v in providers._load_models().values()}.values():
        for key in ("provider_model_id", "omlx_id", "name", "alias"):
            value = entry.get(key)
            if value:
                registered.add(str(value))
    ids = [_upstream_id(provider_id, str(mid)) for mid in result.get("model_ids", [])]
    models = [{"id": mid, "registered": mid in registered} for mid in dict.fromkeys(ids)]
    return {
        "status": result.get("status"),
        "http_status": result.get("http_status"),
        "models": models,
    }


# ── Models a provider lists, added one at a time (docs/adr/0005-models-dev-directory.md) ──


def _ownable_provider(provider_id: str) -> bool:
    """A built-in provider the directory knows, other than the ChatGPT plan (its token must never go upstream
    in a probe) and local runtimes; custom providers have their own add-model path."""
    return provider_id in directory.load_corrections().providers and provider_id != chatgpt_auth.PROVIDER


# A full admin's rows: parentheses keep it apart from every consumer id (auth._PRINCIPAL_ID_RE).
ADMIN_REGISTRANT = "(admin)"


def _registrant(principal) -> str:
    return principal.consumer if principal is not None else ADMIN_REGISTRANT


def _upstream_id(provider: str, model: str) -> str:
    """The id the directory uses: Google's OpenAI-compatible list prefixes its ids with ``models/``."""
    return model.removeprefix("models/") if provider == "google" else model


def _owner_rows() -> list[dict]:
    return [row for row in config_io.load_model_info().get("llm") or []
            if isinstance(row, dict) and isinstance(row.get("registered_by"), str)]


def _maintained(mapped: list, row: dict) -> str | None:
    """The directory row offering the same provider model, when the directory maps one now."""
    provider = str(row.get("provider"))
    wanted = _upstream_id(provider, str(row.get("provider_model_id")))
    # A Databricks model goes by its legacy endpoint name and its Unity name.
    same = (set(databricks_models.twins(wanted)) if provider == databricks_models.PROVIDER else {wanted})
    return next((item.row["name"] for item in mapped if item.row is not None and item.provider == provider
                 and _upstream_id(provider, item.model_id) in same), None)


def _owned_row(principal, name: str) -> dict:
    """The owner row ``name`` that ``principal`` registered (admin: any registered row); 404 or 403 otherwise."""
    row = next((r for r in _owner_rows() if r.get("name") == name), None)
    if row is None:
        raise HTTPException(status_code=404, detail="No model added from a provider's list has that name")
    if principal is not None and row.get("registered_by") != principal.consumer:
        raise HTTPException(status_code=403, detail="Credential did not add this model")
    _require_provider_scope(principal, row.get("provider"))
    return row


def _require_unbound(name: str) -> None:
    if name in profiles.routed_models():
        raise HTTPException(status_code=409, detail="A registered routing profile uses this model")


@router.post("/admin/api/providers/{provider_id}/models")
async def admin_add_provider_model(provider_id: str, request: Request):
    """Add one model a built-in provider lists now and the directory doesn't offer. Body: {model: upstream id}.

    The row gets only the provider's facts (no price or capabilities), a name under the provider's prefix and
    ``registered_by``; it answers a test completion before anything is written."""
    principal = require_admin_or_scope(request, "models:register")
    require_admin_writes()
    import src.providers as providers
    from src.onboarding_generation import discover_models

    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    model = body.get("model") if isinstance(body, dict) else None
    if not isinstance(model, str) or not model.strip() or len(model) > 200:
        return _onboarding_refusal(400, "invalid_model", "Send the provider's model id as model")
    provider_id = providers._canonical_provider(provider_id.strip().lower())
    _require_provider_scope(principal, provider_id)
    if not _ownable_provider(provider_id):
        return _onboarding_refusal(400, "unsupported_provider", "Models can't be added to this provider here")
    model = _upstream_id(provider_id, model.strip())
    if not model:
        return _onboarding_refusal(400, "invalid_model", "Send the provider's model id as model")
    if provider_id == databricks_models.PROVIDER:
        if principal is not None:  # its route reaches every workspace, whatever the credential's allowlist
            return _onboarding_refusal(403, "unsupported_provider", "Only an admin key adds Databricks models")
        return await _add_databricks_model(principal, model)
    block = providers._effective_provider_config(providers._load_config(), provider_id)
    if not block or not block.get("base_url") or not str(block.get("api_key") or "").strip():
        return _onboarding_refusal(409, "provider_not_ready", "Connect this provider first")
    mapped, _, _ = await run_in_threadpool(_directory_mapped)
    offered = _maintained(mapped, {"provider": provider_id, "provider_model_id": model})
    if offered is not None:
        return _onboarding_refusal(409, "in_directory", f"The catalog offers this model as {offered}: turn that on instead")
    if any(catalog_row.get("provider") == provider_id and catalog_row.get("provider_model_id") == model
           for catalog_row in {id(v): v for v in providers._load_models().values()}.values()):
        return _onboarding_refusal(409, "already_added", "This model is already in the catalog")
    listed = await asyncio.to_thread(discover_models, block["base_url"], block.get("api_key"),
                                     block.get("protocol") or "openai", block.get("quirks") or ())
    if model not in {_upstream_id(provider_id, str(found)) for found in listed.get("model_ids") or []}:
        if listed.get("status") != "verified":
            return _onboarding_refusal(502, "listing_failed", f"The provider's model list failed ({listed.get('status')})")
        return _onboarding_refusal(400, "model_not_listed", "The provider doesn't list that model")
    row = directory.owner_row(provider_id, model, directory.load_corrections())
    error = await asyncio.to_thread(directory.smoke_test, row, block)
    if error:
        key = str(block.get("api_key") or "")
        return _onboarding_refusal(400, "upstream_rejected", (error.replace(key, "[redacted]") if key else error)[:500])
    return await _save_owner_row(principal, provider_id, model, row)


async def _save_owner_row(principal, provider_id: str, model: str, row: dict, *, name_from: str | None = None):
    """Write an owner row that answered its test completion, under the provider's prefix."""
    from src import providers

    plan: dict = {}

    def precondition():
        # Again under the lock: a directory sync may have mapped it meanwhile, and the own row would shadow it.
        if _maintained(_directory_mapped()[0], row) is not None:
            raise HTTPException(status_code=409, detail="The catalog offers this model now: turn that on instead")
        taken: set[str] = set()
        for entry in _catalog_rows() + list({id(v): v for v in providers._load_models().values()}.values()):
            try:
                taken.update(entry_routable_ids(entry))
            except ValueError:
                continue
        name = custom_providers.model_name_for(provider_id, name_from or model, taken)
        _require_model_absent(name, row)  # also refuses a retired or hidden name and a federation peer's
        plan["entry"] = {"name": name, **row, "registered_by": _registrant(principal)}

    try:
        _result, reload_error = _apply_registry_mutation(
            lambda: config_io.add_onboarded_models(provider_id, define=None, api_key=None, models=[plan["entry"]]),
            precondition=precondition,
        )
    except HTTPException as exc:
        code = ("already_added" if exc.status_code == 412 else "in_directory" if "catalog offers" in str(exc.detail)
                else "refused")
        return _onboarding_refusal(exc.status_code, code, str(exc.detail))
    except (ValueError, OSError) as exc:
        log.warning("adding %s on %s failed: %s", model, provider_id, exc)
        return _onboarding_refusal(400, "write_failed", "The model couldn't be saved")
    if reload_error is not None:
        log.warning("adding %s on %s was rejected: %s", model, provider_id, reload_error)
        return _onboarding_refusal(400, "reload_rejected", "The catalog didn't accept the model")
    catalogs = await _regenerate_catalogs()
    return {"model": {"name": plan["entry"]["name"], "upstream_id": model}, "catalogs": catalogs}


# ── Databricks workspaces (docs/adr/0006-databricks-directory.md) ──────────

_databricks_lock = asyncio.Lock()


def _reload_after_coverage(previous: bytes | None, *, rollback: bool = True) -> str | None:
    """Load the catalog after workspace coverage changed; a coverage file it rejects is rolled back."""
    with config_write_lock(config_io.CONFIG_PATH):
        error = _reload_registry_transactionally(snapshot_provider_registry())
        if error is not None and rollback:
            databricks_models.restore_coverage(previous)
            log.warning("databricks: catalog rejected the new coverage: %s", error)
    return error


async def _refresh_workspace_tokens() -> None:
    """Refresh the workspaces' OAuth tokens from the CLI cache (never browser sign-in) before testing."""
    from src import providers

    for workspace in databricks_models.workspaces(providers._load_config()):
        try:
            await providers.ensure_fresh_oauth_token(workspace, allow_login=False)
        except Exception as exc:  # noqa: BLE001
            log.warning("databricks: token refresh for %s failed: %s", workspace, exc)


async def _discover_databricks(*, stale_only: bool, clear_failures: bool = False) -> dict:
    """Ask every configured workspace which models it serves (cached sign-in only), then reload."""
    async with _databricks_lock:
        path = databricks_models.coverage_path()
        previous = path.read_bytes() if path.exists() else None
        result = await databricks_models.discover(stale_only=stale_only, clear_failures=clear_failures)
        if result["changed"]:
            result["reload_error"] = await run_in_threadpool(_reload_after_coverage, previous)
            if result["reload_error"] is None:
                result["catalogs"] = await _regenerate_catalogs()
                discovery.refresh()
    return result


async def _discover_databricks_and_test(*, stale_only: bool) -> None:
    """Check stale workspaces, then test new routes and routes whose failure is a day old (no-op without any)."""
    from src import providers

    if not databricks_models.workspaces(providers._load_config()):
        return
    await _discover_databricks(stale_only=stale_only)
    await _smoke_test_and_export(retest_failed=False)


def _registered_ids() -> set[str]:
    from src import providers

    registered: set[str] = set()
    for entry in {id(v): v for v in providers._load_models().values()}.values():
        try:
            registered.update(entry_routable_ids(entry))
        except ValueError:
            continue
    return registered


async def _discover_databricks_models() -> dict:
    """Every model a configured workspace serves, the workspaces serving it, and its directory route."""
    from src import providers

    result = await _discover_databricks(stale_only=False)
    config = providers._load_config()
    mapped, _, _ = await run_in_threadpool(_directory_mapped)
    offered = {item.model_id: item.row["name"] for item in mapped
               if item.row is not None and item.provider == databricks_models.PROVIDER}
    coverage = databricks_models.load_coverage()
    registered = await run_in_threadpool(_registered_ids)
    serving: dict[str, list[str]] = {}
    for workspace in databricks_models.workspaces(config):
        for name in (coverage["workspaces"].get(workspace) or {}).get("served") or ():
            serving.setdefault(name, []).append(workspace)
    models = [{"id": name, "registered": name in registered, "workspaces": found,
               "directory": next((offered[twin] for twin in databricks_models.twins(name) if twin in offered), None)}
              for name, found in sorted(serving.items())]
    checked = [summary for summary in result["workspaces"].values() if not summary.get("error")]
    return {"status": "verified" if checked else ("failed" if result["workspaces"] else "not_configured"),
            "http_status": None, "models": models, "workspaces": result["workspaces"]}


async def _add_databricks_model(principal, model: str):
    """Add a model Databricks workspaces serve that the directory doesn't map: checked on every configured
    workspace, it routes over all that serve it, each answering a test completion first."""
    from src import providers

    if not databricks_models.workspaces(providers._load_config()):
        return _onboarding_refusal(409, "provider_not_ready", "Connect a Databricks workspace first")
    # The listing itself may make this model a maintained directory route.
    result = await _discover_databricks(stale_only=False)
    mapped, _, _ = await run_in_threadpool(_directory_mapped)
    offered = _maintained(mapped, {"provider": databricks_models.PROVIDER, "provider_model_id": model})
    if offered is not None:
        return _onboarding_refusal(409, "in_directory", f"The catalog offers this model as {offered}: turn that on instead")
    if set(databricks_models.twins(model)) & await run_in_threadpool(_registered_ids):
        return _onboarding_refusal(409, "already_added", "This model is already in the catalog")
    config = providers._load_config()
    row = {**directory.owner_row(databricks_models.PROVIDER, model, directory.load_corrections()),
           "pool": databricks_models.AUTO_POOL, "name": model}
    serving = databricks_models.serving(row, config)
    if not serving:
        if result["workspaces"] and all(summary.get("error") for summary in result["workspaces"].values()):
            return _onboarding_refusal(502, "listing_failed", "No Databricks workspace could list its models")
        return _onboarding_refusal(400, "model_not_listed", "No configured Databricks workspace serves that model")
    # An explicit add tests every workspace serving it again, earlier failures included; the results
    # are kept for its pool.
    databricks_models.forget_routes({key for _, _, key in serving})
    async with _smoke_lock:
        await asyncio.to_thread(databricks_models.test_routes, [row], config)
    if not databricks_models.members(row, config):
        failures = [record.get("error") for key, record in databricks_models.load_coverage()["routes"].items()
                    if not record.get("ok") and key.split("|")[1] in databricks_models.twins(model)]
        return _onboarding_refusal(400, "upstream_rejected",
                                   (failures[0] if failures else "No workspace answered a test completion")[:500])
    row.pop("name")
    core = model.removeprefix("system.ai.").removeprefix("databricks-")
    return await _save_owner_row(principal, databricks_models.PROVIDER, model, row, name_from=core)


@router.get("/admin/api/databricks")
async def admin_databricks_status(request: Request):
    """Configured Databricks workspaces, what each was last seen serving, and each Databricks route's pool."""
    require_admin_or_scope(request, "catalog:manage")
    from src import providers

    def build() -> dict:
        rows = list({id(v): v for v in providers._load_models().values()}.values())
        config = providers._load_config()
        mapped, _, _ = _directory_mapped()
        ids = {item.model_id for item in mapped if item.row is not None and item.provider == databricks_models.PROVIDER}
        return {**databricks_models.status(config, rows), "unmapped": databricks_models.unmapped(config, ids)}

    return await run_in_threadpool(build)


@router.post("/admin/api/databricks/discover")
async def admin_databricks_discover(request: Request):
    """Ask every configured workspace which models it serves now, then test new routes."""
    require_admin_or_scope(request, "catalog:manage")
    require_admin_writes()
    result = await _discover_databricks(stale_only=False, clear_failures=True)
    await _smoke_test_and_export(retest_failed=False)
    return result


@router.get("/admin/api/models/registered")
async def admin_registered_models(request: Request):
    """Models added from a provider's list by this credential's consumer (admin: all), and the directory row
    that now offers each, if any."""
    principal = require_admin_or_scope(request, "models:register")

    def build() -> dict:
        mapped, _, _ = _directory_mapped()
        return {"models": [
            {"name": row.get("name"), "provider": row.get("provider"), "provider_model_id": row.get("provider_model_id"),
             "display_name": row.get("display_name"), "registered_by": row.get("registered_by"),
             "maintained": _maintained(mapped, row)}
            for row in _owner_rows()
            if principal is None or (row.get("registered_by") == principal.consumer
                                     and canonical_provider(str(row.get("provider"))) in
                                     {canonical_provider(p) for p in principal.providers})]}

    return await run_in_threadpool(build)


@router.post("/admin/api/models/{model_name}/maintained")
async def admin_switch_to_maintained(model_name: str, request: Request):
    """Replace a model added from a provider's list with the directory row now offering it: turn that row on and
    remove this one, in one change (the owner row would otherwise shadow it). Returns {name: the directory row}."""
    import src.providers as providers

    principal = require_admin_or_scope(request, "models:register")
    require_admin_writes()
    row = _owned_row(principal, model_name)
    _require_unbound(model_name)
    mapped, _, _ = await run_in_threadpool(_directory_mapped)
    twin = next((item.row for item in mapped if item.row is not None and item.row["name"] == _maintained(mapped, row)), None)
    if twin is None:
        return _onboarding_refusal(409, "not_in_directory", "The catalog doesn't offer this model yet")
    config = providers._load_config()
    if twin.get("pool") == databricks_models.AUTO_POOL:
        # The directory row answers before the working row goes: a refusing one would leave nothing that works.
        async with _smoke_lock:
            await _refresh_workspace_tokens()
            changed = await asyncio.to_thread(databricks_models.test_routes, [twin], providers._load_config())
        if changed:
            await run_in_threadpool(_reload_after_coverage, None, rollback=False)
        error = None if databricks_models.members(twin, providers._load_config()) else \
            "No Databricks workspace serving it answered its test completion"
    else:
        block = providers._effective_provider_config(config, str(twin["provider"]))
        if not block or not block.get("base_url") or not str(block.get("api_key") or "").strip():
            return _onboarding_refusal(409, "provider_not_ready", "Connect this provider first")
        # The directory row answers before the working row goes: a refusing one would leave nothing that works.
        error = await asyncio.to_thread(directory.smoke_test, twin, block)
    if error:
        log.warning("switching %s to %s: its test completion failed: %s", model_name, twin["name"], error)
        return _onboarding_refusal(409, "maintained_failed", "The catalog's version didn't answer its test; the model you added stays")
    plan: dict = {}

    def precondition():
        current = _owned_row(principal, model_name)
        _require_unbound(model_name)
        if _maintained(_directory_mapped()[0], current) != twin["name"]:
            raise HTTPException(status_code=409, detail="The catalog changed; try again")
        plan["twin"] = twin["name"]

    def mutate():
        config_io.delete_model(model_name)
        chosen = directory.settings(config_io.load_config_full())["models"]
        result = config_io.update_directory_settings({"models": sorted({*chosen, plan["twin"]})})
        # Hidden, its provider not ready, or its ids taken by a higher-ranked route: keep the own row instead.
        if plan["twin"] not in {row["name"] for row in config_io.loaded_shipped_rows()}:
            raise ValueError("The catalog can't load that model now; the model you added stays")
        return result

    try:
        _result, reload_error = _apply_registry_mutation(mutate, precondition=precondition)
    except ValueError as exc:
        return _onboarding_refusal(400, "not_loadable", str(exc))
    if reload_error is not None:
        log.warning("switching %s to %s was rejected: %s", model_name, plan.get("twin"), reload_error)
        return _onboarding_refusal(400, "reload_rejected", "The catalog didn't accept the change")
    catalogs = await _regenerate_catalogs()
    _spawn(_smoke_test_and_export(retest_failed=False))
    return {"name": plan["twin"], "catalogs": catalogs}


# ── models.dev directory (docs/adr/0005-models-dev-directory.md) ────────────

DIRECTORY_CHECK_SECONDS = 3600.0
DIRECTORY_FIRST_CHECK_SECONDS = 60.0


def _directory_mapped() -> tuple[list, dict | None, str]:
    snapshot, origin = directory.load_snapshot()
    if snapshot is None:
        return [], None, origin
    from src import providers

    mapped = directory.map_snapshot(snapshot, directory.load_corrections(), config=providers._load_config(),
                                    coverage=databricks_models.load_coverage())
    return mapped, snapshot, origin


def _loaded_routes() -> set[tuple[str, str]]:
    import src.providers as providers

    return {(str(entry.get("provider")), str(entry.get("provider_model_id")))
            for entry in {id(v): v for v in providers._load_models().values()}.values()}


@router.get("/admin/api/directory")
async def admin_directory_status(request: Request):
    """Directory sync state, snapshot and model lines with their current models."""
    principal = require_admin_or_scope(request, "catalog:manage")
    import src.providers as providers

    def build() -> dict:
        mapped, snapshot, origin = _directory_mapped()
        current = directory.current_models(mapped)
        names = {canonical: lab.get("name") for canonical, lab in ((snapshot or {}).get("labs") or {}).items()
                 if lab.get("name")}
        offered: dict[str, set[str]] = {}
        for item in mapped:
            if item.row is not None:
                offered.setdefault(item.canonical, set()).add(item.provider)
        config = providers._load_config()
        corrections = directory.load_corrections()
        found = shipped.layer(config, include_packs=False)
        followed = set(directory.default_lines(mapped, current, snapshot or {}, corrections))
        owner = directory.settings(config)
        followed |= {line for line, on in owner["lines"].items() if on}
        followed -= {line for line, on in owner["lines"].items() if not on}
        return {
            "settings": owner,
            "recommendations": (recommendations.view(config, providers.effective_model_inventory())
                                if principal is None else None),
            "ranking": directory.ranking(config, corrections),
            "default_ranking": list(corrections.ranking),
            "provider_policy": directory.provider_policy(config),
            "providers": [{"id": provider, "display_name": facts["display_name"],
                           "ready": provider in directory.ready_providers(config, corrections, shipped.provider_ready)
                           or (bool(facts.get("workspaces")) and bool(databricks_models.workspaces(config)))}
                          for provider, facts in corrections.providers.items()],
            "loaded": sorted(row["name"] for row in found.entries
                             if (row.get("origin") or {}).get("profile") == "models.dev"),
            "retired": {name: successor for name, successor in sorted(found.retired.items())},
            "state": {key: value for key, value in directory.load_state().items() if key not in ("holds", "smoke")},
            "holds": [{key: value for key, value in hold.items() if key != "fingerprint"}
                      for hold in (directory.load_state().get("holds") or {}).values()],
            "smoke_failures": {name: record for name, record in (directory.load_state().get("smoke") or {}).items()
                               if not record.get("ok")},
            "snapshot": {
                "origin": origin,
                "fetched_at": (snapshot or {}).get("fetched_at"),
                "models": directory.model_count(snapshot or {}),
                "offered": sum(1 for item in mapped if item.row is not None),
            },
            "lines": [{"line": line, "current": canonical, "current_name": names.get(canonical, canonical),
                       "label": directory.line_label(names.get(canonical, canonical)),
                       "providers": sorted(offered.get(canonical, ())),
                       "followed": line in followed, "owner": owner["lines"].get(line)}
                      for line, canonical in sorted(current.items())],
        }

    return await run_in_threadpool(build)


@router.get("/admin/api/directory/models")
async def admin_directory_models(request: Request):
    """Browse directory models with the catalog row each maps to (read-only)."""
    require_admin_or_scope(request, "catalog:manage")
    query = request.query_params
    try:
        limit = max(1, min(int(query.get("limit", "100")), 1000))
        offset = max(0, int(query.get("offset", "0")))
    except ValueError:
        return _bad_request("limit and offset must be integers")
    filters = {key: query.get(key) for key in ("provider", "lab", "line") if query.get(key)}
    search = (query.get("q") or "").strip().lower()
    offered_only = query.get("offered") in ("1", "true")

    def build() -> dict:
        mapped, _, _ = _directory_mapped()
        current = set(directory.current_models(mapped).values())
        loaded = _loaded_routes()
        items = []
        for item in mapped:
            if any(getattr(item, key) != value for key, value in filters.items()):
                continue
            if offered_only and item.row is None:
                continue
            if search and search not in f"{item.model_id} {item.canonical} {item.line}".lower():
                continue
            items.append({
                "provider": item.provider, "model_id": item.model_id, "canonical": item.canonical,
                "lab": item.lab, "line": item.line, "release_date": item.release_date,
                "status": item.status or None, "offered": item.row is not None, "skipped": item.skipped,
                "notes": list(item.notes), "current": item.canonical in current,
                "loaded": (item.provider, item.model_id) in loaded, "row": item.row,
            })
        items.sort(key=lambda entry: (entry["release_date"], entry["canonical"]), reverse=True)
        return {"total": len(items), "offset": offset, "models": items[offset:offset + limit]}

    return await run_in_threadpool(build)


@router.post("/admin/api/recommendations")
async def admin_recommendation(request: Request):
    """Promote a route for all following apps. A consumer must not change another app's defaults."""
    require_admin_auth(request)
    require_admin_writes()
    try:
        body = await request.json()
    except ValueError:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict) or not body or body.keys() - set(recommendations.SLOTS):
        return _bad_request("Select at least one known default.")
    for change in body.values():
        if (not isinstance(change, dict) or set(change) != {"model", "expected"}
                or any(v is not None and not isinstance(v, str) for v in change.values())):
            return _bad_request("Provide the model and expected current model for each default.")
    try:
        result, error = _apply_registry_mutation(lambda: config_io.update_recommendations(body))
    except ValueError as exc:
        return _bad_request(str(exc), status=409)
    if error:
        return _bad_request(f"Could not save recommendation: {error}", status=409)
    return result


@router.put("/admin/api/directory/settings")
async def admin_directory_settings(request: Request):
    """Change directory settings: sync, followed lines, turned-on models, ranking, policy."""
    require_admin_or_scope(request, "catalog:manage")
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict):
        return _bad_request("Settings must be an object")
    from src import providers

    try:
        config_io.update_directory_settings(body, dry_run=True)
    except ValueError as exc:
        return _bad_request(str(exc))
    if (body.get("models") is not None or body.get("lines") is not None) and \
            databricks_models.workspaces(providers._load_config()):
        try:  # a Databricks model turned on is checked on every workspace
            await _discover_databricks(stale_only=False)
        except Exception as exc:  # noqa: BLE001 — the settings change never depends on a workspace
            log.warning("databricks: coverage check before a settings change failed: %s", exc)
    try:
        result, reload_error = _apply_registry_mutation(lambda: config_io.update_directory_settings(body))
    except ValueError as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    catalogs = await _regenerate_catalogs()
    _spawn(_smoke_test_and_export(retest_failed=False))
    return {"settings": result, "catalogs": catalogs}


def _directory_entries() -> list[dict]:
    """The catalog entries loaded from the directory (shipped rows of the models.dev profile)."""
    import src.providers as providers

    return [entry for entry in {id(v): v for v in providers._load_models().values()}.values()
            if (entry.get("origin") or {}).get("profile") == "models.dev"]


def _sync_directory() -> dict:
    """Sync models.dev and load the result; a snapshot the catalog rejects is rolled back."""
    path = directory.snapshot_path()
    with config_write_lock(config_io.CONFIG_PATH):
        previous = path.read_bytes() if path.exists() else None
        # A Databricks fallback takes its metadata from the lab's entry, not a snapshot row of its own.
        protect = set()
        for entry in _directory_entries():
            source = entry["origin"].get("lab_metadata")
            provider, model_id = source.split("/", 1) if source else (entry["provider"], entry["provider_model_id"])
            protect.add((provider, model_id))
        state = directory.sync(protect=protect)
        if not state.get("changed"):
            return state
        error = _reload_registry_transactionally(snapshot_provider_registry())
        if error is not None:
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(previous)
            state = directory.record_error(f"catalog rejected the snapshot: {error}")
    return state


def _smoke_test_directory(retest_failed: bool) -> bool:
    """Test each loaded directory route not yet tested (and failed ones when asked); reload when a
    route started or stopped failing. True when the catalog changed."""
    import src.providers as providers

    config = providers._load_config()
    smoke = directory.load_state().get("smoke") or {}
    # A Databricks route is tested per workspace and joins the model's pool when it answers; one that
    # fails leaves only that workspace out.
    pools_changed = databricks_models.test_routes(
        list({id(v): v for v in providers._load_models().values()}.values()), config)
    results = {}
    for entry in _directory_entries():
        # The ChatGPT plan has no key to check: its sign-in state is its availability, and it runs
        # only through the Responses translation (src/chatgpt_responses.py).
        if entry.get("provider") == chatgpt_auth.PROVIDER or entry.get("pool") == databricks_models.AUTO_POOL:
            continue
        if directory.needs_smoke_test(entry, smoke, retest_failed=retest_failed):
            provider_config = providers._effective_provider_config(config, str(entry["provider"]))
            error = directory.smoke_test(entry, provider_config)
            results[entry["name"]] = (directory.smoke_key(entry), error)
            if error:
                log.warning("directory: %s failed its test completion: %s", entry["name"], error)
    smoke_changed = bool(results) and directory.record_smoke(results)
    if not (pools_changed or smoke_changed):
        return False
    with config_write_lock(config_io.CONFIG_PATH):
        error = _reload_registry_transactionally(snapshot_provider_registry())
    if error is not None:
        log.warning("directory: reload after test completions failed: %s", error)
        return False
    return True


_smoke_lock = asyncio.Lock()


async def _smoke_test_and_export(retest_failed: bool) -> None:
    async with _smoke_lock:  # one test pass at a time: no route is tested (and paid for) twice
        await _refresh_workspace_tokens()
        changed = await run_in_threadpool(_smoke_test_directory, retest_failed)
    await _check_sol()
    if changed:
        await _regenerate_catalogs()
        discovery.refresh()


async def _check_sol() -> None:
    async with _smoke_lock:
        try:
            async with asyncio.timeout(45):
                # Raw directory rows have no availability or sign-in state.
                inventory = await run_in_threadpool(effective_model_inventory)
                passed = await recommendations.test_new_sol(inventory)
            if passed:
                with config_write_lock(config_io.CONFIG_PATH):
                    directory.record_smoke(passed)
        except Exception as exc:  # a probe must not fail a sync or log credentials
            log.warning("Sol recommendation test deferred: %s", type(exc).__name__)


def _plan_changed() -> None:
    if chatgpt_auth.access_token():
        _spawn(_check_sol())


chatgpt_auth.on_change(_plan_changed)


async def _sync_directory_and_export() -> dict:
    state = await run_in_threadpool(_sync_directory)
    if state.get("changed") and not state.get("error"):
        state["catalogs"] = await _regenerate_catalogs()
        discovery.refresh()
    await _discover_databricks(stale_only=False)
    if not state.get("error"):
        await _smoke_test_and_export(retest_failed=True)
    return state


@router.post("/admin/api/directory/holds/{hold_id:path}")
async def admin_directory_hold(hold_id: str, request: Request):
    """Approve (``{"approve": true}``) or reject (``false``) a held directory change."""
    require_admin_or_scope(request, "catalog:manage")
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict) or not isinstance(body.get("approve"), bool):
        return _bad_request('Body must be {"approve": true} or {"approve": false}')
    try:
        result, reload_error = _apply_registry_mutation(
            lambda: directory.resolve_hold(hold_id, body["approve"]),
            extra_paths=lambda: [directory.snapshot_path(), directory.state_path()],
        )
    except KeyError:
        return _bad_request(f"No held change {hold_id!r}", status=404)
    except directory.DirectoryError as exc:
        return _bad_request(str(exc), status=409)
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    catalogs = await _regenerate_catalogs()
    if body["approve"]:
        _spawn(_smoke_test_and_export(retest_failed=False))
    return {"hold": {key: value for key, value in result.items() if key != "fingerprint"}, "catalogs": catalogs}


@router.post("/admin/api/directory/sync")
async def admin_directory_sync(request: Request):
    """Sync the models.dev directory now."""
    require_admin_or_scope(request, "catalog:manage")
    require_admin_writes()
    return await _sync_directory_and_export()


async def watch_directory(check_seconds: float = DIRECTORY_CHECK_SECONDS,
                          first_check_seconds: float = DIRECTORY_FIRST_CHECK_SECONDS) -> None:
    """Sync the models.dev directory once a day unless the owner turned it off."""
    import src.providers as providers

    await asyncio.sleep(first_check_seconds)
    try:
        await _discover_databricks(stale_only=True)  # a workspace added, changed or unchecked for a day
        await _smoke_test_and_export(retest_failed=False)  # routes a release or restart newly loads
    except Exception as exc:  # noqa: BLE001
        log.warning("directory test completions failed: %s", exc)
    while True:
        try:
            await _discover_databricks_and_test(stale_only=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("databricks coverage check failed: %s", exc)
        try:
            if (directory.settings(providers._load_config())["sync"] == "daily"
                    and directory.sync_due(directory.load_state())):
                state = await _sync_directory_and_export()
                log.info("directory sync: %s", "failed: " + state["error"] if state.get("error")
                         else ("updated" if state.get("changed") else "unchanged"))
        except Exception as exc:  # noqa: BLE001 — the watcher must outlive any one sync
            log.warning("directory sync check failed: %s", exc)
        await asyncio.sleep(check_seconds)


# ── Model management (writeable) ────────────────────────────────────────────


@router.post("/admin/api/models/{model_name}/preview")
async def admin_preview_model(model_name: str, request: Request):
    """Dry-run a model upsert: validate + resolve routing without writing.

    Accepts the same body as the upsert endpoint. Returns the normalized
    entry, validation issues, routable-id clashes with other models, and the
    provider route (pool members + which are usable) the entry would take.
    """
    require_admin_auth(request)
    require_admin_writes()
    from src.catalog import (
        entry_routable_ids,
        normalize_thinking_capabilities,
        validate_client_metadata,
        validate_pricing_policy,
    )
    import src.providers as providers

    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")

    name = (model_name or "").strip()
    issues: list[str] = []
    entry: dict = {"name": name}
    if not name:
        issues.append("model name is required")
    provider = (body.get("provider") or "").strip().lower()
    if not provider:
        issues.append("provider is required")
    else:
        entry["provider"] = provider
    for field in ("provider_model_id", "omlx_id", "alias", "context",
                  "max_output_tokens", "thinking", "thinking_levels",
                  "thinking_format", "desc", "pool", "quirks", "display_name",
                  "family", "base_model"):
        value = body.get(field)
        if value is not None and value != "":
            entry[field] = value
    if provider and provider not in {"local", "omlx", "mlx"} and not entry.get("provider_model_id"):
        issues.append("provider_model_id is required")
    if provider in {"local", "omlx", "mlx"} and not entry.get("omlx_id") and not entry.get("provider_model_id"):
        issues.append("omlx_id or provider_model_id is required for local/oMLX models")
    # Mirror config_io._apply_pricing_update: 'unmetered' is the only stored
    # marker; 'metered' keeps numeric pricing; 'unknown' stores neither.
    pricing_status = (body.get("pricing_status") or "").strip().lower()
    if pricing_status == "unmetered":
        entry["pricing_status"] = "unmetered"
    elif body.get("pricing") is not None and pricing_status != "unknown":
        entry["pricing"] = body["pricing"]
    if body.get("vision") is not None:
        entry["vision"] = bool(body["vision"])
    if body.get("zdr") is not None:
        entry["zdr"] = body["zdr"]

    try:
        validate_pricing_policy(entry)
        validate_client_metadata(entry)
        entry.update(normalize_thinking_capabilities(entry))
    except ValueError as exc:
        issues.append(str(exc))

    # Routable-id clashes with *other* catalog entries.
    clashes: list[dict] = []
    try:
        candidate_ids = entry_routable_ids(entry)
    except ValueError as exc:
        candidate_ids = []
        issues.append(str(exc))
    models = providers._load_models()
    for rid in candidate_ids:
        existing = models.get(rid)
        if existing is not None and existing.get("name") != name:
            clashes.append({"id": rid, "model": existing.get("name")})

    # Provider route the entry would take.
    config = providers._load_config()
    route: list[dict] = []
    if provider:
        for member in providers._pool_members(entry, config):
            member_config = providers._effective_provider_config(config, member)
            usable = bool(
                member_config.get("base_url")
                and member_config.get("api_key")
                and member_config.get("enabled") is not False
            )
            reason = None
            if not member_config:
                reason = "not configured"
            elif member_config.get("enabled") is False:
                reason = "disabled"
            elif not member_config.get("base_url"):
                reason = "missing base_url"
            elif not member_config.get("api_key"):
                reason = "missing api_key"
            route.append({"provider": member, "usable": usable, "reason": reason})
    routable = not issues and not clashes and any(m["usable"] for m in route)

    return {
        "ok": not issues and not clashes,
        "routable": routable,
        "issues": issues,
        "clashes": clashes,
        "route": route,
        "routable_ids": candidate_ids,
        "entry": {k: v for k, v in entry.items() if k != "api_key"},
        "exists": any(m.get("name") == name for m in {id(v): v for v in models.values()}.values()),
    }


def _require_model_absent(model_name: str, body: dict) -> None:
    """Reject identifier collisions using fresh files under the mutation lock."""
    from src.catalog import entry_routable_ids

    candidate = {key: body.get(key) for key in ("alias", "provider_model_id", "omlx_id")}
    candidate["name"] = model_name.strip()
    candidate_ids = set(entry_routable_ids(candidate))
    # A federation peer's namespace is reserved: a local model with that id
    # would silently take over every client's requests for the imported route.
    peers = getattr(federation.manager().config, "peers", None) or {}
    if any(rid.split("/", 1)[0] in peers for rid in candidate_ids if "/" in rid):
        raise HTTPException(status_code=409, detail="Model identifier is reserved by a federation peer")
    # Inspect both sources before catalog merging can hide a canonical name or
    # alias. Do not use the process-local registry cache: another writer may
    # have changed the files while this request was waiting for the lock.
    entries = [
        *config_io.load_model_info().get("llm", []),
        *config_io.load_config_full().get("models", []),
        *config_io.loaded_shipped_rows(),
    ]
    for entry in entries:
        if candidate_ids.intersection(entry_routable_ids(entry)):
            raise HTTPException(status_code=412, detail="Model identifier already exists")
    # Re-creating a hidden or retired name would unhide or pin it: an owner decision, not a create.
    if candidate_ids.intersection(config_io.reserved_names()):
        raise HTTPException(status_code=412, detail="Model identifier is hidden or retired; only a full update can restore it")


@router.put("/admin/api/models/{model_name}")
@router.post("/admin/api/models/{model_name}")
async def admin_upsert_model(model_name: str, request: Request):
    """Create or update a model entry in model-info.json.

    Body fields: provider, provider_model_id (or omlx_id for local/oMLX),
    alias, context, max_output_tokens, thinking, thinking_levels, thinking_format, vision,
    quirks, system_instruction, pricing, pricing_status, desc, display_name, zdr,
    family, base_model, spot_of, enabled.
    Writes the live catalog and optional machine-local mirror; reloads registry.
    If-None-Match: * requires all candidate identifiers to be unused (412 on
    collision). Other If-None-Match values are unsupported (400); omission is upsert
    only for POST. PUT always requires create-only preconditions so older gateways
    lacking this method fail closed rather than ignoring an unknown header.
    A scoped credential may only create models for its allowlisted providers.
    """
    principal = require_admin_or_scope(request, "models:register")
    require_admin_writes()
    preconditions = request.headers.getlist("if-none-match")
    if principal is not None and not preconditions:
        return _bad_request("Scoped credentials may only register new models (If-None-Match: *)", status=403)
    if request.method == "PUT" and not preconditions:
        return _bad_request("PUT model registration requires If-None-Match: *", status=428)
    if request.method == "PUT" and "if-match" in request.headers:
        return _bad_request("If-Match is not supported for create-only model registration")
    if preconditions and (len(preconditions) != 1 or preconditions[0].strip(" \t") != "*"):
        return _bad_request("Only If-None-Match: * is supported")
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict):
        return _bad_request("Model configuration must be an object")
    _require_provider_scope(principal, body.get("provider"))
    def mutate_model():
        result = config_io.upsert_model(model_name, **body)
        if "enabled" in body:
            enabled_result = config_io.set_model_enabled(model_name, bool(body["enabled"]))
            result["enabled"] = enabled_result["enabled"]
            result["written_to"] = list(dict.fromkeys([
                *result.get("written_to", []),
                *enabled_result.get("written_to", []),
            ]))
        return result

    try:
        result, reload_error = _apply_registry_mutation(
            mutate_model,
            precondition=(lambda: _require_model_absent(model_name, body)) if preconditions else None,
        )
    except ValueError as exc:
        return _bad_request(str(exc))
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    result["reloaded"] = True
    result["catalogs"] = await _regenerate_catalogs()
    return result


@router.delete("/admin/api/models/{model_name}")
async def admin_delete_model(model_name: str, request: Request):
    """Remove a model entry by name. A models:register credential may remove only a model its consumer added
    from a provider's list, and none a registered routing profile uses."""
    principal = require_admin_or_scope(request, "models:register")
    require_admin_writes()

    def precondition():
        if principal is not None:
            _owned_row(principal, model_name)
            _require_unbound(model_name)

    try:
        result, reload_error = _apply_registry_mutation(
            lambda: config_io.delete_model(model_name), precondition=precondition,
        )
    except KeyError as exc:
        return _bad_request(str(exc), status=404)
    if reload_error is not None:
        if principal is not None:
            log.warning("removing %s was rejected: %s", model_name, reload_error)
            return _bad_request("The catalog didn't accept the change")
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    result["catalogs"] = await _regenerate_catalogs()
    return result


@router.post("/admin/api/models/{model_name}/review")
async def admin_review_model_override(model_name: str, request: Request):
    """Resolve a migrated override flagged for review (ADR 0002 R5).

    Body: {"keep": true} keeps the owner's differing fields as an override;
    {"keep": false} discards them so the shipped values apply.
    """
    require_admin_auth(request)
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict) or not isinstance(body.get("keep"), bool):
        return _bad_request('Body must be {"keep": true} or {"keep": false}')
    try:
        result, reload_error = _apply_registry_mutation(
            lambda: config_io.resolve_override_review(model_name, keep=body["keep"])
        )
    except KeyError as exc:
        return _bad_request(str(exc), status=404)
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    result["catalogs"] = await _regenerate_catalogs()
    return result


@router.post("/admin/api/models/{model_name}/enable")
async def admin_enable_model(model_name: str, request: Request):
    require_admin_auth(request)
    require_admin_writes()
    try:
        result, reload_error = _apply_registry_mutation(
            lambda: config_io.set_model_enabled(model_name, True)
        )
    except KeyError as exc:
        return _bad_request(str(exc), status=404)
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    return result


@router.post("/admin/api/models/{model_name}/disable")
async def admin_disable_model(model_name: str, request: Request):
    require_admin_auth(request)
    require_admin_writes()
    try:
        result, reload_error = _apply_registry_mutation(
            lambda: config_io.set_model_enabled(model_name, False)
        )
    except KeyError as exc:
        return _bad_request(str(exc), status=404)
    if reload_error is not None:
        return _bad_request(f"Provider registry update rejected: {reload_error}")
    return result


# ── Packaged onboarding profiles (additive) ─────────────────────────────────

_ONBOARDING_SCOPES = ("providers:manage", "models:register")


def _require_onboarding_access(request: Request):
    """A full admin, or a scoped credential holding both management grants."""
    principal = require_admin_or_scope(request, *_ONBOARDING_SCOPES)
    if principal is not None and not principal.permissions.issuperset(_ONBOARDING_SCOPES):
        raise HTTPException(status_code=403, detail="Consumer credential is not authorized for this admin action")
    return principal


def _onboarding_refusal(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": message, "code": code})


def _profile_endpoint_state(profile: dict, config: dict) -> tuple[dict, bool]:
    """The provider's effective config and whether it is the profile's endpoint."""
    import src.providers as providers

    wanted = profile["provider"]
    effective = providers._effective_provider_config(config, canonical_provider(wanted["id"]))
    current_url = str(effective.get("base_url") or "").rstrip("/")
    matches = (
        current_url == str(wanted["base_url"]).rstrip("/")
        and (effective.get("protocol") or "openai") == wanted.get("protocol", "openai")
    )
    return effective, matches


def _plan_profile_apply(profile: dict, api_key: str | None) -> dict:
    """Decide an additive apply from fresh files; raise OnboardingConflict to refuse.

    A provider may be defined only when it is missing, and only with the
    reviewed profile's endpoint. Existing providers and models are never moved.
    """
    import src.providers as providers

    provider_id = str(profile["provider"]["id"])
    config = config_io.load_config_full()
    location = providers._find_provider_location(config, canonical_provider(provider_id))
    if location is not None and isinstance(location[2], dict) and location[2].get("enabled") is False:
        raise onboarding.OnboardingConflict(
            "provider_disabled", f"provider {provider_id!r} is turned off; only a full admin can turn it on",
        )
    if location is not None and (
        location[:2] != ("providers", provider_id)
        or not isinstance(location[2], dict)
        or location[2].get("managed_by") in (config_io.LOCAL_AI_MANAGED, config_io.MEDIA_MANAGED)
    ):
        raise onboarding.OnboardingConflict(
            "provider_conflict",
            f"provider {provider_id!r} is defined in a way only a full admin can change",
        )
    effective, matches = _profile_endpoint_state(profile, config)
    if (effective.get("base_url") or effective.get("protocol")) and not matches:
        raise onboarding.OnboardingConflict(
            "provider_conflict",
            f"provider {provider_id!r} is configured with a different endpoint or protocol than this profile",
        )
    define = None
    if not effective.get("base_url"):
        define = {
            "base_url": str(profile["provider"]["base_url"]).rstrip("/"),
            "protocol": profile["provider"].get("protocol", "openai"),
        }
        if location is None:
            define["enabled"] = True
    # A curated profile's models are never copied: they load by reference (ADR 0002).
    to_add, present = ([], []) if profile.get("auto_add") else onboarding.plan_additive_models(
        profile, {"llm": [*config_io.load_model_info().get("llm", []), *config_io.loaded_shipped_rows()]},
        config.get("models"),
    )
    overrides = config.get("model_overrides") or {}
    for name in [model["name"] for model in profile["models"]]:
        if isinstance(overrides.get(name), dict) and overrides[name].get("enabled") is False:
            raise onboarding.OnboardingConflict(
                "model_disabled", f"model {name!r} is turned off; only a full admin can turn it on",
            )
    # A federation peer's namespace is reserved, as for create-only registration.
    peers = getattr(federation.manager().config, "peers", None) or {}
    for model in to_add:
        if any(rid.split("/", 1)[0] in peers for rid in entry_routable_ids(model) if "/" in rid):
            raise onboarding.OnboardingConflict(
                "model_conflict", f"model {model['name']!r} uses an identifier reserved by a federation peer",
            )
    current_key = str(effective.get("api_key") or "").strip()
    return {
        "provider": provider_id,
        "define": define,
        "key": api_key if api_key is not None else current_key,
        "store_key": api_key if api_key is not None and api_key != current_key else None,
        "to_add": to_add,
        "present": present,
    }


def _catalog_names(*, shipped_only: bool = False) -> list[str]:
    """Model names the live registry loads, in catalog order (optionally only shipped ones)."""
    import src.providers as providers

    return [
        entry["name"] for entry in {id(v): v for v in providers._load_models().values()}.values()
        if not shipped_only or (entry.get("origin") or {}).get("layer") == "shipped"
    ]


def migrate_catalog() -> dict:
    """Retire copied curated rows in favour of the shipped layer (ADR 0002); runs at startup.

    First, once per install, local AI models the owner deleted before they
    loaded from the release stay deleted (:func:`src.local_runtime.adopt_catalog_layer`).

    This is the gateway's own upgrade, not an admin write, so it runs with admin
    writes off too; files are backed up and a rejected reload restores them.
    """
    import src.providers as providers
    from src import local_runtime

    try:
        if local_runtime.catalog_adoption_pending():
            # This release loads local AI's model itself; keep a model the owner deleted deleted.
            hidden, reload_error = _apply_registry_mutation(local_runtime.adopt_catalog_layer)
            if reload_error is not None:
                log.warning("local AI catalog adoption rolled back: %s", reload_error)
            else:
                local_runtime.mark_catalog_layer()
                if hidden:
                    log.info("local AI models the owner had deleted stay hidden: %s", hidden)
    except Exception as exc:  # noqa: BLE001 — never block the shipped-layer migration below
        log.warning("local AI catalog adoption failed: %s", exc)
    # Only release rows: a consumer pack must never be able to remove an owner row.
    layer = shipped.layer(providers._load_config(), include_packs=False)
    loaded = {row["name"]: {k: v for k, v in row.items() if k != "origin"} for row in layer.entries}
    if not config_io.shipped_migration_pending(loaded):
        return {}
    result, reload_error = _apply_registry_mutation(
        lambda: config_io.migrate_to_shipped_layer(loaded, layer.names),
        extra_paths=lambda: [config_io.auto_add_state_path()],
    )
    if reload_error is not None:
        log.warning("catalog migration rolled back: %s", reload_error)
        return {}
    if result:
        log.info("catalog migrated to the shipped layer: %s", result)
    return result


@router.get("/admin/api/onboarding/profiles")
async def admin_onboarding_profiles(request: Request):
    """Reviewed onboarding profiles packaged with this release (no secrets or paths).

    A scoped credential sees only profiles for its allowlisted providers.
    """
    principal = _require_onboarding_access(request)
    import src.providers as providers

    config = providers._load_config()
    models = providers._load_models()
    allowed = None if principal is None else {canonical_provider(p) for p in principal.providers}
    rows = []
    for profile_id, profile in onboarding.packaged_profiles().items():
        provider_id = str(profile["provider"]["id"])
        if allowed is not None and canonical_provider(provider_id) not in allowed:
            continue
        effective, matches = _profile_endpoint_state(profile, config)
        applied = True
        for model in profile["models"]:
            entry = models.get(model["name"])
            if (
                entry is None
                or entry.get("name") != model["name"]
                or canonical_provider(entry.get("provider")) != canonical_provider(model["provider"])
                or entry.get("provider_model_id") != model["provider_model_id"]
            ):
                applied = False
        rows.append({
            "id": profile_id,
            "provider": provider_id,
            "provider_display_name": str(profile["provider"].get("display_name") or provider_id),
            "auto_add": bool(profile.get("auto_add")),
            "models": [model["name"] for model in profile["models"]],
            "model_details": [
                {"name": model["name"], "display_name": str(model.get("display_name") or model["name"]),
                 "zero_data_retention": model.get("zdr") is True, "base_model": model.get("base_model")}
                for model in profile["models"]
            ],
            "provider_defined": matches,
            "has_api_key": bool(effective.get("api_key")),
            "applied": applied,
            # "chatgpt": connected by signing in (/admin/api/chatgpt), never by a key.
            "auth": profile["provider"].get("auth") or "api_key",
        })
    return {"profiles": rows}


def _require_chatgpt_access(request: Request):
    """An admin (None) or a manager scoped to the chatgpt provider."""
    principal = _require_onboarding_access(request)
    _require_provider_scope(principal, chatgpt_auth.PROVIDER)
    return principal


def _chatgpt_refusal(exc: chatgpt_auth.ChatGPTAuthError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": str(exc), "code": exc.code})


@router.get("/admin/api/chatgpt")
async def admin_chatgpt_status(request: Request):
    """Whether the owner's ChatGPT plan is signed in (src/chatgpt_auth.py); never a token."""
    _require_chatgpt_access(request)
    return chatgpt_auth.status()


@router.post("/admin/api/chatgpt/sign-in")
async def admin_chatgpt_sign_in(request: Request):
    """Start Sign in with ChatGPT. Body: {agent_name?: string, new_account?: bool}.

    Returns the URL to open in a browser on this Mac; its callback finishes the sign-in.
    From another device, post the final callback URL to /admin/api/chatgpt/callback.
    """
    principal = _require_chatgpt_access(request)
    require_admin_writes()
    raw = await request.body()
    try:
        body = json.loads(raw) if raw.strip() else {}
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return _onboarding_refusal(400, "invalid_body", "Invalid JSON body")
    agent_name = body.get("agent_name")
    if agent_name is not None and (not isinstance(agent_name, str) or not agent_name.strip().isprintable()):
        return _onboarding_refusal(400, "invalid_body", "agent_name must be printable text")
    try:
        # The consumer whose manager signs the plan in may use it (docs/chatgpt-plan.md).
        return await chatgpt_auth.start(agent_name=agent_name, new_account=body.get("new_account") is True,
                                        consumer=principal.consumer if principal is not None else None)
    except chatgpt_auth.ChatGPTAuthError as exc:
        return _chatgpt_refusal(exc)


@router.post("/admin/api/chatgpt/callback")
async def admin_chatgpt_callback(request: Request):
    """Finish a sign-in with the callback URL the browser landed on. Body: {url: string}."""
    _require_chatgpt_access(request)
    require_admin_writes()
    try:
        body = json.loads(await request.body())
    except ValueError:
        body = None
    url = body.get("url") if isinstance(body, dict) else None
    if not isinstance(url, str) or not url.strip() or len(url) > 8192:
        return _onboarding_refusal(400, "invalid_body", "url must be the callback URL")
    try:
        return await chatgpt_auth.complete(url)
    except chatgpt_auth.ChatGPTAuthError as exc:
        return _chatgpt_refusal(exc)


@router.post("/admin/api/chatgpt/sign-out")
async def admin_chatgpt_sign_out(request: Request):
    """Revoke the plan's session and forget its tokens."""
    _require_chatgpt_access(request)
    require_admin_writes()
    return await chatgpt_auth.sign_out()


@router.post("/admin/api/onboarding/profiles/{profile_id}")
async def admin_apply_onboarding_profile(profile_id: str, request: Request):
    """Apply a packaged profile additively: define its provider if missing,
    store a new key, and add models that are not yet registered.

    Body: {api_key?: string|null}; null or omitted keeps the provider's key.
    Never retires or replaces models and never moves an existing provider:
    such conflicts are 409 with nothing written. The key is checked against the
    provider's /models before any write.
    """
    principal = _require_onboarding_access(request)
    profile = onboarding.packaged_profiles().get(profile_id)
    if profile is None:
        return _onboarding_refusal(404, "profile_not_found", f"unknown onboarding profile {profile_id!r}")
    _require_provider_scope(principal, profile["provider"]["id"])
    require_admin_writes()
    if profile["provider"].get("auth") == "chatgpt":
        return _onboarding_refusal(400, "sign_in_required", "This provider connects by signing in with ChatGPT, not a key")
    raw = await request.body()
    try:
        body = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return _onboarding_refusal(400, "invalid_body", "Invalid JSON body")
    if not isinstance(body, dict):
        return _onboarding_refusal(400, "invalid_body", "Invalid JSON body")
    api_key = body.get("api_key")
    if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
        return _onboarding_refusal(400, "invalid_body", "api_key must be a non-empty string or null")
    api_key = api_key.strip() if api_key is not None else None
    # Keys travel in an HTTP header; anything else would fail there and could echo the key.
    if api_key is not None and (len(api_key) > 512 or not api_key.isascii() or not api_key.isprintable()
                                or " " in api_key):
        return _onboarding_refusal(400, "invalid_body", "api_key must be printable ASCII without spaces")

    try:
        plan = _plan_profile_apply(profile, api_key)
    except onboarding.OnboardingConflict as exc:
        return _onboarding_refusal(409, exc.code, str(exc))
    except (onboarding.OnboardingError, OSError, yaml.YAMLError) as exc:
        return _onboarding_refusal(400, "invalid_state", str(exc))
    if not plan["key"]:
        return _onboarding_refusal(
            400, "api_key_required", f"an API key is required: provider {plan['provider']!r} has none configured",
        )
    validated_key = plan["key"]
    try:
        # The models must be listed and actually answer, before the key replaces a working one.
        await asyncio.to_thread(onboarding.validate_upstream_models, profile, validated_key)
        await asyncio.to_thread(onboarding.validate_upstream_completion, profile, validated_key)
    except onboarding.OnboardingError as exc:
        return _onboarding_refusal(400, "upstream_rejected", str(exc).replace(validated_key, "[redacted]"))

    def precondition():
        # Re-plan under the write lock: another writer may have changed the files.
        nonlocal plan
        plan = _plan_profile_apply(profile, api_key)
        if plan["key"] != validated_key:
            raise onboarding.OnboardingConflict(
                "provider_conflict", "the provider's key changed during the apply; retry",
            )

    names_before = set(_catalog_names())
    try:
        _result, reload_error = _apply_registry_mutation(
            lambda: config_io.add_onboarded_models(
                plan["provider"], define=plan["define"], api_key=plan["store_key"], models=plan["to_add"],
            ),
            extra_paths=lambda: [
                path for path in [config_io.api_key_file_target(plan["provider"])] if path and api_key is not None
            ],
            precondition=precondition,
        )
    except onboarding.OnboardingConflict as exc:
        return _onboarding_refusal(409, exc.code, str(exc))
    except (onboarding.OnboardingError, ValueError, OSError, yaml.YAMLError) as exc:
        return _onboarding_refusal(400, "write_failed", str(exc))
    if reload_error is not None:
        return _onboarding_refusal(400, "reload_rejected", f"Provider registry update rejected: {reload_error}")
    await _regenerate_catalogs()
    discovery.refresh()
    # A curated profile's models load by reference once its provider has a key,
    # and the key also unlocks the curated models of the provider's other profiles.
    names = [model["name"] for model in profile["models"]]
    newly_loaded = [n for n in _catalog_names(shipped_only=True) if n not in names_before]
    return {
        "profile": profile_id,
        "provider": plan["provider"],
        "added_models": [model["name"] for model in plan["to_add"]] + [n for n in names if n in newly_loaded],
        "auto_added_models": [n for n in newly_loaded if n not in names],
        "already_present": plan["present"] + [n for n in names if n in names_before and n not in plan["present"]],
        "key_updated": plan["store_key"] is not None,
        "reloaded": True,
    }


# ── Owner-added OpenAI-compatible providers ──────────────────────────────────

def _custom_refusal(exc: custom_providers.CustomProviderError) -> JSONResponse:
    return _onboarding_refusal(exc.status, exc.code, str(exc))


def _custom_blocks(config: dict) -> dict[str, dict]:
    return {
        str(key).lower(): block
        for key, block in (config.get("providers") or {}).items()
        if custom_providers.is_custom(str(key).lower()) and custom_providers.is_managed(block)
    }


def _owned_custom_block(principal, provider_id: str, config: dict) -> dict:
    """The provider, if it is an owner-added one this credential (or any, for a full admin) created."""
    block = _custom_blocks(config).get(provider_id)
    if block is None or (principal is not None and block.get("owner") != principal.credential_id):
        raise custom_providers.CustomProviderError(
            "not_found", f"No provider {provider_id!r} that this credential added", status=404,
        )
    return block


async def _custom_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = None
    if not isinstance(body, dict):
        raise custom_providers.CustomProviderError("invalid_body", "Invalid JSON body")
    return body


def _custom_key(body: dict) -> str:
    """The optional key ("" for a server that takes none); it travels in an HTTP header."""
    key = body.get("api_key")
    if key is None:
        return ""
    if not isinstance(key, str):
        raise custom_providers.CustomProviderError("invalid_key", "api_key must be a string")
    key = key.strip()
    if len(key) > 512 or not key.isascii() or not key.isprintable() or " " in key:
        raise custom_providers.CustomProviderError("invalid_key", "Paste the whole API key, with no spaces")
    return key


def _custom_destination(body: dict) -> tuple[str, bool]:
    allow_lan = body.get("allow_lan", False)
    if not isinstance(allow_lan, bool):
        raise custom_providers.CustomProviderError("invalid_body", "allow_lan must be true or false")
    url, _scheme, _host, _port = custom_providers.normalize_url(body.get("base_url"))
    return url, allow_lan


def _custom_selection(body: dict) -> list[str]:
    models = body.get("models")
    if (
        not isinstance(models, list) or not models or len(models) > custom_providers.MAX_MODELS
        or any(not isinstance(model, str) or not model for model in models) or len(set(models)) != len(models)
    ):
        raise custom_providers.CustomProviderError(
            "invalid_models", f"Choose 1-{custom_providers.MAX_MODELS} different models",
        )
    return models


async def _custom_check_upstream(url: str, allow_lan: bool, key: str, models: list[str]) -> str:
    """Check the destination, that it lists ``models``, and that the first answers; return its network."""
    network = await asyncio.to_thread(custom_providers.check_destination, url, allow_lan)
    listed = await asyncio.to_thread(custom_providers.discover, url, key)
    missing = [model for model in models if model not in listed]
    if missing:
        raise custom_providers.CustomProviderError(
            "model_not_listed", "The provider doesn't list: " + ", ".join(missing[:5]),
        )
    probe = {"provider": {"id": "custom-probe", "base_url": url, "protocol": "openai"},
             "models": [{"provider_model_id": models[0]}]}
    try:
        await asyncio.to_thread(onboarding.validate_upstream_completion, probe, key)
    except onboarding.OnboardingError as exc:
        message = str(exc).replace(key, "[redacted]") if key else str(exc)
        raise custom_providers.CustomProviderError("upstream_rejected", message) from exc
    return network


def _catalog_rows() -> list[dict]:
    doc = config_io.load_model_info()
    overlay = config_io.load_config_full().get("models")
    return [row for row in [*(doc.get("llm") or []), *(overlay if isinstance(overlay, list) else []),
                            *config_io.loaded_shipped_rows()]
            if isinstance(row, dict)]


def _provider_id_in_use(config: dict, rows: list[dict]):
    """Whether a provider id is defined anywhere (providers, workspaces, env) or used by a model."""
    import src.providers as providers

    used = {canonical_provider(row.get("provider")) for row in rows}
    return lambda candidate: (
        candidate in used
        or providers._find_provider_location(config, candidate) is not None
        or bool(providers._provider_env_config(candidate))
    )


def _custom_entries(provider_id: str, provider_name: str, models: list[str]) -> list[dict]:
    """Catalog entries for ``models`` with names no other model routes by (call under the write lock)."""
    rows = _catalog_rows()
    taken: set[str] = set()
    for row in rows:
        try:
            taken.update(entry_routable_ids(row))
        except ValueError:
            continue
    entries = []
    for upstream_id in models:
        name = custom_providers.model_name_for(provider_id, upstream_id, taken)
        taken.add(name)
        entries.append(custom_providers.catalog_entry(name, provider_id, provider_name, upstream_id))
    return entries


def _custom_row(provider_id: str, block: dict, catalog_rows: list) -> dict:
    return {
        "id": provider_id,
        "display_name": str(block.get("display_name") or provider_id),
        "base_url": str(block.get("base_url") or ""),
        "allow_lan": bool(block.get("allow_lan")),
        "has_api_key": bool(block.get("api_key_file") or block.get("api_key")),
        "models": [
            {"name": row.get("name"), "upstream_id": row.get("provider_model_id")}
            for row in catalog_rows
            if isinstance(row, dict) and canonical_provider(row.get("provider")) == provider_id
        ],
    }


async def _custom_saved(provider_id: str) -> dict:
    await _regenerate_catalogs()
    discovery.refresh()
    config = config_io.load_config_full()
    return _custom_row(provider_id, _custom_blocks(config)[provider_id], config_io.load_model_info().get("llm") or [])


@router.get("/admin/api/custom-providers")
async def admin_custom_providers(request: Request):
    """The owner-added providers this credential created (all of them, for a full admin)."""
    principal = require_admin_or_scope(request, "providers:custom")
    config = config_io.load_config_full()
    rows = config_io.load_model_info().get("llm") or []
    return {"providers": [
        _custom_row(provider_id, block, rows)
        for provider_id, block in sorted(_custom_blocks(config).items())
        if principal is None or block.get("owner") == principal.credential_id
    ]}


@router.post("/admin/api/custom-providers/discover")
async def admin_custom_provider_discover(request: Request):
    """Check an address and list its models, writing nothing.

    Body: {base_url, api_key?, allow_lan?}. Returns {base_url, network, models}.
    """
    require_admin_or_scope(request, "providers:custom")
    try:
        body = await _custom_body(request)
        url, allow_lan = _custom_destination(body)
        key = _custom_key(body)
        network = await asyncio.to_thread(custom_providers.check_destination, url, allow_lan)
        models = await asyncio.to_thread(custom_providers.discover, url, key)
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    return {"base_url": url, "network": network, "models": models}


@router.post("/admin/api/custom-providers")
async def admin_add_custom_provider(request: Request):
    """Add an OpenAI-compatible provider at an owner-entered address, with chosen models.

    Body: {name, base_url, api_key?, allow_lan?, models: [upstream id, ...]}. The
    provider must list every model and answer a test completion on the first
    before anything is written. Returns the saved provider.
    """
    principal = require_admin_or_scope(request, "providers:custom")
    require_admin_writes()
    try:
        body = await _custom_body(request)
        name = custom_providers.display_name(body.get("name"))
        url, allow_lan = _custom_destination(body)
        key = _custom_key(body)
        models = _custom_selection(body)
        await _custom_check_upstream(url, allow_lan, key, models)
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    owner = "admin" if principal is None else principal.credential_id
    plan: dict = {}

    def precondition():
        config = config_io.load_config_full()
        if len(_custom_blocks(config)) >= custom_providers.MAX_PROVIDERS:
            raise custom_providers.CustomProviderError(
                "too_many", f"This gateway already has {custom_providers.MAX_PROVIDERS} added providers", status=409,
            )
        plan["id"] = custom_providers.provider_id_for(name, _provider_id_in_use(config, _catalog_rows()))
        plan["entries"] = _custom_entries(plan["id"], name, models)

    def mutate():
        define = {
            "base_url": url, "protocol": "openai", "enabled": True, "managed_by": custom_providers.MANAGED,
            "owner": owner, "display_name": name, "allow_lan": allow_lan,
        }
        return config_io.add_onboarded_models(plan["id"], define=define, api_key=key or None, models=plan["entries"])

    try:
        _result, reload_error = _apply_registry_mutation(
            mutate, extra_paths=lambda: [path for path in [config_io.api_key_file_target(plan["id"])] if path and key],
            precondition=precondition,
        )
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        return _onboarding_refusal(400, "write_failed", str(exc))
    if reload_error is not None:
        return _onboarding_refusal(400, "reload_rejected", f"Provider registry update rejected: {reload_error}")
    return await _custom_saved(plan["id"])


def _custom_stored_key(provider_id: str) -> str:
    import src.providers as providers

    return str(providers._effective_provider_config(providers._load_config(), provider_id).get("api_key") or "")


@router.get("/admin/api/custom-providers/{provider_id}/available")
async def admin_custom_provider_available(provider_id: str, request: Request):
    """The models a saved owner-added provider lists now, with its saved key. Returns {models}."""
    principal = require_admin_or_scope(request, "providers:custom")
    try:
        block = _owned_custom_block(principal, provider_id, config_io.load_config_full())
        url = str(block.get("base_url") or "")
        await asyncio.to_thread(custom_providers.check_destination, url, bool(block.get("allow_lan")))
        models = await asyncio.to_thread(custom_providers.discover, url, _custom_stored_key(provider_id))
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    return {"models": models}


@router.post("/admin/api/custom-providers/{provider_id}/models")
async def admin_add_custom_provider_models(provider_id: str, request: Request):
    """Add more of an owner-added provider's models. Body: {models: [upstream id, ...]}."""
    principal = require_admin_or_scope(request, "providers:custom")
    require_admin_writes()
    try:
        body = await _custom_body(request)
        models = _custom_selection(body)
        config = config_io.load_config_full()
        block = _owned_custom_block(principal, provider_id, config)
        present = {row["upstream_id"] for row in _custom_row(
            provider_id, block, config_io.load_model_info().get("llm") or [])["models"]}
        models = [model for model in models if model not in present]
        if models:
            url = str(block.get("base_url") or "")
            await _custom_check_upstream(url, bool(block.get("allow_lan")), _custom_stored_key(provider_id), models)
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    if not models:
        return await _custom_saved(provider_id)
    plan: dict = {}

    def precondition():
        # Re-read under the lock: a concurrent add may have taken some of these models.
        config = config_io.load_config_full()
        block = _owned_custom_block(principal, provider_id, config)
        saved = _custom_row(provider_id, block, config_io.load_model_info().get("llm") or [])["models"]
        new = [model for model in models if model not in {row["upstream_id"] for row in saved}]
        if len(saved) + len(new) > custom_providers.MAX_MODELS:
            raise custom_providers.CustomProviderError(
                "too_many", f"A provider can have at most {custom_providers.MAX_MODELS} models", status=409,
            )
        plan["entries"] = _custom_entries(provider_id, str(block.get("display_name") or provider_id), new)

    try:
        _result, reload_error = _apply_registry_mutation(
            lambda: config_io.add_onboarded_models(provider_id, define=None, api_key=None, models=plan["entries"]),
            precondition=precondition,
        )
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    except (ValueError, OSError) as exc:
        return _onboarding_refusal(400, "write_failed", str(exc))
    if reload_error is not None:
        return _onboarding_refusal(400, "reload_rejected", f"Provider registry update rejected: {reload_error}")
    return await _custom_saved(provider_id)


@router.post("/admin/api/custom-providers/{provider_id}/key")
async def admin_set_custom_provider_key(provider_id: str, request: Request):
    """Replace (or, with "", remove) an owner-added provider's key, once it answers with the new one."""
    principal = require_admin_or_scope(request, "providers:custom")
    require_admin_writes()
    try:
        body = await _custom_body(request)
        key = _custom_key(body)
        config = config_io.load_config_full()
        block = _owned_custom_block(principal, provider_id, config)
        url = str(block.get("base_url") or "")
        models = [row["upstream_id"] for row in _custom_row(
            provider_id, block, config_io.load_model_info().get("llm") or [])["models"] if row["upstream_id"]]
        if not models:
            raise custom_providers.CustomProviderError("no_models", "Add a model before changing the key")
        await _custom_check_upstream(url, bool(block.get("allow_lan")), key, models[:1])
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)

    def precondition():
        current = _owned_custom_block(principal, provider_id, config_io.load_config_full())
        if str(current.get("base_url") or "") != url:
            raise custom_providers.CustomProviderError("conflict", "The provider changed; try again", status=409)

    try:
        _result, reload_error = _apply_registry_mutation(
            lambda: config_io.upsert_provider(provider_id, base_url=url, api_key=key),
            extra_paths=lambda: [path for path in [config_io.api_key_file_target(provider_id)] if path]
            + config_io.managed_key_files(provider_id),
            precondition=precondition,
        )
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    except (ValueError, OSError) as exc:
        return _onboarding_refusal(400, "write_failed", str(exc))
    if reload_error is not None:
        return _onboarding_refusal(400, "reload_rejected", f"Provider registry update rejected: {reload_error}")
    return await _custom_saved(provider_id)


@router.delete("/admin/api/custom-providers/{provider_id}")
async def admin_delete_custom_provider(provider_id: str, request: Request):
    """Remove an owner-added provider, its models, and its key."""
    principal = require_admin_or_scope(request, "providers:custom")
    require_admin_writes()

    def precondition():
        _owned_custom_block(principal, provider_id, config_io.load_config_full())

    try:
        _result, reload_error = _apply_registry_mutation(
            lambda: config_io.delete_custom_provider(provider_id),
            extra_paths=lambda: config_io.managed_key_files(provider_id), precondition=precondition,
        )
    except custom_providers.CustomProviderError as exc:
        return _custom_refusal(exc)
    except (ValueError, OSError) as exc:
        return _onboarding_refusal(400, "write_failed", str(exc))
    if reload_error is not None:
        return _onboarding_refusal(400, "reload_rejected", f"Provider registry update rejected: {reload_error}")
    await _regenerate_catalogs()
    discovery.refresh()
    return {"id": provider_id, "deleted": True}


# ── Consumers, profiles, backups, and bundles ────────────────────────────────

# Responses that may carry a newly generated key must never be cached.
_NO_STORE = {"Cache-Control": "no-store"}


def _consumer_mutation(credential_id: str, mutate):
    """Apply one consumer credential write in-process, then refresh discovery.

    Returns ``(result, None)`` or ``(None, error_response)``. config_io
    validates auth and rolls back its own files; the registry transaction
    adds the same post-write validation and rollback as other admin writes.
    """
    try:
        result, reload_error = _apply_registry_mutation(
            mutate, extra_paths=lambda: [config_io.consumer_key_path(credential_id)],
        )
    except KeyError as exc:
        return None, _bad_request(exc.args[0] if exc.args else "not found", status=404)
    except (ValueError, OSError, RuntimeError) as exc:
        return None, _bad_request(str(exc))
    if reload_error is not None:
        return None, _bad_request(f"Consumer credential update rejected: {reload_error}")
    discovery.refresh()
    return result, None


async def _confirmed_body(request: Request, credential_id: str):
    """Require ``{"confirm": "<credential id>"}`` for key-changing writes."""
    try:
        body = await request.json()
    except Exception:
        body = None
    if not isinstance(body, dict) or body.get("confirm") != credential_id:
        return _bad_request("Confirm by sending the credential id as 'confirm'", status=428)
    return None


@router.get("/admin/api/consumers")
async def admin_consumers(request: Request):
    """Consumer credentials without key values."""
    require_admin_auth(request)
    try:
        credentials = config_io.list_consumer_credentials()
    except ValueError as exc:
        return _bad_request(str(exc), status=503)
    return {"consumers": credentials, "roles": config_io.CONSUMER_ROLES}


@router.post("/admin/api/consumers")
async def admin_add_consumer(request: Request):
    """Create ``<consumer>-<role>``. A generated key is returned once, uncached.

    Body: {consumer, role, namespaces?, allow_direct_models?, models?, providers?, local_ai?, custom_providers?}.
    ``models`` limits the direct models a ``runtime`` credential may call;
    ``providers`` is the allowlist a ``manager`` credential may administer;
    ``local_ai`` also grants ``local_ai:manage`` and ``custom_providers`` ``providers:custom``.
    """
    require_admin_auth(request)
    require_admin_writes()
    try:
        body = await request.json()
    except Exception:
        return _bad_request("Invalid JSON body")
    if not isinstance(body, dict):
        return _bad_request("Invalid JSON body")
    consumer, role = body.get("consumer"), body.get("role")
    namespaces = body.get("namespaces")
    allow_direct = body.get("allow_direct_models", False)
    models = body.get("models")
    managed = body.get("providers")
    local_ai = body.get("local_ai", False)
    custom = body.get("custom_providers", False)
    try:
        credential_id = config_io.consumer_credential_id(consumer, role)
    except ValueError as exc:
        return _bad_request(str(exc))
    if namespaces is not None and (
        not isinstance(namespaces, list) or any(not isinstance(value, str) for value in namespaces)
    ):
        return _bad_request("namespaces must be a list of strings")
    if not isinstance(allow_direct, bool):
        return _bad_request("allow_direct_models must be a boolean")
    if models is not None and (not isinstance(models, list) or any(not isinstance(value, str) for value in models)):
        return _bad_request("models must be a list of strings")
    if not isinstance(local_ai, bool) or not isinstance(custom, bool):
        return _bad_request("local_ai and custom_providers must be booleans")
    if managed is not None and (
        not isinstance(managed, list) or any(not isinstance(value, str) for value in managed)
    ):
        return _bad_request("providers must be a list of strings")
    result, error = _consumer_mutation(credential_id, lambda: config_io.add_consumer_credential(
        consumer, role, namespaces=namespaces, allow_direct_models=allow_direct, models=models,
        providers=managed, local_ai=local_ai, custom_providers=custom, reveal_key=True,
    ))
    if error is not None:
        return error
    return JSONResponse(result, headers=_NO_STORE)


@router.post("/admin/api/consumers/{credential_id}/rotate")
async def admin_rotate_consumer(credential_id: str, request: Request):
    """Replace a credential's key. The old key stops working immediately."""
    require_admin_auth(request)
    require_admin_writes()
    if (refusal := await _confirmed_body(request, credential_id)) is not None:
        return refusal
    result, error = _consumer_mutation(
        credential_id, lambda: config_io.rotate_consumer_credential(credential_id),
    )
    if error is not None:
        return error
    return JSONResponse(result, headers=_NO_STORE)


@router.delete("/admin/api/consumers/{credential_id}")
async def admin_revoke_consumer(credential_id: str, request: Request):
    """Remove a credential and its managed key file; refuses the last /v1 key."""
    require_admin_auth(request)
    require_admin_writes()
    if (refusal := await _confirmed_body(request, credential_id)) is not None:
        return refusal
    result, error = _consumer_mutation(
        credential_id, lambda: config_io.revoke_consumer_credential(credential_id),
    )
    if error is not None:
        return error
    return result


@router.get("/admin/api/profiles")
async def admin_profiles(request: Request):
    """Registered profile namespaces: latest public snapshot plus version history."""
    require_admin_auth(request)
    try:
        with profiles._lock, profiles._file_lock(exclusive=False) as path:
            data = profiles._load(path)
    except (profiles.ProfileError, OSError) as exc:
        return _bad_request(str(exc) or "Profile registry is unavailable", status=503)
    namespaces = []
    for namespace, versions in sorted(data["namespaces"].items()):
        if not versions:
            continue
        namespaces.append({
            "namespace": namespace,
            "latest": profiles._public_snapshot(versions[-1]),
            "versions": [
                {
                    "gateway_version": record["gateway_version"],
                    "registered_at": record["registered_at"],
                    "source_revision": record["manifest"].get("source_revision"),
                    "manifest_digest": record["manifest_digest"],
                }
                for record in reversed(versions)
            ],
        })
    return {"namespaces": namespaces}


@router.get("/admin/api/backups")
async def admin_backups(request: Request):
    """Private config backup location, retention, and generation counts."""
    require_admin_auth(request)
    try:
        return config_io.backup_status()
    except (OSError, RuntimeError) as exc:
        return _bad_request(str(exc), status=503)


@router.get("/admin/api/bundle/manifest")
async def admin_bundle_manifest(request: Request):
    """Preview what a portable bundle would contain, without downloading it."""
    require_admin_auth(request)
    try:
        manifest, data, credential_urls = await run_in_threadpool(bundle.build_bundle)
    except (OSError, ValueError, profiles.ProfileError) as exc:
        return _bad_request(str(exc), status=503)
    return {
        **manifest,
        "size": len(data),
        "downloadable": not credential_urls,
        "credential_urls": credential_urls,
    }


@router.get("/admin/api/bundle")
async def admin_bundle_download(request: Request):
    """Download a secret-free bundle for ``model-gateway bundle import``."""
    require_admin_auth(request)
    try:
        manifest, data, credential_urls = await run_in_threadpool(bundle.build_bundle)
    except (OSError, ValueError, profiles.ProfileError) as exc:
        return _bad_request(str(exc), status=503)
    if credential_urls:
        return _bad_request(
            "Some URLs embed credentials or query parameters ("
            + ", ".join(credential_urls)
            + "). Export locally with `model-gateway bundle export` instead.",
            status=409,
        )
    stamp = manifest["created_at"].replace("-", "").replace(":", "")
    return Response(data, media_type="application/gzip", headers={
        **_NO_STORE,
        "Content-Disposition": f'attachment; filename="model-gateway-bundle-{stamp}.tar.gz"',
    })


def _bad_request(message: str, status: int = 400):
    return JSONResponse(status_code=status, content={"error": {"message": message}})


_ADMIN_HTML = r"""
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Model Gateway</title>
    <style>
      :root {
        color-scheme: light dark;
        --bg: oklch(98% 0.006 220);
        --surface: oklch(99.5% 0.002 220);
        --surface-2: oklch(95.5% 0.008 220);
        --text: oklch(26% 0.018 220);
        --muted: oklch(46% 0.02 220);
        --rule: oklch(85% 0.015 220);
        --accent: oklch(43% 0.085 220);
        --accent-bg: oklch(93% 0.024 220);
        --ok: oklch(39% 0.09 155);
        --ok-bg: oklch(95% 0.025 155);
        --warn: oklch(42% 0.09 65);
        --warn-bg: oklch(96% 0.035 80);
        --bad: oklch(43% 0.14 25);
        --bad-bg: oklch(96% 0.02 25);
        --radius: 8px;
      }
      @media (prefers-color-scheme: dark) {
        :root {
          --bg: oklch(18% 0.008 220);
          --surface: oklch(21% 0.008 220);
          --surface-2: oklch(25% 0.012 220);
          --text: oklch(94% 0.008 220);
          --muted: oklch(75% 0.015 220);
          --rule: oklch(39% 0.02 220);
          --accent: oklch(80% 0.09 210);
          --accent-bg: oklch(29% 0.04 220);
          --ok: oklch(82% 0.1 155);
          --ok-bg: oklch(27% 0.025 155);
          --warn: oklch(85% 0.1 80);
          --warn-bg: oklch(29% 0.03 80);
          --bad: oklch(82% 0.09 25);
          --bad-bg: oklch(28% 0.035 25);
        }
      }
      * {
        box-sizing: border-box;
      }
      body {
        margin: 0;
        background: var(--bg);
        color: var(--text);
        font:
          0.9375rem/1.55 -apple-system,
          BlinkMacSystemFont,
          "Segoe UI",
          sans-serif;
      }
      button,
      input,
      select,
      textarea {
        font: inherit;
      }
      button,
      a,
      input,
      select,
      textarea,
      summary {
        touch-action: manipulation;
      }
      button {
        cursor: pointer;
      }
      button:disabled {
        cursor: wait;
        opacity: 0.6;
      }
      a {
        color: var(--accent);
        text-underline-offset: 3px;
      }
      :focus-visible {
        outline: 3px solid var(--accent);
        outline-offset: 3px;
      }
      h1,
      h2,
      h3,
      p {
        margin: 0;
      }
      h1 {
        font-size: 1.75rem;
        letter-spacing: -0.035em;
        line-height: 1.25;
      }
      h2 {
        font-size: 1.125rem;
        line-height: 1.4;
      }
      h3 {
        font-size: 1rem;
      }
      p {
        max-width: 75ch;
      }
      code,
      .id,
      pre {
        font:
          0.8125rem/1.6 ui-monospace,
          SFMono-Regular,
          Consolas,
          monospace;
        overflow-wrap: anywhere;
      }
      pre {
        white-space: pre-wrap;
        background: var(--surface-2);
        padding: 16px;
        border-radius: var(--radius);
      }
      .hidden,
      [hidden] {
        display: none !important;
      }
      .muted,
      .small,
      .meta,
      .detail,
      .k {
        color: var(--muted);
      }
      .small,
      .meta,
      .detail,
      .k {
        font-size: 0.8125rem;
      }
      .ok-c {
        color: var(--ok);
      }
      .warn-c {
        color: var(--warn);
      }
      .bad-c {
        color: var(--bad);
      }
      .num {
        font-variant-numeric: tabular-nums;
        text-align: right;
      }
      .skip {
        position: absolute;
        left: 16px;
        top: -100px;
        background: var(--surface);
        padding: 12px;
        z-index: 20;
      }
      .skip:focus {
        top: 8px;
      }
      .topbar {
        border-bottom: 1px solid var(--rule);
        background: var(--surface);
        padding: 16px 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        flex-wrap: wrap;
      }
      .brand {
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: -0.02em;
      }
      .toolbar,
      .auth-controls,
      .filters,
      .actions {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
      }
      .auth-controls input {
        width: 190px;
      }
      body[data-unlocked="true"] .auth-controls label,
      body[data-unlocked="true"] .auth-controls input,
      body[data-unlocked="true"] #keyToggle {
        display: none;
      }
      body[data-unlocked="true"] .auth-controls {
        width: auto;
      }
      .btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-height: 40px;
        padding: 7px 14px;
        border: 1px solid var(--accent);
        border-radius: 6px;
        background: var(--accent);
        color: var(--surface);
        font-weight: 600;
        text-decoration: none;
        font-size: 0.8125rem;
        gap: 6px;
      }
      .btn.secondary {
        background: var(--surface);
        border-color: var(--rule);
        color: var(--text);
      }
      .btn.danger {
        color: var(--bad);
        background: var(--surface);
        border-color: var(--bad);
      }
      .btn:hover {
        filter: brightness(0.94);
      }
      .linklike {
        border: 0;
        background: transparent;
        color: var(--accent);
        padding: 4px 0;
        text-align: left;
        font: inherit;
        text-decoration: underline;
        text-underline-offset: 3px;
        overflow-wrap: anywhere;
      }
      .linklike:hover {
        text-decoration-thickness: 2px;
      }
      input,
      select,
      textarea {
        min-height: 40px;
        max-width: 100%;
        border: 1px solid var(--rule);
        border-radius: 6px;
        padding: 8px 10px;
        background: var(--surface);
        color: var(--text);
        font-size: 0.875rem;
      }
      input::placeholder,
      textarea::placeholder {
        color: var(--muted);
        opacity: 1;
      }
      textarea {
        width: 100%;
        min-height: 90px;
      }
      input[type="checkbox"] {
        min-height: 20px;
        width: 20px;
        height: 20px;
        accent-color: var(--accent);
      }
      .shell {
        max-width: 1440px;
        margin: auto;
        padding: 0 20px 48px;
      }
      .nav {
        display: flex;
        gap: 4px;
        align-items: center;
        padding: 16px 0;
        border-bottom: 1px solid var(--rule);
        overflow-x: auto;
      }
      .nav button {
        border: 0;
        border-radius: 6px;
        background: transparent;
        color: var(--muted);
        padding: 10px 14px;
        white-space: nowrap;
        font-weight: 600;
      }
      .nav button[aria-selected="true"] {
        color: var(--accent);
        background: var(--accent-bg);
      }
      .nav .settings-nav {
        margin-left: auto;
        font-weight: 400;
      }
      .statusbar {
        display: flex;
        align-items: center;
        gap: 12px;
        flex-wrap: wrap;
        padding: 12px 0;
        font-size: 0.8125rem;
        color: var(--muted);
      }
      .statusbar .updated {
        margin-left: auto;
      }
      .statusbar strong {
        color: var(--text);
      }
      .page-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
        flex-wrap: wrap;
        margin: 24px 0;
      }
      .page-head p {
        margin-top: 8px;
        color: var(--muted);
      }
      .sec-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        flex-wrap: wrap;
        margin: 24px 0 12px;
      }
      .tab-panel {
        display: none;
      }
      .tab-panel.active {
        display: block;
      }
      .filters {
        margin: 16px 0;
        gap: 12px;
      }
      .filters label {
        font-size: 0.8125rem;
        color: var(--muted);
        display: grid;
        gap: 4px;
      }
      .filters input {
        min-width: 220px;
      }
      .filters select {
        min-width: 130px;
      }
      .scroll {
        overflow: auto;
        border: 1px solid var(--rule);
        border-radius: var(--radius);
        background: var(--surface);
      }
      table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
      }
      th {
        text-align: left;
        font-size: 0.75rem;
        letter-spacing: 0.03em;
        color: var(--muted);
        font-weight: 600;
        background: var(--surface-2);
        white-space: nowrap;
      }
      th,
      td {
        padding: 12px 16px;
        border-bottom: 1px solid var(--rule);
      }
      tbody tr:last-child td {
        border-bottom: 0;
      }
      td {
        vertical-align: top;
      }
      td .small {
        display: block;
        margin-top: 3px;
      }
      .clickable-row:hover {
        background: var(--surface-2);
      }
      .empty td,
      .empty-state {
        padding: 28px;
        color: var(--muted);
      }
      .empty-state {
        border: 1px dashed var(--rule);
        border-radius: var(--radius);
      }
      .empty-state h2,
      .empty-state h3 {
        color: var(--text);
        margin-bottom: 8px;
      }
      .empty-state .actions {
        margin-top: 16px;
      }
      .pill {
        display: inline-block;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 0.75rem;
        font-weight: 600;
        line-height: 1.6;
        background: var(--surface-2);
        color: var(--muted);
      }
      .pill.ok {
        background: var(--ok-bg);
        color: var(--ok);
      }
      .pill.warn {
        background: var(--warn-bg);
        color: var(--warn);
      }
      .pill.bad {
        background: var(--bad-bg);
        color: var(--bad);
      }
      .pill.accent {
        background: var(--accent-bg);
        color: var(--accent);
      }
      .pill.id {
        font-weight: 500;
        background: none;
        padding: 0;
        color: inherit;
      }
      .dot {
        display: none;
      }
      .strip {
        display: flex;
        gap: 24px;
        flex-wrap: wrap;
        padding: 20px 0;
        border-block: 1px solid var(--rule);
      }
      .stat {
        display: grid;
        gap: 4px;
        min-width: 130px;
        flex: 1;
      }
      .stat .label {
        font-size: 0.8125rem;
        color: var(--muted);
      }
      .stat .value {
        font-size: 1.375rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
      }
      .stat .detail {
        font-size: 0.8125rem;
      }
      .overview-grid {
        display: grid;
        gap: 24px;
      }
      .notice,
      .inline-err {
        padding: 12px 16px;
        border: 1px solid var(--rule);
        border-radius: 6px;
        background: var(--surface);
      }
      .inline-err {
        color: var(--bad);
        background: var(--bad-bg);
        border-color: var(--bad);
        margin: 12px 0;
      }
      .notice.warn {
        background: var(--warn-bg);
        color: var(--warn);
      }
      .attention-list {
        list-style: none;
        padding: 0;
        margin: 0;
      }
      .attention-list li {
        padding: 16px 0;
        border-bottom: 1px solid var(--rule);
      }
      .attention-list li:last-child {
        border: 0;
      }
      .attention-list .small {
        margin: 4px 0 8px;
      }
      .skeleton {
        background: var(--surface-2);
        border-radius: 4px;
        min-height: 48px;
        margin: 8px 0;
      }
      .view-status {
        font-size: 0.8125rem;
        color: var(--muted);
        margin: 8px 0;
      }
      details {
        margin: 16px 0;
      }
      summary {
        cursor: pointer;
        font-weight: 600;
        min-height: 44px;
        padding: 10px 0;
      }
      details > p {
        margin: 8px 0;
      }
      .formset {
        border-block: 1px solid var(--rule);
        padding: 8px 0;
      }
      .formgrid,
      .kv-grid {
        display: grid;
        gap: 16px;
      }
      .field {
        display: grid;
        gap: 6px;
        align-content: start;
      }
      .field label {
        font-size: 0.875rem;
        font-weight: 600;
      }
      .field .hint {
        font-size: 0.8125rem;
        color: var(--muted);
      }
      .check {
        display: flex;
        align-items: center;
        gap: 8px;
      }
      .msg {
        margin: 12px 0;
        min-height: 24px;
        overflow-wrap: anywhere;
      }
      .formset .toolbar {
        margin: 16px 0;
      }
      .kv-item {
        display: grid;
        gap: 4px;
        min-width: 0;
      }
      .kv-item .v {
        overflow-wrap: anywhere;
      }
      .kv-grid {
        margin: 12px 0;
      }
      .formset > summary {
        color: var(--accent);
      }
      .mgmt-hint {
        display: none;
      }
      body:not([data-writes="true"]) [data-mgmt],
      body:not([data-writes="true"]) .formset {
        display: none !important;
      }
      body:not([data-writes="true"]) .mgmt-hint {
        display: block;
      }
      .preset-grid {
        display: grid;
        gap: 16px;
      }
      .preset-card {
        padding: 12px 0;
        border-bottom: 1px solid var(--rule);
      }
      .pool-grid {
        display: grid;
        gap: 16px;
      }
      .pool-card {
        border: 1px solid var(--rule);
        border-radius: var(--radius);
        padding: 20px;
        background: var(--surface);
      }
      .pool-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
      }
      .route-order {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
        list-style: none;
        padding: 0;
        margin: 16px 0;
      }
      .route-order li {
        display: flex;
        align-items: center;
        gap: 8px;
      }
      .route-order li:not(:last-child)::after {
        content: "→";
        color: var(--muted);
      }
      .route-order .skipped {
        text-decoration: line-through;
        color: var(--muted);
      }
      .assigned-models {
        display: flex;
        gap: 8px;
        align-items: baseline;
        flex-wrap: wrap;
        font-size: 0.875rem;
      }
      .workspace-row {
        padding: 20px 0;
        border-bottom: 1px solid var(--rule);
      }
      .workspace-row:last-child {
        border: 0;
      }
      .workspace-row h3 {
        margin-bottom: 8px;
      }
      .subhead {
        font-size: 1rem;
        font-weight: 600;
        margin: 24px 0 12px;
      }
      .segmented {
        display: flex;
        gap: 4px;
        flex-wrap: wrap;
      }
      .segmented button {
        border: 1px solid var(--rule);
        border-radius: 6px;
        background: var(--surface);
        color: var(--muted);
        padding: 8px 12px;
        min-height: 40px;
      }
      .segmented button[aria-pressed="true"] {
        color: var(--accent);
        background: var(--accent-bg);
        border-color: var(--accent);
      }
      .detail-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
        flex-wrap: wrap;
        border-bottom: 1px solid var(--rule);
        padding-bottom: 16px;
        margin-bottom: 20px;
      }
      .drawer .detail-head {
        position: sticky;
        top: 0;
        z-index: 1;
        background: var(--surface);
        padding-top: 24px;
      }
      .detail-head h2 {
        font-size: 1.375rem;
        overflow-wrap: anywhere;
      }
      .detail-head .close {
        background: var(--surface);
        color: var(--text);
        border: 1px solid var(--rule);
        border-radius: 6px;
        padding: 8px 12px;
        min-height: 40px;
      }
      .drawer {
        position: fixed;
        inset: 0 0 0 auto;
        width: min(780px, 100vw);
        height: 100dvh;
        z-index: 30;
        background: var(--surface);
        border-left: 1px solid var(--rule);
        overflow: auto;
        padding: 0 24px 24px;
      }
      .drawer-scrim {
        position: fixed;
        inset: 0;
        background: oklch(15% 0.008 220 / 0.45);
        z-index: 29;
      }
      .drawer-open {
        overflow: hidden;
      }
      .loading-bar {
        padding: 24px;
        background: var(--surface-2);
        border-radius: 6px;
      }
      .detail-section {
        margin: 24px 0;
      }
      .detail-section > h3 {
        margin-bottom: 12px;
      }
      .toast {
        position: fixed;
        bottom: 20px;
        left: 50%;
        transform: translateX(-50%);
        background: var(--text);
        color: var(--surface);
        padding: 10px 16px;
        border-radius: 6px;
        z-index: 40;
        max-width: 90vw;
      }
      .locked {
        max-width: 540px;
        margin: 64px auto;
      }
      .locked h1 {
        margin-bottom: 12px;
      }
      .running-grid {
        display: grid;
        gap: 8px 24px;
      }
      .running-grid .subhead {
        margin: 0 0 8px;
        font-size: 0.875rem;
        color: var(--muted);
      }
      .live-list {
        list-style: none;
        margin: 0;
        padding: 0;
        border: 1px solid var(--rule);
        border-radius: var(--radius);
        background: var(--surface);
      }
      .live-list li {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 4px 12px;
        padding: 12px 16px;
        border-bottom: 1px solid var(--rule);
      }
      .live-list li:last-child {
        border-bottom: 0;
      }
      .live-list li > span:last-child {
        text-align: right;
      }
      .live-list .small {
        display: block;
      }
      .chart {
        margin: 20px 0 8px;
      }
      .chart-plot {
        display: grid;
        grid-template-columns: 4.5em minmax(0, 1fr);
        gap: 4px 8px;
      }
      .chart-y {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        font-size: 0.75rem;
        color: var(--muted);
        text-align: right;
        font-variant-numeric: tabular-nums;
      }
      .bars {
        display: flex;
        align-items: flex-end;
        gap: 2px;
        height: 140px;
        padding: 0 2px;
        overflow: hidden;
        border-left: 1px solid var(--rule);
        border-bottom: 1px solid var(--rule);
      }
      .bars.dense {
        gap: 0;
      }
      .bar {
        flex: 1;
        min-width: 0;
        height: var(--h);
        background: var(--accent);
        border-radius: 2px 2px 0 0;
        opacity: 0.8;
      }
      .bar:hover {
        opacity: 1;
      }
      .chart-x {
        grid-column: 2;
        display: flex;
        justify-content: space-between;
        font-size: 0.75rem;
        color: var(--muted);
      }
      .chart-note {
        font-size: 0.8125rem;
        color: var(--muted);
        margin-top: 8px;
      }
      .share {
        display: block;
        height: 4px;
        min-width: 64px;
        margin-top: 8px;
        background: var(--surface-2);
        border-radius: 2px;
      }
      .share > span {
        display: block;
        height: 100%;
        background: var(--accent);
        border-radius: 2px;
      }
      .share.warn > span {
        background: var(--warn);
      }
      .share.bad > span {
        background: var(--bad);
      }
      th .sort {
        border: 0;
        background: none;
        padding: 0;
        color: inherit;
        font: inherit;
        letter-spacing: inherit;
      }
      th[aria-sort] .sort {
        color: var(--text);
      }
      th[aria-sort="descending"] .sort::after {
        content: " ↓";
      }
      th[aria-sort="ascending"] .sort::after {
        content: " ↑";
      }
      .range-form {
        display: flex;
        align-items: end;
        gap: 8px;
        flex-wrap: wrap;
      }
      .range-form label {
        font-size: 0.8125rem;
        color: var(--muted);
        display: grid;
        gap: 4px;
      }
      .range-form input {
        width: 7em;
      }
      @media (min-width: 700px) {
        .running-grid {
          grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        }
        .shell {
          padding-inline: 32px;
        }
        .formgrid,
        .kv-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .field.wide {
          grid-column: 1/-1;
        }
        .overview-grid {
          grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        }
      }
      @media (max-width: 699px) {
        .topbar {
          padding: 12px 20px;
        }
        .nav {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0;
          overflow: visible;
        }
        .nav button {
          padding: 10px 6px;
          font-size: 0.8125rem;
        }
        .nav .settings-nav {
          margin-left: 0;
        }
        .statusbar .updated {
          margin-left: 0;
          width: 100%;
        }
        .btn,
        button,
        input,
        select {
          min-height: 44px;
        }
        .page-head {
          margin-top: 20px;
        }
        h1 {
          font-size: 1.5rem;
        }
        .filters {
          align-items: stretch;
        }
        .filters label {
          flex: 1;
          min-width: 140px;
        }
        .filters input {
          min-width: 0;
          width: 100%;
        }
        .drawer {
          padding: 0 20px 20px;
        }
        .inventory thead {
          display: none;
        }
        .inventory,
        .inventory tbody,
        .inventory tr,
        .inventory td {
          display: block;
        }
        .inventory tr {
          border-bottom: 1px solid var(--rule);
          padding: 12px 16px;
        }
        .inventory td {
          border: 0;
          padding: 4px 0;
          text-align: left;
        }
        .inventory td[data-label]::before {
          content: attr(data-label) ": ";
          font-size: 0.8125rem;
          color: var(--muted);
        }
        .inventory td:first-child {
          font-weight: 600;
        }
        .inventory .empty td {
          padding: 12px 0;
        }
        .strip {
          gap: 16px;
        }
        .stat {
          min-width: 120px;
        }
        .pool-card {
          padding: 16px;
        }
        .auth-controls {
          width: 100%;
        }
        .auth-controls input {
          flex: 1;
          min-width: 80px;
        }
        .hide-narrow {
          display: none;
        }
      }
      @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
          scroll-behavior: auto !important;
          animation: none !important;
          transition: none !important;
        }
      }
    </style>
  </head>
  <body data-writes="false">
    <a class="skip" href="#main-content">Skip to content</a>
    <div id="appChrome">
      <header class="topbar">
        <div class="brand">Model Gateway</div>
        <div class="auth-controls">
          <label for="adminKey" class="small">Admin key</label
          ><input
            id="adminKey"
            type="password"
            autocomplete="off"
            spellcheck="false"
          /><button
            id="keyToggle"
            class="btn secondary"
            type="button"
            aria-label="Show admin key"
          >
            Show</button
          ><button id="unlockBtn" class="btn" type="button">Unlock</button
          ><button id="lockBtn" class="btn secondary hidden" type="button">
            Lock</button
          ><button
            id="refreshBtn"
            class="btn secondary"
            type="button"
            title="Refresh (R)"
          >
            Refresh
          </button>
        </div>
      </header>
      <main class="shell" id="main-content" tabindex="-1">
        <section id="lockedView" class="locked">
          <h1>One place for your models</h1>
          <p class="muted">
            Unlock to check routing, find a model, and investigate requests.
            Your admin key stays in this browser tab for the session.
          </p>
          <div id="lockedErr" class="inline-err hidden" role="alert"></div>
        </section>
        <div id="dash" class="hidden">
          <nav class="nav" role="tablist" aria-label="Gateway sections">
            <button
              id="tab-overview"
              role="tab"
              data-tab="overview"
              aria-controls="panel-overview"
              aria-selected="true"
              tabindex="0"
            >
              Overview</button
            ><button
              id="tab-models"
              role="tab"
              data-tab="models"
              aria-controls="panel-models"
              aria-selected="false"
              tabindex="-1"
            >
              Models</button
            ><button
              id="tab-catalog"
              role="tab"
              data-tab="catalog"
              aria-controls="panel-catalog"
              aria-selected="false"
              tabindex="-1"
            >
              Catalog</button
            ><button
              id="tab-usage"
              role="tab"
              data-tab="usage"
              aria-controls="panel-usage"
              aria-selected="false"
              tabindex="-1"
            >
              Usage</button
            ><button
              id="tab-activity"
              role="tab"
              data-tab="activity"
              aria-controls="panel-activity"
              aria-selected="false"
              tabindex="-1"
            >
              Requests</button
            ><button
              id="tab-connections"
              role="tab"
              data-tab="connections"
              aria-controls="panel-connections"
              aria-selected="false"
              tabindex="-1"
            >
              Connections</button
            ><button
              id="tab-consumers"
              role="tab"
              data-tab="consumers"
              aria-controls="panel-consumers"
              aria-selected="false"
              tabindex="-1"
            >
              Consumers</button
            ><button
              id="tab-settings"
              role="tab"
              data-tab="settings"
              aria-controls="panel-settings"
              aria-selected="false"
              tabindex="-1"
              class="settings-nav"
            >
              Settings <span class="hide-narrow">& diagnostics</span>
            </button>
          </nav>
          <div class="statusbar">
            <span id="sService">Checking gateway…</span
            ><span id="sConfig">Configuration not loaded</span
            ><span id="writeMode">Read-only</span
            ><span class="updated" id="healthMeta">Not refreshed yet</span>
          </div>
          <div id="dashErr" class="inline-err hidden" role="alert"></div>
          <section
            id="panel-overview"
            class="tab-panel active"
            data-tab-panel="overview"
            role="tabpanel"
            aria-labelledby="tab-overview"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Overview</h1>
                <p>What is running, what it costs, and what needs attention.</p>
              </div>
              <div class="actions">
                <button class="btn secondary" data-go="models">
                  Find a model</button
                ><button class="btn" data-mgmt data-add-provider>
                  Add a connection
                </button>
              </div>
            </div>
            <div id="overviewSetup" class="empty-state hidden">
              <h2>Connect your first provider</h2>
              <p>
                Add a cloud connection or local runtime, check it, then register
                a model. You can inspect the request route before saving.
              </p>
              <div class="actions">
                <button class="btn" data-mgmt data-add-provider>
                  Add a connection</button
                ><button class="btn secondary" data-go="connections">
                  View connections
                </button>
              </div>
              <p class="mgmt-hint">
                This gateway is read-only. Setup instructions are in Settings.
              </p>
            </div>
            <section aria-labelledby="runningTitle">
              <div class="sec-head">
                <h2 id="runningTitle">Running now</h2>
                <span class="meta" id="runtimeMeta">Checking…</span>
              </div>
              <div class="running-grid">
                <div>
                  <h3 class="subhead">Requests in progress</h3>
                  <ul id="inFlight" class="live-list">
                    <li class="muted">Checking…</li>
                  </ul>
                </div>
                <div>
                  <h3 class="subhead">Loaded on this machine</h3>
                  <ul id="loadedModels" class="live-list">
                    <li class="muted">Checking…</li>
                  </ul>
                  <p class="small" id="localMemory"></p>
                </div>
              </div>
            </section>
            <div class="overview-grid">
              <section>
                <div class="sec-head">
                  <h2>Needs attention</h2>
                  <button class="linklike" data-view-failures>
                    View recent failures
                  </button>
                </div>
                <div id="attention">
                  <div
                    class="skeleton"
                    aria-label="Loading routing status"
                  ></div>
                </div>
              </section>
              <section>
                <div class="sec-head"><h2>Available inventory</h2></div>
                <div id="inventorySummary" class="notice">
                  Loading connections and models…
                </div>
                <p class="small" style="margin-top: 12px">
                  Configuration checks do not verify upstream availability.
                  Inspect a connection for recent outcomes or run an explicit
                  check.
                </p>
              </section>
            </div>
            <div class="sec-head">
              <h2>Last 7 days</h2>
              <button class="linklike" data-go="usage">View usage & cost</button>
            </div>
            <div id="overviewStats" class="strip">
              <span class="muted">Loading usage…</span>
            </div>
            <div
              class="view-status"
              id="overviewUsageStatus"
              role="status"
            ></div>
            <div id="overviewChart"></div>
            <div class="sec-head">
              <h2>Top models by cost</h2>
              <span class="meta">Last 7 days</span>
            </div>
            <div class="scroll">
              <table id="overviewTop" class="inventory">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Routing now</th>
                    <th class="num">Requests</th>
                    <th class="num">Known cost</th>
                    <th>Share of cost</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="5">Loading usage…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="sec-head">
              <h2>Latest requests</h2>
              <button class="linklike" data-go="activity">
                View all requests
              </button>
            </div>
            <div class="scroll">
              <table id="overviewRequests" class="inventory">
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Model</th>
                    <th>Outcome</th>
                    <th class="num">Duration</th>
                    <th class="num">Cost</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="5">Loading requests…</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
          <section
            id="panel-models"
            class="tab-panel"
            data-tab-panel="models"
            role="tabpanel"
            aria-labelledby="tab-models"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Models</h1>
                <p>Find a model, understand its route, and copy a request.</p>
              </div>
              <button class="btn" data-mgmt data-add-model>
                Register a model
              </button>
            </div>
            <div id="modelsStatus" class="view-status" role="status"></div>
            <div class="filters">
              <label for="modelFilter"
                >Search<input
                  id="modelFilter"
                  type="search"
                  placeholder="Name, alias, or upstream ID" /></label
              ><label for="modelLocality"
                >Location<select id="modelLocality">
                  <option value="">All locations</option>
                  <option value="local">Local</option>
                  <option value="cloud">Cloud</option>
                  <option value="mixed">Mixed</option>
                </select></label
              ><label for="modelProviderFilter"
                >Connection<select id="modelProviderFilter">
                  <option value="">All connections</option>
                </select></label
              ><label for="modelCapability"
                >Capability<select id="modelCapability">
                  <option value="">All capabilities</option>
                  <option value="vision">Vision</option>
                  <option value="tools">Tools (explicitly recorded)</option>
                </select></label
              ><label for="modelUsed"
                >Last 30 days<select id="modelUsed">
                  <option value="">Used or not</option>
                  <option value="used">Used</option>
                  <option value="unused">Not used</option>
                </select></label
              ><label for="modelSort"
                >Sort<select id="modelSort">
                  <option value="requests" selected>Most requests</option>
                  <option value="recent">Recently used</option>
                  <option value="cost">Highest cost</option>
                  <option value="">Catalog order</option>
                  <option value="name">Name</option>
                </select></label
              ><span id="modelsMeta" class="meta"></span>
            </div>
            <div class="scroll">
              <table id="models" class="inventory">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Location</th>
                    <th>Connection</th>
                    <th>Status</th>
                    <th>Last used</th>
                    <th class="num">Requests (30d)</th>
                    <th class="num">Cost (30d)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="7">Loading models…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <details id="presetSection">
              <summary>Model groups & presets</summary>
              <p class="small">
                Gateway-owned text and vision selections, when configured.
                Individual models are listed above.
              </p>
              <div id="presetsMeta" class="meta"></div>
              <div id="presetSummary" class="preset-grid"></div>
              <div class="scroll">
                <table id="presets">
                  <thead>
                    <tr>
                      <th>Tier</th>
                      <th>Scope</th>
                      <th>Text model</th>
                      <th>Vision model</th>
                      <th>Policy</th>
                      <th>Memory</th>
                      <th>Description</th>
                    </tr>
                  </thead>
                  <tbody></tbody>
                </table>
              </div>
            </details>
            <details class="formset" id="modelFormset">
              <summary id="modelFormTitle">Register a model</summary>
              <p class="small">
                Changes apply immediately. Preview the route first. Existing
                workspace pool membership is preserved. Change pool membership
                using the transactional workspace CLI.
              </p>
              <div class="formgrid">
                <div class="field">
                  <label for="mName">Client-facing model ID</label
                  ><input id="mName" placeholder="my-model" />
                </div>
                <div class="field">
                  <label for="mProvider">Connection</label
                  ><select id="mProvider"></select>
                </div>
                <div class="field">
                  <label for="mPmid">Upstream model ID</label
                  ><input id="mPmid" placeholder="Provider's model name" />
                </div>
                <div class="field">
                  <label for="mAlias">Alias (optional)</label
                  ><input id="mAlias" />
                </div>
                <div class="field">
                  <label for="mPool">Routing group (read-only)</label
                  ><select id="mPool">
                    <option value="">Direct connection</option></select
                  ><span class="hint"
                    >Pool assignment is managed by the operator CLI. New models
                    registered here use a direct connection.</span
                  >
                </div>
                <div class="field">
                  <label for="mDesc">Description</label><input id="mDesc" />
                </div>
                <div class="field">
                  <label for="mContext">Context limit (tokens)</label
                  ><input id="mContext" type="number" min="1" />
                </div>
                <div class="field">
                  <label for="mMaxOut">Maximum output (tokens)</label
                  ><input id="mMaxOut" type="number" min="1" />
                </div>
                <label class="check"
                  ><input id="mVision" type="checkbox" />Accepts images
                  natively</label
                ><label class="check"
                  ><input id="mEnabled" type="checkbox" checked />Enabled</label
                >
              </div>
              <details>
                <summary>Reasoning & pricing</summary>
                <div class="formgrid">
                  <div class="field">
                    <label for="mThinking">Reasoning mode</label
                    ><input
                      id="mThinking"
                      placeholder="always, optional, or none"
                    />
                  </div>
                  <div class="field">
                    <label for="mThinkingLevels">Reasoning levels</label
                    ><input
                      id="mThinkingLevels"
                      placeholder="low, medium, high"
                    />
                  </div>
                  <div class="field">
                    <label for="mThinkingFmt">Reasoning format</label
                    ><input id="mThinkingFmt" />
                  </div>
                  <div class="field">
                    <label for="mPricingStatus">Pricing status</label
                    ><select id="mPricingStatus">
                      <option value="unknown">Unknown</option>
                      <option value="metered">Metered</option>
                      <option value="unmetered">Unmetered</option>
                    </select>
                  </div>
                  <div class="field wide">
                    <label for="mPricing"
                      >Pricing JSON (USD per million tokens)</label
                    ><textarea
                      id="mPricing"
                      placeholder='{"input": 1.0, "output": 2.0}'
                    ></textarea>
                  </div>
                </div>
              </details>
              <div class="toolbar">
                <button class="btn secondary" id="previewModelBtn">
                  Preview route</button
                ><button class="btn" id="saveModelBtn">Save model</button
                ><button class="btn secondary" data-cancel-model>Cancel</button
                ><button class="btn danger" id="deleteModelBtn">
                  Delete model
                </button>
              </div>
              <div id="mMsg" class="msg" role="status"></div>
              <div id="previewPanel" class="hidden"></div>
            </details>
            <p class="mgmt-hint small">
              Read-only access. To register or edit models, see Settings.
            </p>
          </section>
          <section
            id="panel-connections"
            class="tab-panel"
            data-tab-panel="connections"
            role="tabpanel"
            aria-labelledby="tab-connections"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Connections</h1>
                <p>
                  Cloud providers, local runtimes, and the models they serve.
                </p>
              </div>
              <button class="btn" data-mgmt data-add-provider>
                Add a connection
              </button>
            </div>
            <div id="providersStatus" class="view-status" role="status"></div>
            <div class="filters">
              <label for="providerFilter"
                >Search<input
                  id="providerFilter"
                  type="search"
                  placeholder="Connection or host" /></label
              ><span class="meta"
                >Configuration readiness is not an upstream health check.</span
              >
            </div>
            <div class="scroll">
              <table id="providers" class="inventory">
                <thead>
                  <tr>
                    <th>Connection</th>
                    <th>Models</th>
                    <th>Configuration</th>
                    <th>Requests (7d)</th>
                    <th class="num">Cost (7d)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="5">Loading connections…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <details id="routingGroups">
              <summary>Routing groups (workspace pools)</summary>
              <p>
                Try these workspaces in order for the same model. Pools provide
                ordered failover, not load balancing.
              </p>
              <p class="small">
                Preference is based on local configuration and circuit state.
                Upstream model availability is not verified by this view.
              </p>
              <div id="poolsStatus" class="view-status" role="status"></div>
              <div id="poolCards" class="pool-grid"></div>
              <div class="sec-head">
                <h2>Workspaces</h2>
                <span class="meta"
                  >Each member shown once across all groups</span
                >
              </div>
              <div id="workspaceList"></div>
              <details id="workspaceRecovery">
                <summary>Databricks recovery instructions</summary>
                <p>
                  The repair command checks all OAuth-backed workspaces, not
                  just one routing group. It may prompt for login or
                  replacement, test models, and activate configuration changes
                  with rollback verification.
                </p>
                <pre>model-gateway workspace repair</pre>
                <button
                  class="btn secondary"
                  data-copy-command="model-gateway workspace repair"
                >
                  Copy repair-all command
                </button>
                <p class="small">
                  Copied commands run in your terminal, never automatically in
                  this dashboard. Workspace tests authenticate and may make real
                  inference requests with usage charges.
                </p>
              </details>
            </details>
            <details class="formset" id="providerFormset">
              <summary id="providerFormTitle">Add a connection</summary>
              <p class="small">
                Save the connection, check access, discover its models, then
                choose one to register. Saving applies immediately; API keys are
                write-only.
              </p>
              <div class="formgrid">
                <div class="field">
                  <label for="pId">Connection ID</label
                  ><input id="pId" placeholder="my-provider" />
                </div>
                <div class="field">
                  <label for="pProtocol">Protocol</label
                  ><select id="pProtocol">
                    <option value="openai">OpenAI-compatible</option>
                    <option value="anthropic">Anthropic-compatible</option>
                  </select>
                </div>
                <div class="field wide">
                  <label for="pBaseUrl">Base URL</label
                  ><input
                    id="pBaseUrl"
                    type="url"
                    placeholder="https://api.example.com/v1"
                  />
                </div>
                <div class="field wide">
                  <label for="pApiKey">API key</label
                  ><input
                    id="pApiKey"
                    type="password"
                    autocomplete="new-password"
                  /><span class="hint"
                    >Leave blank when editing to keep the saved key. Keys are
                    saved to a private 0600 key file and never shown.</span
                  >
                </div>
              </div>
              <div class="toolbar">
                <button class="btn" id="saveProviderBtn">Save connection</button
                ><button class="btn secondary" id="validateProviderBtn">
                  Check saved connection</button
                ><button class="btn secondary" id="discoverBtn">
                  Discover models</button
                ><button class="btn secondary" data-cancel-provider>
                  Cancel</button
                ><button class="btn danger" id="deleteProviderBtn">
                  Delete connection
                </button>
              </div>
              <p class="small">
                Check and Discover use the saved connection, not unsaved form
                changes. The check reads the upstream model inventory; it does
                not test inference.
              </p>
              <div id="pMsg" class="msg" role="status"></div>
              <div id="discoverPanel" class="hidden">
                <h3>Discovered models</h3>
                <p id="discoverMeta" class="meta"></p>
                <div class="scroll">
                  <table id="discoverTable">
                    <thead>
                      <tr>
                        <th>Upstream ID</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody></tbody>
                  </table>
                </div>
              </div>
            </details>
            <p class="mgmt-hint small">
              Read-only access. To add, edit, check, or discover a connection,
              see Settings. Workspace CLI commands are available as instructions
              only.
            </p>
          </section>
          <section
            id="panel-activity"
            class="tab-panel"
            data-tab-panel="activity"
            role="tabpanel"
            aria-labelledby="tab-activity"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Requests</h1>
                <p>Trace individual requests: route, outcome, timing, and cost.</p>
              </div>
            </div>
            <div class="sec-head">
              <h2>Recent requests</h2>
              <span class="meta" id="requestsScope">Latest 50 across all time</span>
            </div>
            <div class="filters">
              <label for="requestFilter"
                >Search<input
                  id="requestFilter"
                  type="search"
                  placeholder="Model, connection, or status" /></label
              ><label for="requestOutcome"
                >Outcome<select id="requestOutcome">
                  <option value="">All outcomes</option>
                  <option value="failed">Failures</option>
                  <option value="success">Successful</option>
                </select></label
              ><label for="requestLimit"
                >Show<select id="requestLimit">
                  <option value="50">Latest 50</option>
                  <option value="200">Latest 200</option>
                  <option value="500">Latest 500</option>
                </select></label
              >
            </div>
            <div id="requestsStatus" class="view-status" role="status"></div>
            <div class="scroll">
              <table id="recentReq" class="inventory">
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Model</th>
                    <th>Recorded connection</th>
                    <th>Outcome</th>
                    <th class="num">Tokens in / out</th>
                    <th class="num">Duration</th>
                    <th class="num">Cost</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="7">Loading requests…</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
          <section
            id="panel-catalog"
            class="tab-panel"
            data-tab-panel="catalog"
            role="tabpanel"
            aria-labelledby="tab-catalog"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Catalog</h1>
                <p>
                  Where cloud models come from: models.dev, your provider
                  order, and the model lines the gateway keeps up to date.
                </p>
              </div>
              <button class="btn" data-mgmt id="catalogSyncBtn">Sync now</button>
            </div>
            <div id="catalogStatus" class="view-status" role="status"></div>
            <div id="catalogMsg" class="msg" role="status"></div>
            <p id="catalogSummary" class="small"></p>
            <div id="catalogReview"></div>
            <section id="appDefaults" hidden>
              <div class="sec-head"><h2>App defaults</h2></div>
              <p class="small">Apps following a default pick it up on refresh. Saved model choices stay unchanged.
                Cloud Best follows tested Sol releases on the ChatGPT plan unless you pin one.</p>
              <div class="actions">
                <label for="recSlot">Default</label><select id="recSlot"></select>
                <span id="recCurrent" class="small"></span>
              </div>
              <div class="actions" data-mgmt>
                <label for="recModel">Model</label><select id="recModel"></select>
                <button class="btn" id="recApply">Approve</button>
                <button class="btn secondary" id="recBack">Roll back</button>
                <button class="btn secondary" id="recAuto">Follow newest Sol</button>
              </div>
              <div class="actions" id="recAlso" data-mgmt></div>
              <p id="recFacts" class="small" role="status"></p>
            </section>
            <div class="sec-head">
              <h2>Providers</h2>
              <button class="btn secondary" data-mgmt id="catalogResetRanking">
                Use default order
              </button>
            </div>
            <p class="small">
              A model is served by the first ready provider in this order that
              offers it. If that route is unavailable, the next one takes over.
            </p>
            <div class="scroll">
              <table id="catalogProviders" class="inventory">
                <thead>
                  <tr>
                    <th>Order</th>
                    <th>Provider</th>
                    <th>Status</th>
                    <th>Rule</th>
                    <th data-mgmt>Move</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="5">Loading providers…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="sec-head"><h2>Model lines</h2></div>
            <p class="small">
              A line is one model across its versions, such as Claude Opus or
              Gemini Neon. A followed line loads its newest model; requests for
              its older models go to the newest one, unless you pin them or an
              app's profile uses them.
            </p>
            <div class="filters">
              <label for="lineFilter"
                >Search<input
                  id="lineFilter"
                  type="search"
                  placeholder="Lab, line or model" /></label
              ><label for="lineShow"
                >Show<select id="lineShow">
                  <option value="followed">Followed lines</option>
                  <option value="">All lines</option>
                </select></label
              >
            </div>
            <div class="scroll">
              <table id="catalogLines" class="inventory">
                <thead>
                  <tr>
                    <th>Line</th>
                    <th>Newest model</th>
                    <th>Following</th>
                    <th data-mgmt>Change</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="4">Loading model lines…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="sec-head"><h2>Browse models.dev</h2></div>
            <p class="small">
              Every model your connected providers offer. Turn one on to load
              it without following its line.
            </p>
            <div class="filters">
              <label for="dirSearch"
                >Search<input
                  id="dirSearch"
                  type="search"
                  placeholder="Model, lab or line" /></label
              ><label for="dirProvider"
                >Provider<select id="dirProvider">
                  <option value="">All providers</option>
                </select></label
              >
            </div>
            <div id="dirStatus" class="view-status" role="status"></div>
            <div class="scroll">
              <table id="dirModels" class="inventory">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Price per million tokens</th>
                    <th>Context</th>
                    <th>Status</th>
                    <th data-mgmt>Action</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="5">Open this tab to browse.</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
          <section
            id="panel-usage"
            class="tab-panel"
            data-tab-panel="usage"
            role="tabpanel"
            aria-labelledby="tab-usage"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Usage & cost</h1>
                <p>What each model cost and how much it was used.</p>
              </div>
            </div>
            <div class="sec-head">
              <div class="segmented" id="winSeg" aria-label="Usage window">
                <button data-w="24h" aria-pressed="false">24 hours</button
                ><button data-w="7d" aria-pressed="true">7 days</button
                ><button data-w="30d" aria-pressed="false">30 days</button
                ><button data-w="90d" aria-pressed="false">90 days</button
                ><button data-w="" aria-pressed="false">All time</button>
              </div>
              <form class="range-form" id="customWindow">
                <label for="customDays"
                  >Last N days<input
                    id="customDays"
                    required
                    type="number"
                    min="1"
                    max="3650"
                    step="1"
                    inputmode="numeric"
                /></label>
                <button class="btn secondary" type="submit">Show</button>
              </form>
            </div>
            <p id="usageRange" class="meta">Last 7 days</p>
            <div id="usageErr" class="inline-err hidden" role="alert"></div>
            <div class="strip">
              <div class="stat">
                <span class="label">Known cost</span
                ><span class="value" id="uCost">Not loaded</span
                ><span class="detail" id="uCostDetail"></span>
              </div>
              <div class="stat">
                <span class="label">Requests</span
                ><span class="value" id="uRequests">Not loaded</span
                ><span class="detail" id="uRequestsDetail"></span>
              </div>
              <div class="stat">
                <span class="label">Tokens</span
                ><span class="value" id="uTokens">Not loaded</span
                ><span class="detail" id="uTokensDetail"></span>
              </div>
              <div class="stat">
                <span class="label">Average duration</span
                ><span class="value" id="uLatency">Not loaded</span
                ><span class="detail" id="uLatencyDetail"></span>
              </div>
            </div>
            <div class="filters">
              <label for="chartModel"
                >Chart<select id="chartModel">
                  <option value="">All models</option>
                </select></label
              >
            </div>
            <div id="usageChart"></div>
            <div class="sec-head">
              <h2>By model</h2>
              <div class="filters" style="margin: 0">
                <label for="usageFilter"
                  >Filter<input
                    id="usageFilter"
                    type="search"
                    placeholder="Model or connection"
                /></label>
              </div>
            </div>
            <div class="scroll">
              <table id="usageByModel" class="inventory">
                <thead>
                  <tr>
                    <th><button class="sort" data-sort="model">Model</button></th>
                    <th class="num">
                      <button class="sort" data-sort="requests">Requests</button>
                    </th>
                    <th class="num">
                      <button class="sort" data-sort="errors">Errors</button>
                    </th>
                    <th class="num">
                      <button class="sort" data-sort="tokens">Tokens in / out</button>
                    </th>
                    <th class="num">
                      <button class="sort" data-sort="avg_latency_ms">Avg duration</button>
                    </th>
                    <th class="num">
                      <button class="sort" data-sort="cost_usd">Known cost</button>
                    </th>
                    <th>Share of cost</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
            <p class="small" style="margin-top: 8px">
              Requests are grouped under their catalog model, whichever alias or
              upstream ID the client sent. Names no longer in the catalog are
              listed as recorded.
            </p>
            <details>
              <summary>Token accounting by model</summary>
              <div class="scroll">
                <table id="tokenAccounting">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th class="num">Input</th>
                      <th class="num">Output</th>
                      <th class="num">Cached read</th>
                      <th class="num">Reasoning</th>
                      <th class="num">Usage reported</th>
                      <th class="num">Cost known</th>
                    </tr>
                  </thead>
                  <tbody></tbody>
                </table>
              </div>
            </details>
            <div class="sec-head"><h2>By connection</h2></div>
            <div class="scroll">
              <table id="usageByProvider">
                <thead>
                  <tr>
                    <th>Connection</th>
                    <th class="num">Requests</th>
                    <th class="num">Errors</th>
                    <th class="num">Known cost</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
            <div class="sec-head">
              <h2>Cost limits</h2>
              <button class="btn secondary" data-mgmt data-add-cost-limit id="addCostLimitBtn">
                Add policy
              </button>
            </div>
            <p class="small">
              Each policy tracks spend in its own billing window (independent of
              the usage window above). Provider policies set to fallback route
              bare model names to the fallback provider once reached.
            </p>
            <div id="costLimitsStatus" class="view-status" role="status"></div>
            <div class="scroll">
              <table id="costLimitsTable" class="inventory">
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>Scope</th>
                    <th>Action</th>
                    <th>Window</th>
                    <th class="num">Spent / Limit</th>
                    <th>Progress</th>
                    <th data-mgmt>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="7">Loading cost limits…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <details class="formset" id="costLimitFormset">
              <summary id="costLimitFormTitle">Add or edit a cost-limit policy</summary>
              <div class="formgrid">
                <div class="field">
                  <label for="clId">Policy ID</label
                  ><input
                    id="clId"
                    placeholder="google-monthly-40"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint"
                    >Lowercase letters, digits, hyphens, underscores, or dots.</span
                  >
                </div>
                <div class="field">
                  <label for="clLabel">Label</label
                  ><input
                    id="clLabel"
                    placeholder="Google $40/mo (fallback to OpenRouter)"
                    autocomplete="off"
                  /><span class="hint">Optional display name for this rule.</span>
                </div>
                <div class="field">
                  <label for="clScopeType">Scope</label
                  ><select id="clScopeType">
                    <option value="provider">Single provider</option>
                    <option value="providers">Provider list</option>
                    <option value="account">Provider account</option>
                    <option value="source">Caller source</option>
                    <option value="global">Global (all providers)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="clScopeValue" id="clScopeValueLabel">Provider ID</label
                  ><input
                    id="clScopeValue"
                    placeholder="google"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint" id="clScopeValueHint"
                    >Provider ID from Connections (e.g. <code>google</code>).</span
                  >
                </div>
                <div class="field">
                  <label for="clAction">When exceeded</label
                  ><select id="clAction">
                    <option value="block">Block requests</option>
                    <option value="fallback">Fallback to another provider</option>
                    <option value="alert">Soft alert only</option>
                  </select>
                </div>
                <div class="field">
                  <label for="clFallback">Fallback provider</label
                  ><input
                    id="clFallback"
                    placeholder="openrouter"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint"
                    >Optional for single-provider fallback; leave blank for the
                    next ranked provider.</span
                  >
                </div>
                <div class="field">
                  <label for="clWindow">Billing window</label
                  ><select id="clWindow">
                    <option value="calendar_month">Calendar month</option>
                    <option value="calendar_day">Calendar day</option>
                    <option value="calendar_week">Calendar week</option>
                    <option value="rolling_hours">Rolling hours</option>
                    <option value="rolling_days">Rolling days</option>
                    <option value="interval">Fixed interval (days)</option>
                    <option value="lifetime">Lifetime</option>
                  </select>
                </div>
                <div class="field">
                  <label for="clLimit">Limit (USD)</label
                  ><input
                    id="clLimit"
                    type="number"
                    min="0.01"
                    step="0.01"
                    placeholder="40.00"
                    inputmode="decimal"
                  />
                </div>
                <div class="field">
                  <label for="clWindowParam" id="clWindowParamLabel">Reset day (1–28)</label
                  ><input
                    id="clWindowParam"
                    placeholder="1"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint" id="clWindowParamHint"
                    >Day of month when the window resets (default 1).</span
                  >
                </div>
                <div class="field">
                  <label for="clTimezone">Timezone</label
                  ><input
                    id="clTimezone"
                    placeholder="America/New_York"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint">IANA timezone (optional; defaults to gateway local).</span>
                </div>
                <label class="check"
                  ><input id="clEnabled" type="checkbox" checked /> Policy enabled</label
                >
              </div>
              <div class="toolbar">
                <button class="btn" id="saveCostLimitBtn" data-mgmt>Save policy</button
                ><button class="btn secondary" data-cancel-cost-limit type="button">
                  Cancel
                </button>
              </div>
              <div id="clMsg" class="msg" role="status"></div>
            </details>
            <div class="sec-head">
              <h2>Recent alerts</h2>
              <button class="btn secondary" data-mgmt id="testAlertBtn">
                Send test alert
              </button>
            </div>
            <div id="alertsStatus" class="view-status" role="status"></div>
            <div class="scroll">
              <table id="alertsTable" class="inventory">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Severity</th>
                    <th>Alert</th>
                    <th>Status</th>
                    <th data-mgmt>Action</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="5">Loading alerts…</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
          <section
            id="panel-consumers"
            class="tab-panel"
            data-tab-panel="consumers"
            role="tabpanel"
            aria-labelledby="tab-consumers"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Consumers</h1>
                <p>
                  Projects that call the gateway with their own credential, and
                  the routing profiles they publish.
                </p>
              </div>
              <button class="btn" data-mgmt data-add-consumer>
                Add a credential
              </button>
            </div>
            <div id="consumersStatus" class="view-status" role="status"></div>
            <section
              id="newKeyPanel"
              class="notice warn"
              aria-labelledby="newKeyTitle"
              hidden
            >
              <h2 id="newKeyTitle">Copy the new key now</h2>
              <p id="newKeyMeta"></p>
              <div class="field">
                <label for="newKeyValue">Key</label
                ><input
                  id="newKeyValue"
                  readonly
                  autocomplete="off"
                  spellcheck="false"
                />
              </div>
              <div class="toolbar" style="margin: 12px 0">
                <button class="btn" id="copyNewKeyBtn">Copy key</button
                ><button class="btn secondary" id="dismissNewKeyBtn">
                  I've saved it
                </button>
              </div>
              <p class="small">
                This key is not shown again. Reloading or locking this page
                discards it; rotate the credential if it is lost.
              </p>
            </section>
            <div class="sec-head"><h2>Credentials</h2></div>
            <div class="scroll">
              <table id="consumers" class="inventory">
                <thead>
                  <tr>
                    <th>Credential</th>
                    <th>Access</th>
                    <th>Key file</th>
                    <th data-mgmt>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  <tr class="empty">
                    <td colspan="4">Loading credentials…</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <details class="formset" id="consumerFormset">
              <summary>Add a credential</summary>
              <p class="small">
                Creates <code>&lt;consumer&gt;-&lt;role&gt;</code> with a
                generated key in a private 0600 key file. The key is shown once.
              </p>
              <div class="formgrid">
                <div class="field">
                  <label for="cConsumer">Consumer ID</label
                  ><input
                    id="cConsumer"
                    placeholder="myai"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint"
                    >Lowercase letters, digits, or hyphens. With the role
                    suffix, the credential ID must be 32 characters or
                    fewer.</span
                  >
                </div>
                <div class="field">
                  <label for="cRole">Role</label
                  ><select id="cRole">
                    <option value="runtime">Runtime — read and invoke profiles</option>
                    <option value="deployer">Deployer — read and publish profiles</option>
                    <option value="manager">Manager — keys and new models for listed providers</option>
                  </select>
                </div>
                <div class="field wide">
                  <label for="cProviders">Managed providers</label
                  ><input
                    id="cProviders"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint"
                    >Manager role only. Comma-separated provider IDs it may
                    administer, for example <code>fireworks</code>.</span
                  >
                </div>
                <div class="field wide">
                  <label for="cNamespaces">Profile namespaces</label
                  ><input
                    id="cNamespaces"
                    autocomplete="off"
                    spellcheck="false"
                  /><span class="hint"
                    >Comma-separated. Leave blank to use the consumer ID.</span
                  >
                </div>
                <label class="check"
                  ><input id="cDirect" type="checkbox" /> Also allow explicit
                  catalog models outside profiles</label
                >
              </div>
              <div class="toolbar">
                <button class="btn" id="saveConsumerBtn">
                  Create credential</button
                ><button class="btn secondary" data-cancel-consumer>
                  Cancel
                </button>
              </div>
              <div id="cMsg" class="msg" role="status"></div>
            </details>
            <details class="formset" id="consumerConfirm" hidden>
              <summary id="consumerConfirmTitle">Confirm change</summary>
              <p id="consumerConfirmWarn" class="notice warn"></p>
              <div class="field">
                <label for="cConfirm" id="cConfirmLabel"
                  >Type the credential ID to confirm</label
                ><input id="cConfirm" autocomplete="off" spellcheck="false" />
              </div>
              <div class="toolbar">
                <button class="btn danger" id="confirmConsumerBtn">
                  Confirm</button
                ><button class="btn secondary" data-cancel-consumer-confirm>
                  Cancel
                </button>
              </div>
              <div id="ccMsg" class="msg" role="status"></div>
            </details>
            <p class="mgmt-hint small">
              Read-only access. Credential changes need write access (see
              Settings) or <code>model-gateway consumer</code> on the gateway
              host.
            </p>
            <div class="sec-head"><h2>Profiles</h2></div>
            <p class="small">
              Read-only. Consumers publish profiles with their deployer
              credential; the gateway keeps every version.
            </p>
            <div id="profilesStatus" class="view-status" role="status"></div>
            <div id="profiles"></div>
          </section>
          <section
            id="panel-settings"
            class="tab-panel"
            data-tab-panel="settings"
            role="tabpanel"
            aria-labelledby="tab-settings"
            tabindex="0"
          >
            <div class="page-head">
              <div>
                <h1>Settings & diagnostics</h1>
                <p>Access controls and technical details for this gateway.</p>
              </div>
            </div>
            <section class="detail-section">
              <h2>Management access</h2>
              <p id="managementState" style="margin-top: 12px"></p>
              <p class="small">
                The operator controls write access with
                <code>MODEL_GATEWAY_ADMIN_WRITES</code> in the gateway service
                environment. A fresh <code>model-gateway install</code> enables it
                unless installed with <code>MODEL_GATEWAY_ADMIN_WRITES=false</code>.
                This browser cannot change it. Writes update the machine-local
                configuration immediately.
              </p>
            </section>
            <section class="detail-section">
              <h2>Runtime</h2>
              <div id="runtimeDetails" class="kv-grid"></div>
            </section>
            <section class="detail-section">
              <h2>Backups & export</h2>
              <div id="backupsStatus" class="view-status" role="status"></div>
              <p class="small">
                The gateway copies a file into this private directory before
                each change it makes. Restoring one is a host operation.
              </p>
              <div id="backupDetails" class="kv-grid"></div>
              <div class="scroll">
                <table id="backupGenerations" class="inventory">
                  <thead>
                    <tr>
                      <th>File</th>
                      <th class="num">Kept</th>
                      <th>Newest</th>
                      <th>Oldest</th>
                    </tr>
                  </thead>
                  <tbody></tbody>
                </table>
              </div>
              <h3 style="margin-top: 24px">Portable bundle</h3>
              <p class="small">
                Connections, models, and profiles for moving to another
                machine. API keys, access settings, federation, and machine
                paths stay here; the target supplies its own keys.
              </p>
              <div id="bundleDetails" class="kv-grid"></div>
              <div class="toolbar">
                <button class="btn secondary" id="downloadBundleBtn">
                  Download bundle
                </button>
              </div>
              <p class="small">
                On the target machine, run
                <code>model-gateway bundle import FILE --dry-run</code>, then
                again without <code>--dry-run</code>.
              </p>
              <div id="bundleMsg" class="msg" role="status"></div>
            </section>
            <details>
              <summary>Protocol diagnostics</summary>
              <p>
                <a
                  id="thinkingLink"
                  href="/v1/debug/thinking"
                  target="_blank"
                  rel="noopener"
                  >Open reasoning diagnostics</a
                >
              </p>
              <p class="small">
                Client authentication is separate. If this link returns
                Unauthorized, use an authenticated HTTP client. No key is
                included in this URL.
              </p>
            </details>
          </section>
        </div>
      </main>
    </div>
    <div id="drawerScrim" class="drawer-scrim" hidden></div>
    <aside
      id="drawer"
      class="drawer"
      role="dialog"
      aria-modal="true"
      aria-label="Details"
      tabindex="-1"
      hidden
    >
      <div id="drawerBody" aria-live="polite"></div>
    </aside>
    <div id="toast" class="toast hidden" role="status"></div>
    <script>
      (() => {
        "use strict";
        const $ = (id) => document.getElementById(id);
        const STORAGE_KEY = "mg-admin-key";
        const BASE_PATH = (() => {
          const i = location.pathname.indexOf("/admin");
          return i > 0 ? location.pathname.slice(0, i).replace(/\/$/, "") : "";
        })();
        const api = (path) => BASE_PATH + path;
        const esc = (value) =>
          String(value ?? "").replace(
            /[&<>"']/g,
            (c) =>
              ({
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;",
              })[c],
          );
        const text = (value) =>
          value === null || value === undefined || value === ""
            ? "Not recorded"
            : String(value);
        const num = (value) =>
          value == null ? "Not recorded" : Number(value).toLocaleString();
        function cost(value) {
          if (value == null) return "Unknown";
          const v = Number(value);
          if (v === 0) return "$0";
          if (v < 0.0001) return "<$0.0001";
          if (v < 1) return "$" + v.toPrecision(2);
          return (
            "$" +
            v.toLocaleString(undefined, {
              minimumFractionDigits: 2,
              maximumFractionDigits: 2,
            })
          );
        }
        const localProviders = new Set(["omlx", "media"]);
        // A local runtime's zero cost is "no charge", not a cheap cloud request.
        const costCell = (value, local) =>
          value === 0 && local ? '<span class="muted">Local</span>' : cost(value);
        const compact = (value) =>
          value == null
            ? "Not recorded"
            : new Intl.NumberFormat(undefined, {
                notation: "compact",
                maximumFractionDigits: 1,
              }).format(value);
        const plural = (n, word) =>
          num(n) + " " + word + (Number(n) === 1 ? "" : "s");
        const gigabytes = (bytes) =>
          bytes == null
            ? "size not recorded"
            : (bytes >= 1e11
                ? Math.round(bytes / 1e9)
                : (bytes / 1e9).toFixed(1)) + " GB";
        function ago(ts) {
          if (!ts) return "Not recorded";
          const s = Math.max(0, Date.now() / 1000 - ts);
          if (s < 45) return "just now";
          if (s < 3600) return Math.max(1, Math.round(s / 60)) + " min ago";
          if (s < 86400) return Math.round(s / 3600) + " h ago";
          if (s < 86400 * 7) return Math.round(s / 86400) + " d ago";
          const d = new Date(ts * 1000);
          return d.toLocaleDateString([], {
            month: "short",
            day: "numeric",
            ...(d.getFullYear() !== new Date().getFullYear()
              ? { year: "numeric" }
              : {}),
          });
        }
        function clock(ts) {
          const d = new Date(ts * 1000);
          return d.toDateString() === new Date().toDateString()
            ? d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
            : d.toLocaleString([], {
                month: "short",
                day: "numeric",
                hour: "numeric",
                minute: "2-digit",
              });
        }
        function duration(value) {
          if (value == null) return "Not recorded";
          const s = Number(value) / 1000;
          return s < 1
            ? Math.round(value) + " ms"
            : s < 60
              ? s.toFixed(1) + " s"
              : Math.floor(s / 60) + "m " + Math.round(s % 60) + "s";
        }
        const when = (r) =>
          r.ts ? new Date(r.ts * 1000).toLocaleString() : text(r.ts_iso);
        const stamp = () => new Date().toLocaleTimeString();
        const pill = (kind, label) =>
          '<span class="pill ' + kind + '">' + esc(label) + "</span>";
        const button = (attr, id, label, cls = "linklike") =>
          '<button type="button" class="' +
          cls +
          '" ' +
          attr +
          '="' +
          esc(id) +
          '">' +
          esc(label) +
          "</button>";
        const kv = (label, value) =>
          '<div class="kv-item"><span class="k">' +
          esc(label) +
          '</span><span class="v">' +
          value +
          "</span></div>";
        function windowLabel(w) {
          if (!w) return "All time";
          const n = Number(w.slice(0, -1));
          return w.endsWith("h")
            ? n === 1
              ? "Last hour"
              : "Last " + n + " hours"
            : n === 1
              ? "Last day"
              : "Last " + n + " days";
        }
        const RUNTIME_POLL_MS = 5000;
        const tabs = [
          "overview",
          "models",
          "catalog",
          "usage",
          "activity",
          "connections",
          "consumers",
          "settings",
        ];
        const aliases = {
          providers: "connections",
          pools: "connections",
          presets: "models",
          debug: "settings",
        };
        const cache = {},
          failures = {},
          fresh = {},
          loadedGeneration = {},
          checks = new Map();
        let unlocked = false,
          generation = 0,
          sessionEpoch = 0,
          mutationBusy = false,
          refreshing = false,
          currentTab = "overview",
          currentWindow = "7d",
          usageSeq = 0,
          runtimeSeq = 0,
          runtimeTimer = null,
          runtimeSignature = "",
          modelWindow = "7d",
          modelUsageSeq = 0,
          usageSort = { key: "cost_usd", dir: -1 },
          detailSeq = 0,
          detailKind = null,
          detailName = null,
          returnFocus = null,
          toastTimer;
        let editingProvider = null,
          editingModel = null;
        const modelName = (m) => m.name || m.id;
        const models = () => {
          const seen = new Set();
          return (cache.models?.models || []).filter((m) => {
            const n = modelName(m);
            if (!n || seen.has(n)) return false;
            seen.add(n);
            return true;
          });
        };
        const providers = () => cache.providers?.providers || [];
        const pools = () => cache.pools?.pools || [];
        const memberRows = () => pools().flatMap((p) => p.members || []);
        const findModel = (name) =>
          models().find((m) =>
            [
              modelName(m),
              m.alias,
              m.provider_model_id,
              m.omlx_id,
              ...(m.routable_ids || []),
            ].includes(name),
          );
        const modelLink = (name) =>
          findModel(name)
            ? button("data-open-model", modelName(findModel(name)), name)
            : esc(text(name));
        const providerLink = (id) =>
          providers().some((p) => p.id === id)
            ? button("data-open-provider", id, id)
            : esc(text(id));
        const modelPools = (m) =>
          pools().filter((p) => (p.models || []).includes(modelName(m)));
        function locality(m) {
          if (m.locality) return m.locality;
          const ids = m.declared_providers || [
            m.configured_provider || m.provider,
          ];
          const local = ids.some((id) => localProviders.has(id));
          return local
            ? ids.some((id) => !localProviders.has(id))
              ? "mixed"
              : "local"
            : "cloud";
        }
        function modelAvailability(m) {
          return m.enabled === false
            ? pill("muted", "Disabled")
            : m.available
              ? pill("ok", "Configured")
              : m.needs_attention
                ? pill("warn", "Needs attention")
                : pill(
                    "muted",
                    m.provider_state === "disabled"
                      ? "Connection disabled"
                      : "Not connected",
                  );
        }
        function keySourceText(p) {
          const sources = {
            file: "Present (hidden) · private key file",
            env: "Present (hidden) · environment variable",
            inline: "Present (hidden) · inline in config.yaml",
            default: "Built-in local default",
            chatgpt_sign_in: "Signed in with ChatGPT",
          };
          if (p.api_key_source === "chatgpt_sign_in" && !p.has_api_key) return "Not signed in with ChatGPT";
          return (p.has_api_key && sources[p.api_key_source]) ||
            (p.has_api_key ? "Present (hidden)" : "Missing");
        }
        function keyWarningsText(warnings) {
          const names = {
            inline_api_key:
              "API key is stored inline in config.yaml (and its backups). Run `model-gateway secrets migrate` to move it to a private key file.",
            inline_api_key_shadows_file:
              "An inline API key in config.yaml overrides this connection's key file. Run `model-gateway secrets migrate` to consolidate them.",
          };
          return (warnings || []).map((w) => names[w] || w.replace(/_/g, " ")).join(" ");
        }
        function issuesText(issues) {
          const names = {
            circuit_open: "temporarily skipped after failures",
            missing_api_key: "API key missing",
            missing_base_url: "base URL missing",
            unreadable_api_key_file: "API key file missing or unreadable",
            provider_disabled: "disabled",
            disabled: "disabled",
          };
          return (issues || [])
            .map((i) => names[i] || i.replace(/_/g, " "))
            .join(", ");
        }
        function associatedModels(p) {
          return models().filter(
            (m) =>
              m.enabled !== false &&
              ((
                m.declared_providers || [m.configured_provider || m.provider]
              ).includes(p.id) ||
                modelPools(m).some((g) =>
                  g.members.some((w) => w.id === p.id),
                )),
          );
        }
        function recentFor(id) {
          return (
            memberRows().find((p) => p.id === id)?.recent ||
            (cache.pools?.standalone_providers || []).find((p) => p.id === id)
              ?.recent
          );
        }
        function configReady(p) {
          return p.ready && !!p.base_url && p.has_api_key;
        }
        function connectionPill(p, complete) {
          if (configReady(p)) return pill("ok", complete);
          if (p.state === "not_connected") return pill("muted", "Not connected");
          if (p.state === "disabled") return pill("muted", "Disabled");
          return pill("warn", "Needs configuration");
        }
        function outcome(r) {
          return r.error || (r.status != null && r.status >= 400)
            ? "failed"
            : r.status >= 200 && r.status < 300
              ? "success"
              : "unknown";
        }
        const outcomePill = (r) =>
          pill(
            outcome(r) === "failed"
              ? "bad"
              : outcome(r) === "success"
                ? "ok"
                : "muted",
            outcome(r) === "failed"
              ? "Failed" + (r.status ? " · " + r.status : "")
              : outcome(r) === "success"
                ? "Success"
                : "Not recorded",
          );
        function toast(message) {
          clearTimeout(toastTimer);
          $("toast").textContent = message;
          $("toast").classList.remove("hidden");
          toastTimer = setTimeout(
            () => $("toast").classList.add("hidden"),
            3500,
          );
        }
        async function copy(value) {
          try {
            if (navigator.clipboard?.writeText)
              await navigator.clipboard.writeText(value);
            else {
              const t = document.createElement("textarea");
              t.value = value;
              t.style.position = "fixed";
              t.style.left = "-10000px";
              document.body.append(t);
              t.select();
              try {
                if (!document.execCommand("copy"))
                  throw new Error("Copy unavailable");
              } finally {
                t.remove();
              }
            }
            toast("Copied to clipboard");
          } catch {
            toast("Copy unavailable. Select and copy the displayed text.");
          }
        }
        class AuthError extends Error {}
        async function request(path, method = "GET", body) {
          const epoch = sessionEpoch;
          const headers = {};
          const key = $("adminKey").value.trim();
          if (key) headers.Authorization = "Bearer " + key;
          if (body !== undefined) headers["Content-Type"] = "application/json";
          const response = await fetch(api(path), {
            method,
            headers,
            ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
          });
          if (response.status === 401)
            throw new AuthError(
              "Your admin key was rejected. Unlock with a valid key.",
            );
          if (method !== "GET" && epoch !== sessionEpoch)
            throw new Error(
              "The admin session changed while the operation was in progress. Refresh to inspect the result.",
            );
          const raw = await response.text();
          let data;
          try {
            data = JSON.parse(raw);
          } catch {
            data = {};
          }
          if (!response.ok)
            throw new Error(
              data.error?.message ||
                (typeof data.detail === "string" ? data.detail : "") ||
                "Request failed (HTTP " + response.status + "). Try again.",
            );
          return data;
        }
        function setStatus(id, message, bad = false) {
          if (!id) return;
          $(id).textContent = message;
          $(id).classList.toggle("warn-c", bad);
        }
        function updateErrors() {
          const entries = Object.entries(failures);
          $("dashErr").textContent = entries
            .map(([name, msg]) => name + ": " + msg)
            .join(" ");
          $("dashErr").classList.toggle("hidden", !entries.length);
        }
        function renderAll() {
          renderHealth();
          renderRuntime();
          renderOverview();
          renderModels();
          renderProviders();
          renderPools();
          renderPresets();
          renderRequests();
          renderConsumers();
          renderProfiles();
          renderBackups();
          renderCatalog();
          renderCostLimits();
          renderAlerts();
        }
        async function loadResource(key, path, label, statusId, gen) {
          setStatus(statusId, "Refreshing " + label.toLowerCase() + "…");
          try {
            const data = await request(path);
            if (gen !== generation || !unlocked) return;
            cache[key] = data;
            loadedGeneration[key] = gen;
            fresh[key] = stamp();
            delete failures[label];
            setStatus(statusId, "Updated " + fresh[key]);
            renderAll();
          } catch (e) {
            if (gen !== generation) return;
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            failures[label] =
              (cache[key]
                ? "Showing stale data from " + fresh[key] + ". "
                : "Data unavailable. ") + e.message;
            setStatus(statusId, failures[label], true);
            renderAll();
          } finally {
            if (gen === generation) updateErrors();
          }
        }
        async function refresh() {
          if (!unlocked || refreshing) return;
          refreshing = true;
          const gen = ++generation;
          $("refreshBtn").disabled = true;
          document.body.dataset.writes = "false";
          try {
            await Promise.all([
              loadResource("status", "/admin/api/status", "Gateway", null, gen),
              loadResource(
                "providers",
                "/admin/api/providers",
                "Connections",
                "providersStatus",
                gen,
              ),
              loadResource(
                "models",
                "/admin/api/models",
                "Models",
                "modelsStatus",
                gen,
              ),
              loadResource(
                "pools",
                "/admin/api/workspace-pools",
                "Routing groups",
                "poolsStatus",
                gen,
              ),
              loadResource(
                "presets",
                "/admin/api/presets",
                "Model groups",
                null,
                gen,
              ),
              loadResource(
                "validation",
                "/admin/api/config/validation",
                "Configuration",
                null,
                gen,
              ),
              loadResource(
                "requests",
                "/admin/api/requests?limit=" + $("requestLimit").value,
                "Requests",
                "requestsStatus",
                gen,
              ),
              loadResource(
                "overviewUsage",
                "/admin/api/usage?window=7d",
                "Overview usage",
                "overviewUsageStatus",
                gen,
              ),
              loadResource(
                "modelUsage",
                "/admin/api/usage?window=30d",
                "Model usage",
                null,
                gen,
              ),
              loadUsage(currentWindow, gen),
              loadResource(
                "costLimits",
                "/admin/api/cost-limits",
                "Cost limits",
                "costLimitsStatus",
                gen,
              ),
              loadResource(
                "alerts",
                "/admin/api/alerts?limit=50",
                "Alerts",
                "alertsStatus",
                gen,
              ),
              loadRuntime(gen),
              loadResource(
                "consumers",
                "/admin/api/consumers",
                "Consumers",
                "consumersStatus",
                gen,
              ),
              loadResource(
                "directory",
                "/admin/api/directory",
                "Catalog",
                "catalogStatus",
                gen,
              ),
              loadResource(
                "profiles",
                "/admin/api/profiles",
                "Profiles",
                "profilesStatus",
                gen,
              ),
              loadResource(
                "backups",
                "/admin/api/backups",
                "Backups",
                "backupsStatus",
                gen,
              ),
              loadResource(
                "bundle",
                "/admin/api/bundle/manifest",
                "Bundle",
                null,
                gen,
              ),
            ]);
          } finally {
            refreshing = false;
            $("refreshBtn").disabled = false;
            if (gen === generation) {
              renderAll();
              applyHash();
            }
          }
        }
        function lock(message = "") {
          ++sessionEpoch;
          ++generation;
          ++detailSeq;
          ++usageSeq;
          ++runtimeSeq;
          clearTimeout(runtimeTimer);
          runtimeSignature = "";
          unlocked = false;
          document.body.dataset.unlocked = "false";
          document.body.dataset.writes = "false";
          closeDrawer({ skipHash: true });
          for (const key of Object.keys(cache)) delete cache[key];
          for (const key of Object.keys(failures)) delete failures[key];
          for (const key of Object.keys(fresh)) delete fresh[key];
          checks.clear();
          resetProvider();
          resetModel();
          clearNewKey();
          resetConsumer();
          resetConsumerConfirm();
          resetCostLimit();
          $("dash").classList.add("hidden");
          $("lockedView").classList.remove("hidden");
          $("lockBtn").classList.add("hidden");
          $("unlockBtn").classList.remove("hidden");
          $("adminKey").value = "";
          $("adminKey").type = "password";
          $("keyToggle").textContent = "Show";
          $("keyToggle").setAttribute("aria-label", "Show admin key");
          $("lockedErr").textContent = message;
          $("lockedErr").classList.toggle("hidden", !message);
          try {
            sessionStorage.removeItem(STORAGE_KEY);
          } catch {}
          $("adminKey").focus();
        }
        async function unlock() {
          if (refreshing) return;
          unlocked = true;
          document.body.dataset.unlocked = "true";
          $("lockedView").classList.add("hidden");
          $("dash").classList.remove("hidden");
          $("unlockBtn").classList.add("hidden");
          $("lockBtn").classList.remove("hidden");
          renderAll();
          await refresh();
          if (unlocked && $("drawer").hidden) $("tab-" + currentTab).focus();
          if (unlocked)
            try {
              sessionStorage.setItem(STORAGE_KEY, $("adminKey").value.trim());
            } catch {}
        }
        function setHash(tab, detail) {
          const name = aliases[tab] || tab;
          const hash =
            "#" + name + (detail ? "/" + encodeURIComponent(detail) : "");
          if (location.hash !== hash) history.pushState(null, "", hash);
        }
        function showTab(tab, opts = {}) {
          const mapped = aliases[tab] || tab;
          currentTab = tabs.includes(mapped) ? mapped : "overview";
          for (const b of document.querySelectorAll("[data-tab]")) {
            const selected = b.dataset.tab === currentTab;
            b.setAttribute("aria-selected", String(selected));
            b.tabIndex = selected ? 0 : -1;
          }
          for (const p of document.querySelectorAll("[data-tab-panel]"))
            p.classList.toggle("active", p.dataset.tabPanel === currentTab);
          if (tab === "pools") $("routingGroups").open = true;
          if (tab === "presets") $("presetSection").open = true;
          if (!opts.skipHash) setHash(currentTab);
          if (!unlocked) return;
          if (currentTab === "catalog" && !cache.directoryModels) loadDirectoryModels();
          if (!runtimeTab()) clearTimeout(runtimeTimer);
          else if (!cache.runtimeAt || Date.now() - cache.runtimeAt > RUNTIME_POLL_MS)
            loadRuntime();
          else scheduleRuntime();
        }
        const runtimeTab = () => ["overview", "models"].includes(currentTab);
        function applyHash() {
          const [tab, raw] = location.hash.replace(/^#/, "").split("/");
          if (tab === "main-content") return;
          showTab(tab || "overview", { skipHash: true });
          if (!unlocked) return;
          let name = "";
          try {
            name = decodeURIComponent(raw || "");
          } catch {
            toast("This detail link is invalid.");
          }
          if (name && tab === "models")
            showModelDetail(name, { skipHash: true });
          else if (name && ["providers", "connections"].includes(tab))
            showProviderDetail(name, { skipHash: true });
          else if (name && ["usage", "activity"].includes(tab))
            showRequestDetail(name, { skipHash: true });
          else closeDrawer({ skipHash: true });
        }
        function renderHealth() {
          const s = cache.status,
            v = cache.validation;
          $("sService").innerHTML = s
            ? pill(
                failures.Gateway ? "warn" : "ok",
                failures.Gateway
                  ? "Gateway status stale"
                  : "Gateway responding",
              )
            : "Checking gateway…";
          $("sConfig").textContent = v
            ? failures.Configuration
              ? "Configuration status stale"
              : v.ok
                ? "Configuration complete"
                : "Configuration needs attention"
            : "Configuration not loaded";
          const writable =
            !!s?.writes_enabled &&
            loadedGeneration.status === generation &&
            !failures.Gateway;
          document.body.dataset.writes = String(writable);
          $("writeMode").textContent = writable
            ? "Management enabled"
            : "Read-only";
          $("healthMeta").textContent = fresh.status
            ? "Gateway checked " + fresh.status
            : "Not refreshed yet";
          $("managementState").textContent = writable
            ? "Management is enabled. Saving a connection, model, or consumer credential applies changes immediately."
            : "Management is read-only. Browsing does not change configuration or probe providers.";
          $("runtimeDetails").innerHTML = s
            ? kv("Uptime", duration(s.uptime_seconds * 1000)) +
              kv("Process ID", esc(s.pid)) +
              kv(
                "Admin authentication",
                s.auth?.admin_auth_enabled ? "Enabled" : "Not enabled",
              ) +
              kv(
                "Client authentication",
                s.auth?.client_auth_enabled ? "Enabled" : "Not enabled",
              ) +
              kv(
                "Configuration path",
                "<code>" + esc(s.config_path) + "</code>",
              ) +
              kv(
                "Model catalog path",
                "<code>" + esc(s.model_info_path) + "</code>",
              )
            : '<p class="muted">Runtime details not loaded.</p>';
        }
        function fallbackReasonLabel(reason) {
          return (
            {
              usage_limited: "usage limit reached",
              credits_exhausted: "prepaid credits depleted",
              cost_limit_fallback: "cost limit reached",
              cost_limit_block: "blocked by cost limit",
            }[reason] || "stepped over"
          );
        }
        function liveConnectionCell(m, groups) {
          if (groups && groups.length)
            return groups
              .map((g) => button("data-show-pool", g.id, g.id))
              .join(" ");
          const eff = m.effective_provider || m.provider;
          if (m.on_fallback) {
            const detail =
              "from " +
              (m.fallback_from || "primary") +
              " (" +
              fallbackReasonLabel(m.fallback_reason) +
              (m.fallback_until ? " until " + clock(m.fallback_until) : "") +
              ")";
            return (
              providerLink(eff) +
              " " +
              pill("warn", "Tier " + (m.active_tier || 2) + " fallback") +
              '<span class="small">' +
              esc(detail) +
              "</span>"
            );
          }
          const tiers = m.ranked_routes || [];
          if (tiers.length > 1) {
            const standby = tiers
              .filter((r) => !r.active)
              .map((r) => r.provider);
            return (
              providerLink(eff) +
              '<span class="small">Tier ' +
              (m.active_tier || 1) +
              " of " +
              tiers.length +
              (standby.length ? " · standby: " + esc(standby.join(", ")) : "") +
              "</span>"
            );
          }
          return providerLink(eff);
        }
        function rankedTiersMarkup(m) {
          const tiers = m.ranked_routes || [];
          if (tiers.length <= 1) return "";
          return (
            '<div class="small" style="margin:6px 0 10px">Ranked order: ' +
            tiers
              .map((r) => {
                const state = r.active
                  ? pill(m.on_fallback ? "warn" : "ok", "active")
                  : r.state === "ready"
                    ? '<span class="muted">standby</span>'
                    : pill(
                        r.state === "cost_limit_block" ? "bad" : "warn",
                        fallbackReasonLabel(r.state) +
                          (r.until_ts ? " until " + clock(r.until_ts) : ""),
                      );
                return (
                  "<strong>" +
                  r.tier +
                  ".</strong> " +
                  providerLink(r.provider) +
                  " (" +
                  state +
                  ")"
                );
              })
              .join(" → ") +
            "</div>"
          );
        }
        function renderOverview() {
          const ps = providers(),
            ms = models();
          const usageByModel = new Map(
            (cache.modelUsage?.by_catalog_model || cache.overviewUsage?.by_catalog_model || []).map(
              (u) => [u.model, u.requests || 0],
            ),
          );
          const items = [];
          for (const fb of cache.models?.active_fallbacks || []) {
            const sorted = [...(fb.models || [])].sort(
              (a, b) =>
                (usageByModel.get(b) || 0) - (usageByModel.get(a) || 0) ||
                a.localeCompare(b),
            );
            const shown = sorted.slice(0, 3).map(modelLink).join(", ");
            const more = sorted.length > 3 ? " +" + (sorted.length - 3) + " more" : "";
            items.push(
              "<li><strong>Fallback active: " +
                esc(fb.from_provider) +
                " → " +
                esc(fb.to_provider) +
                '</strong><p class="small">' +
                esc(
                  fallbackReasonLabel(fb.reason) +
                    (fb.until_ts ? " until " + clock(fb.until_ts) : "") +
                    (fb.policy_id ? " (" + fb.policy_id + ")" : ""),
                ) +
                (shown ? ". Models: " + shown + esc(more) + "." : ".") +
                "</p>" +
                button("data-open-provider", fb.from_provider, "Inspect " + fb.from_provider) +
                " · " +
                button("data-open-provider", fb.to_provider, "Inspect " + fb.to_provider) +
                "</li>",
            );
          }
          for (const p of ps.filter(
            (p) => associatedModels(p).length && p.issues?.length,
          ))
            items.push(
              "<li><strong>" +
                esc(p.id) +
                ' needs configuration</strong><p class="small">' +
                esc(issuesText(p.issues) || "URL or API key missing") +
                ". " +
                associatedModels(p).length +
                " assigned model(s).</p>" +
                button("data-open-provider", p.id, "Inspect connection") +
                "</li>",
            );
          for (const p of pools().filter((p) => p.state !== "healthy"))
            items.push(
              "<li><strong>" +
                esc(p.id) +
                ": " +
                (p.active_member
                  ? "backup capacity reduced"
                  : "no immediately ready workspace") +
                '</strong><p class="small">' +
                (p.active_member
                  ? "Next preference: " + esc(p.active_member) + ". "
                  : "Recovery or probing may still run. ") +
                (p.models || []).length +
                " assigned model(s).</p>" +
                button("data-show-pool", p.id, "Inspect routing group") +
                "</li>",
            );
          for (const m of ms.filter((m) => m.needs_attention))
            items.push(
              "<li><strong>" +
                esc(modelName(m)) +
                ' is not ready</strong><p class="small">' +
                esc(
                  m.availability_message ||
                    "Inspect the model configuration and route.",
                ) +
                "</p>" +
                button("data-open-model", modelName(m), "Inspect model") +
                "</li>",
            );
          const ready = cache.providers && cache.models && cache.pools;
          $("attention").innerHTML = items.length
            ? '<ul class="attention-list">' + items.join("") + "</ul>"
            : ready
              ? '<p class="notice">No configuration or routing-readiness issues detected.</p>'
              : '<p class="muted">Waiting for configuration and routing data.</p>';
          $("overviewSetup").classList.toggle(
            "hidden",
            !cache.models || !cache.providers || ms.some((m) => m.available),
          );
          $('overviewSetup').querySelector('h2').textContent = ps.length ? 'No models are ready' : 'Connect your first provider';
          $('overviewSetup').querySelector('p').textContent = ps.length ? 'Inspect an existing connection, then register or enable a model. Configuration changes are available only with management enabled.' : 'Add a cloud connection or local runtime, check it, then register a model. You can inspect the request route before saving.';
          $("inventorySummary").innerHTML =
            cache.models && cache.providers
              ? "<strong>" +
                ms.filter((m) => m.available).length +
                " ready models</strong> across " +
                ps.filter((p) => p.ready).length +
                " connections.<br>" +
                button("data-go", "models", "Browse models") +
                " · " +
                button("data-go", "connections", "Inspect connections")
              : "Loading connections and models…";
          const usage = cache.overviewUsage,
            u = usage?.summary;
          $("overviewStats").innerHTML = u
            ? stats(u)
            : '<span class="muted">Usage not loaded.</span>';
          $("overviewChart").innerHTML = usage
            ? chartMarkup(usage.series, null, "Known cost per day")
            : "";
          const total = u?.cost_usd || 0;
          $("overviewTop").querySelector("tbody").innerHTML =
            (usage?.by_catalog_model || [])
              .filter((g) => g.cost_usd > 0)
              .slice(0, 5)
              .map((g) => {
                const m = g.in_catalog ? findModel(g.model) : null;
                const routeCell = m
                  ? liveConnectionCell(m, modelPools(m))
                  : '<span class="muted">' +
                    esc((g.providers || []).join(", ") || "—") +
                    "</span>";
                return (
                  "<tr><td>" +
                  usageModelCell(g) +
                  '</td><td data-label="Routing now">' +
                  routeCell +
                  '</td><td class="num" data-label="Requests">' +
                  num(g.requests) +
                  '</td><td class="num" data-label="Known cost">' +
                  cost(g.cost_usd) +
                  '</td><td data-label="Share of cost">' +
                  share(g.cost_usd, total) +
                  "</td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="5">' +
              (usage
                ? "No known cost in the last 7 days."
                : "Usage not loaded.") +
              "</td></tr>";
          $("overviewRequests").querySelector("tbody").innerHTML =
            (cache.requests?.requests || [])
              .slice(0, 5)
              .map(
                (r) =>
                  "<tr><td>" +
                  whenCell(r) +
                  '</td><td data-label="Model">' +
                  requestModel(r) +
                  '</td><td data-label="Outcome">' +
                  outcomePill(r) +
                  '</td><td class="num" data-label="Duration">' +
                  duration(r.latency_ms) +
                  '</td><td class="num" data-label="Cost">' +
                  costCell(r.cost_usd, localProviders.has(r.provider)) +
                  "</td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="5">' +
              (cache.requests
                ? "No requests recorded yet. Send a request using an example from Models."
                : "Requests not loaded.") +
              "</td></tr>";
        }
        function whenCell(r) {
          return r.ts
            ? button("data-open-request", r.id, ago(r.ts)) +
                '<span class="small">' +
                esc(clock(r.ts)) +
                "</span>"
            : button("data-open-request", r.id, when(r));
        }
        function requestModel(r) {
          const m = findModel(r.model);
          if (!m) return esc(text(r.model));
          return (
            button("data-open-model", modelName(m), modelName(m)) +
            (r.model !== modelName(m)
              ? '<span class="small">as ' + esc(r.model) + "</span>"
              : "")
          );
        }
        function usageModelCell(g) {
          const label = g.model
            ? g.in_catalog
              ? button("data-open-model", g.model, g.model)
              : esc(g.model)
            : "Not recorded";
          const notes = g.model
            ? [
                (g.providers || []).join(", "),
                g.locality,
                g.in_catalog ? null : "not in the catalog",
              ]
            : ["failed before a model was resolved"];
          return (
            label +
            '<span class="small">' +
            esc(notes.filter(Boolean).join(" · ")) +
            "</span>"
          );
        }
        function share(value, total) {
          if (!(value > 0) || !(total > 0)) return "";
          const pct = (value / total) * 100;
          return (
            '<span class="small">' +
            (pct < 1 ? "<1" : Math.round(pct)) +
            '%</span><span class="share" aria-hidden="true"><span style="width:' +
            pct.toFixed(1) +
            '%"></span></span>'
          );
        }
        function bucketLabel(t, bucket) {
          const [y, m, rest = "1"] = t.split("-");
          const [d, h = "0"] = rest.split("T");
          return new Date(+y, +m - 1, +d, parseInt(h, 10)).toLocaleString(
            [],
            {
              month: { month: "short", year: "numeric" },
              day: { month: "short", day: "numeric" },
              hour: { month: "short", day: "numeric", hour: "numeric" },
            }[bucket],
          );
        }
        const bucketUnit = (series) => series?.bucket || "day";
        function chartMarkup(series, model, label) {
          const points = series?.points || [];
          if (!points.length)
            return '<p class="chart-note">No requests in this window.</p>';
          const unit = bucketUnit(series);
          const values = model
            ? series.cost_by_model?.[model] || points.map(() => 0)
            : points.map((p) => p.cost_usd || 0);
          const max = Math.max(...values),
            total = values.reduce((a, b) => a + b, 0),
            fmt = (t) => bucketLabel(t, unit);
          const summary =
            max > 0
              ? "Total " +
                cost(total) +
                " · peak " +
                cost(max) +
                " on " +
                fmt(points[values.indexOf(max)].t) +
                " · average " +
                cost(total / values.length) +
                " per " +
                unit
              : "No known cost in this window.";
          const bars = points
            .map(
              (p, i) =>
                '<div class="bar" style="--h:' +
                (max > 0 ? (values[i] / max) * 100 : 0).toFixed(1) +
                '%" title="' +
                esc(
                  fmt(p.t) +
                    " · " +
                    cost(values[i]) +
                    (model ? "" : " · " + plural(p.requests, "request")),
                ) +
                '"></div>',
            )
            .join("");
          return (
            '<figure class="chart" role="img" aria-label="' +
            esc(label + ". " + summary) +
            '"><div class="chart-plot" aria-hidden="true"><div class="chart-y"><span>' +
            esc(cost(max)) +
            '</span><span>$0</span></div><div class="bars' +
            (points.length > 90 ? " dense" : "") +
            '">' +
            bars +
            '</div><div class="chart-x"><span>' +
            esc(fmt(points[0].t)) +
            "</span><span>" +
            esc(fmt(points.at(-1).t)) +
            '</span></div></div><figcaption class="chart-note">' +
            esc(label) +
            " · " +
            esc(summary) +
            "</figcaption></figure>"
          );
        }
        async function loadRuntime(gen = generation) {
          clearTimeout(runtimeTimer);
          const seq = ++runtimeSeq;
          try {
            const data = await request("/admin/api/runtime");
            if (seq !== runtimeSeq || gen !== generation || !unlocked) return;
            cache.runtime = data;
            cache.runtimeAt = Date.now();
            cache.runtimeError = null;
          } catch (e) {
            if (seq !== runtimeSeq || gen !== generation) return;
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            cache.runtimeError = e.message;
          }
          renderRuntime();
          const signature = JSON.stringify([
            cache.runtime?.local,
            cache.runtime?.media,
          ]);
          if (signature !== runtimeSignature) {
            runtimeSignature = signature;
            renderModels();
          }
          scheduleRuntime();
        }
        function scheduleRuntime() {
          clearTimeout(runtimeTimer);
          if (!unlocked || !runtimeTab()) return;
          runtimeTimer = setTimeout(
            () => (document.hidden ? scheduleRuntime() : loadRuntime()),
            RUNTIME_POLL_MS,
          );
        }
        function runtimeRow(main, detail, status) {
          return (
            "<li><span>" +
            main +
            (detail ? '<span class="small">' + esc(detail) + "</span>" : "") +
            "</span><span>" +
            status +
            "</span></li>"
          );
        }
        function renderRuntime() {
          const r = cache.runtime,
            err = cache.runtimeError;
          $("runtimeMeta").textContent = err
            ? (r
                ? "Showing " + new Date(r.checked_at * 1000).toLocaleTimeString() + ". "
                : "") +
              "Could not check: " +
              err
            : r
              ? "Live · checked " +
                new Date(r.checked_at * 1000).toLocaleTimeString()
              : "Checking…";
          $("runtimeMeta").classList.toggle("warn-c", !!err);
          if (!r) {
            const msg = err ? "Unavailable." : "Checking…";
            $("inFlight").innerHTML = $("loadedModels").innerHTML =
              '<li class="muted">' + msg + "</li>";
            $("localMemory").textContent = "";
            return;
          }
          const names = (list, fallback) =>
            list?.length ? list.map(modelLink).join(" · ") : esc(fallback);
          $("inFlight").innerHTML =
            (r.in_flight || [])
              .map((f) =>
                runtimeRow(
                  f.catalog_model
                    ? modelLink(f.catalog_model)
                    : f.model
                      ? esc(f.model)
                      : '<span class="muted">Resolving model…</span>',
                  [f.provider, f.is_stream ? "streaming" : null, f.endpoint]
                    .filter(Boolean)
                    .join(" · "),
                  esc(duration(f.elapsed_ms)) + '<span class="small">so far</span>',
                ),
              )
              .join("") || '<li class="muted">No requests in progress.</li>';
          const rows = [],
            local = r.local || {},
            media = r.media || {};
          if (local.configured && !local.reachable)
            rows.push(
              runtimeRow("oMLX", "Local model server: " + local.error, pill("warn", "Not reachable")),
            );
          else if (local.configured) {
            const live = (local.models || []).filter((m) => m.loaded || m.loading);
            for (const m of live)
              rows.push(
                runtimeRow(
                  names(m.catalog_models, m.id),
                  "oMLX · " +
                    gigabytes(m.size_bytes) +
                    (m.last_access ? " · last used " + ago(m.last_access) : "") +
                    (m.pinned ? " · pinned" : ""),
                  m.loading ? pill("accent", "Loading") : pill("ok", "In memory"),
                ),
              );
            if (!live.length)
              rows.push(
                runtimeRow("oMLX", "No model in memory. The next request loads its model.", pill("muted", "Idle")),
              );
          }
          if (media.configured && !media.reachable)
            rows.push(
              runtimeRow("media-gen", "Image and video generation: " + media.error, pill("warn", "Not reachable")),
            );
          else if (media.configured)
            rows.push(
              media.loaded_model
                ? runtimeRow(
                    names(media.catalog_models, media.loaded_model),
                    "media-gen" + (media.queued ? " · " + num(media.queued) + " queued" : ""),
                    media.busy ? pill("accent", "Generating") : pill("ok", "Loaded, idle"),
                  )
                : runtimeRow("media-gen", "No model loaded.", pill("muted", "Idle")),
            );
          $("loadedModels").innerHTML =
            rows.join("") || '<li class="muted">No local runtimes configured.</li>';
          $("localMemory").textContent =
            local.reachable && local.memory_bytes != null && local.memory_limit_bytes
              ? "oMLX memory in use: " +
                gigabytes(local.memory_bytes) +
                " of " +
                gigabytes(local.memory_limit_bytes) +
                "."
              : "";
        }
        function runtimeState(m) {
          const r = cache.runtime,
            name = modelName(m),
            provider = m.configured_provider || m.provider;
          if (!r) return null;
          if ((r.media?.catalog_models || []).includes(name))
            return r.media.busy
              ? pill("accent", "Generating")
              : pill("ok", "Loaded");
          const row = (r.local?.models || []).find((x) =>
            (x.catalog_models || []).includes(name),
          );
          if (row)
            return row.loading
              ? pill("accent", "Loading")
              : row.loaded
                ? pill("ok", "In memory")
                : pill("muted", "Not loaded");
          const runtime = { omlx: r.local, media: r.media }[provider];
          if (runtime?.configured && !runtime.reachable)
            return pill("warn", "Runtime not reachable");
          if (provider === "media" && runtime?.reachable)
            return pill("muted", "Not loaded");
          return null;
        }
        function modelStatus(m) {
          return (
            (m.enabled !== false && m.available && runtimeState(m)) ||
            modelAvailability(m)
          );
        }
        function stats(u) {
          return [
            ["Requests", num(u.requests), plural(u.errors || 0, "error")],
            [
              "Known cost",
              cost(u.cost_usd),
              num(u.known_cost_requests || 0) +
                "/" +
                num(u.requests || 0) +
                " with a known cost",
            ],
            [
              "Average duration",
              duration(u.avg_latency_ms),
              "Recorded request latency",
            ],
          ]
            .map(
              ([label, value, detail]) =>
                '<div class="stat"><span class="label">' +
                label +
                '</span><span class="value">' +
                value +
                '</span><span class="detail">' +
                detail +
                "</span></div>",
            )
            .join("");
        }
        function fillSelect(id, values, emptyLabel) {
          const el = $(id),
            selected = el.value;
          el.innerHTML =
            (emptyLabel !== null
              ? '<option value="">' + esc(emptyLabel) + "</option>"
              : "") +
            values
              .map(
                (v) => '<option value="' + esc(v) + '">' + esc(v) + "</option>",
              )
              .join("");
          if (values.includes(selected)) el.value = selected;
        }
        function renderModels() {
          const q = $("modelFilter").value.trim().toLowerCase(),
            loc = $("modelLocality").value,
            provider = $("modelProviderFilter").value,
            cap = $("modelCapability").value,
            used = $("modelUsed").value,
            sort = $("modelSort").value;
          const usage = cache.modelUsage
            ? new Map(cache.modelUsage.by_catalog_model.map((u) => [u.model, u]))
            : null;
          const all = models();
          const rows = all.filter(
            (m) =>
              (!q ||
                [
                  modelName(m),
                  m.alias,
                  m.provider_model_id,
                  m.omlx_id,
                  ...(m.routable_ids || []),
                ]
                  .join(" ")
                  .toLowerCase()
                  .includes(q)) &&
              (!loc || locality(m) === loc) &&
              (!provider ||
                (m.declared_providers || [m.provider]).includes(provider) ||
                m.effective_provider === provider) &&
              (!cap || (cap === "vision" ? m.vision : m.tools === true)) &&
              (!used || !usage || usage.has(modelName(m)) === (used === "used")),
          );
          const u = (m) => usage?.get(modelName(m));
          const by = {
            recent: (m) => u(m)?.last_ts || 0,
            requests: (m) => u(m)?.requests || 0,
            cost: (m) => u(m)?.cost_usd || 0,
          }[sort];
          if (by)
            rows.sort(
              (a, b) =>
                by(b) - by(a) ||
                (u(b)?.cost_usd || 0) - (u(a)?.cost_usd || 0) ||
                modelName(a).localeCompare(modelName(b)),
            );
          else if (sort === "name")
            rows.sort((a, b) => modelName(a).localeCompare(modelName(b)));
          const usageCell = (value) =>
            usage ? value : '<span class="muted">Not loaded</span>';
          $("models").querySelector("tbody").innerHTML =
            rows
              .map((m) => {
                const groups = modelPools(m),
                  stat = u(m),
                  local = locality(m) === "local";
                return (
                  '<tr class="clickable-row"><td>' +
                  button("data-open-model", modelName(m), modelName(m)) +
                  '<span class="small">' +
                  esc(
                    [
                      m.alias ? "Alias: " + m.alias : null,
                      m.context
                        ? compact(m.context) + " context"
                        : "Context not recorded",
                      m.vision ? "Vision" : "Text",
                      m.tools === true ? "Tools" : null,
                      m.thinking ? "Reasoning" : null,
                    ]
                      .filter(Boolean)
                      .join(" · "),
                  ) +
                  '</span></td><td data-label="Location">' +
                  esc(locality(m)) +
                  '</td><td data-label="Connection">' +
                  liveConnectionCell(m, groups) +
                  '</td><td data-label="Status">' +
                  modelStatus(m) +
                  '</td><td data-label="Last used">' +
                  usageCell(
                    stat
                      ? esc(ago(stat.last_ts))
                      : '<span class="muted">Not in 30 days</span>',
                  ) +
                  '</td><td class="num" data-label="Requests (30d)">' +
                  usageCell(num(stat?.requests || 0)) +
                  '</td><td class="num" data-label="Cost (30d)">' +
                  usageCell(
                    stat ? costCell(stat.cost_usd, local) : '<span class="muted">None</span>',
                  ) +
                  "</td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="7">' +
              (!cache.models
                ? "Models not loaded."
                : all.length
                  ? "No models match these filters. Clear search or choose All."
                  : "No models registered. Add a connection, discover its models, then register one.") +
              "</td></tr>";
          $("modelsMeta").textContent =
            rows.length + " of " + all.length + " models";
          const ids = providers().map((p) => p.id);
          fillSelect("modelProviderFilter", ids, "All connections"); // Keep open form values intact during refresh.
          if (!$("modelFormset").open) {
            fillSelect("mProvider", ids, "Choose a connection");
            fillSelect(
              "mPool",
              pools().map((p) => p.id),
              "Direct connection",
            );
          }
        }
        function renderProviders() {
          const q = $("providerFilter").value.trim().toLowerCase();
          const rows = providers().filter((p) =>
            (p.id + " " + p.base_url).toLowerCase().includes(q),
          );
          const usage = cache.overviewUsage
            ? new Map(cache.overviewUsage.by_provider.map((u) => [u.dim, u]))
            : null;
          $("providers").querySelector("tbody").innerHTML =
            rows
              .map((p) => {
                const n = associatedModels(p).length,
                  recent = recentFor(p.id),
                  check = checks.get(p.id),
                  u = usage?.get(p.id),
                  last = recent?.last_request_at
                    ? "Last request " + ago(recent.last_request_at)
                    : null;
                return (
                  '<tr class="clickable-row"><td>' +
                  button("data-open-provider", p.id, p.id) +
                  '<span class="small id">' +
                  esc(p.base_url || "URL not configured") +
                  '</span></td><td data-label="Models">' +
                  (n ? num(n) : pill("muted", "Unused")) +
                  '</td><td data-label="Configuration">' +
                  connectionPill(p, "Complete") +
                  (check
                    ? '<span class="small">' +
                      esc(check.label + " · " + check.at + " (this session)") +
                      "</span>"
                    : "") +
                  '</td><td data-label="Requests (7d)">' +
                  (!usage
                    ? '<span class="muted">Not loaded</span>'
                    : u
                      ? num(u.requests) +
                        '<span class="small">' +
                        esc(
                          [plural(u.errors || 0, "failure"), last]
                            .filter(Boolean)
                            .join(" · "),
                        ) +
                        "</span>"
                      : "None" +
                        (last
                          ? '<span class="small">' + esc(last) + "</span>"
                          : "")) +
                  '</td><td class="num" data-label="Cost (7d)">' +
                  (u
                    ? costCell(u.cost_usd, localProviders.has(p.id))
                    : '<span class="muted">None</span>') +
                  "</td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="5">' +
              (!cache.providers
                ? "Connections not loaded."
                : providers().length
                  ? "No connections match your search."
                  : "No connections configured. Add a cloud provider or local runtime.") +
              "</td></tr>";
        }
        function poolMarkup(p) {
          const members = p.members || [],
            first = members[0],
            active = members.find((m) => m.id === p.active_member);
          const label = !active
            ? "No immediately ready workspace"
            : active.id === first?.id
              ? "Primary available"
              : "Primary skipped; backup preferred";
          return (
            '<article class="pool-card"><div class="pool-head"><h3>' +
            esc(p.id) +
            "</h3>" +
            pill(
              !active ? "bad" : p.state === "healthy" ? "ok" : "warn",
              label,
            ) +
            '</div><ol class="route-order">' +
            members
              .map(
                (m) =>
                  "<li><span>" +
                  m.position +
                  ".</span>" +
                  button("data-open-provider", m.id, m.id) +
                  (m.ready ? "" : pill("warn", "Skipped")) +
                  (m.id === p.active_member
                    ? pill("accent", "Next preference")
                    : "") +
                  "</li>",
              )
              .join("") +
            '</ol><p class="small">' +
            (active
              ? num(Math.max(0, p.ready_members - 1)) +
                " other ready workspace(s)."
              : "Recovery or probing may still run; no workspace currently has a ready circuit.") +
            ' Upstream availability not verified.</p><div class="assigned-models"><span class="small">Assigned models:</span>' +
            ((p.models || []).map(modelLink).join(" · ") || "None") +
            "</div><details><summary>Why this preference?</summary>" +
            members
              .map(
                (m) =>
                  '<p class="small"><strong>' +
                  esc(m.id) +
                  "</strong>: " +
                  esc(
                    m.ready
                      ? "configured and circuit closed"
                      : issuesText(m.issues) || "not ready",
                  ) +
                  ".</p>",
              )
              .join("") +
            "</details></article>"
          );
        }
        function workspaceMarkup(m) {
          const groups = pools().filter((p) =>
            p.members.some((w) => w.id === m.id),
          );
          const assigned = [...new Set(groups.flatMap((p) => p.models || []))];
          const r = m.recent || {};
          const token =
            m.token_state === "opaque"
              ? "expiry not inspectable"
              : m.token_state || "not recorded";
          return (
            '<section class="workspace-row"><h3>' +
            providerLink(m.id) +
            "</h3><p>" +
            pill(
              m.ready ? "ok" : "warn",
              m.ready ? "Ready to route" : "Temporarily unavailable",
            ) +
            " " +
            esc(m.credential_type || "Unknown authentication") +
            " · " +
            esc(token) +
            '</p><p class="small">Groups: ' +
            groups.map((p) => esc(p.id)).join(", ") +
            '</p><p class="small">Assigned models: ' +
            assigned.map(modelLink).join(" · ") +
            '</p><p class="small">' +
            num(r.failures || 0) +
            " failures / " +
            num(r.requests || 0) +
            " recorded requests (latest 100). Last request: " +
            (r.last_request_at
              ? esc(new Date(r.last_request_at * 1000).toLocaleString())
              : "Not recorded") +
            '.</p><details><summary>Diagnostics & test instructions</summary><div class="kv-grid">' +
            kv("Host", "<code>" + esc(m.base_url) + "</code>") +
            kv("CLI profile", esc(text(m.auth_profile))) +
            kv("Endpoint style", esc(text(m.endpoint_style))) +
            kv(
              "Circuit",
              esc(
                m.circuit?.is_open
                  ? "Open: temporarily skipped"
                  : "Closed: eligible for a request",
              ),
            ) +
            kv("Consecutive failures", num(m.circuit?.consecutive_failures)) +
            kv(
              "Last failure status",
              esc(text(m.circuit?.last_failure_status || null)),
            ) +
            '</div><p class="small">This command authenticates, checks endpoint coverage, and may make real inference requests with usage charges. Run it on the gateway host.</p><pre>' +
            esc("model-gateway workspace test " + shellQuote(m.id)) +
            "</pre>" +
            button(
              "data-copy-command",
              "model-gateway workspace test " + shellQuote(m.id),
              "Copy workspace test command",
              "btn secondary",
            ) +
            "</details></section>"
          );
        }
        function renderPools() {
          if (!cache.pools) {
            $("poolCards").innerHTML =
              '<p class="notice">Routing group data is not available yet. Refresh to retry.</p>';
            $("workspaceList").innerHTML = "";
            return;
          }
          $("poolCards").innerHTML =
            pools()
              .map(
                (p) =>
                  '<div id="pool-' +
                  esc(p.id) +
                  '">' +
                  poolMarkup(p) +
                  "</div>",
              )
              .join("") ||
            '<div class="empty-state"><h3>No workspace pools configured</h3><p>Direct connections do not need a pool. For Databricks redundancy, the operator CLI can add a workspace to an ordered pool.</p><pre>model-gateway workspace add --help</pre><p class="small">Run this on the gateway host to see setup options. No configuration is changed by this dashboard.</p></div>';
          const seen = new Set();
          const unique = memberRows().filter((m) => {
            if (seen.has(m.id)) return false;
            seen.add(m.id);
            return true;
          });
          $("workspaceList").innerHTML =
            unique.map(workspaceMarkup).join("") ||
            '<p class="small">No pooled workspaces.</p>';
          $("workspaceRecovery").hidden = !unique.some(
            (m) =>
              m.auth_refresh === "databricks-cli" ||
              m.credential_type === "oauth",
          );
        }
        function renderPresets() {
          const data = cache.presets || {},
            auto = data.auto_models || {},
            mp = data.model_presets || {};
          $("presetsMeta").textContent = mp.default_tier
            ? "Default group: " + mp.default_tier
            : "";
          $("presetSummary").innerHTML = ["local", "cloud"]
            .filter((s) => auto[s]?.model || auto[s]?.vision_model)
            .map(
              (s) =>
                '<div class="preset-card"><h3>' +
                esc(auto[s].label || s) +
                "</h3><p>Text: " +
                modelLink(auto[s].model) +
                " · Vision: " +
                modelLink(auto[s].vision_model) +
                "</p></div>",
            )
            .join("");
          const rows = [];
          for (const [tier, p] of Object.entries(mp.presets || {}))
            for (const scope of ["local", "cloud"]) {
              const c = p?.[scope];
              if (!c || (!c.text_model && !c.vision_model)) continue;
              rows.push(
                "<tr><td>" +
                  esc(tier) +
                  "</td><td>" +
                  scope +
                  "</td><td>" +
                  modelLink(c.text_model) +
                  "</td><td>" +
                  modelLink(c.vision_model) +
                  "</td><td>" +
                  esc(c.source_policy || c.residency_mode || "Not recorded") +
                  "</td><td>" +
                  esc(
                    c.designed_memory_gb != null
                      ? c.designed_memory_gb + " GB"
                      : "Not recorded",
                  ) +
                  "</td><td>" +
                  esc(c.description || p.intent || "") +
                  "</td></tr>",
              );
            }
          $("presets").querySelector("tbody").innerHTML =
            rows.join("") ||
            '<tr class="empty"><td colspan="7">No preset groups configured. Use the individual model IDs above.</td></tr>';
        }
        function renderRequests() {
          const q = $("requestFilter").value.trim().toLowerCase(),
            wanted = $("requestOutcome").value,
            all = cache.requests?.requests || [];
          const rows = all.filter(
            (r) =>
              (!q ||
                [r.model, r.provider, r.provider_model_id, r.status, r.endpoint]
                  .join(" ")
                  .toLowerCase()
                  .includes(q)) &&
              (!wanted || outcome(r) === wanted),
          );
          $("requestsScope").textContent =
            "Latest " + num($("requestLimit").value) + " across all time";
          $("recentReq").querySelector("tbody").innerHTML =
            rows
              .map(
                (r) =>
                  '<tr class="clickable-row"><td>' +
                  whenCell(r) +
                  '</td><td data-label="Model">' +
                  requestModel(r) +
                  '</td><td data-label="Recorded connection">' +
                  providerLink(r.provider) +
                  '</td><td data-label="Outcome">' +
                  outcomePill(r) +
                  '</td><td class="num" data-label="Tokens in / out">' +
                  (r.usage_reported
                    ? compact(r.input_tokens) + " / " + compact(r.output_tokens)
                    : '<span class="muted">Not reported</span>') +
                  '</td><td class="num" data-label="Duration">' +
                  duration(r.latency_ms) +
                  '</td><td class="num" data-label="Cost">' +
                  costCell(r.cost_usd, localProviders.has(r.provider)) +
                  (r.cost_usd != null && !r.pricing_complete
                    ? '<span class="small">partial</span>'
                    : "") +
                  "</td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="7">' +
              (!cache.requests
                ? "Requests not loaded."
                : all.length
                  ? "No matching requests in the latest " +
                    num($("requestLimit").value) +
                    ". Clear search or choose All outcomes."
                  : "No requests recorded yet. Copy an example from a model to get started.") +
              "</td></tr>";
        }
        const isoWhen = (value) => {
          const d = new Date(value);
          return isNaN(d) ? text(value) : d.toLocaleString();
        };
        const epochWhen = (s) =>
          s == null ? "Not recorded" : new Date(s * 1000).toLocaleString();
        const consumerKeyStatus = {
          ok: ["ok", "Ready"],
          missing: ["bad", "Key file missing"],
          invalid: ["bad", "Key file unusable"],
          inline: ["warn", "Inline key in config"],
        };
        function consumerRole(c) {
          const roles = cache.consumers?.roles || {},
            perms = [...(c.permissions || [])].sort().join(",");
          return (
            Object.keys(roles).find(
              (r) => [...roles[r]].sort().join(",") === perms,
            ) || "custom"
          );
        }
        function renderConsumers() {
          const rows = cache.consumers?.consumers || [];
          $("consumers").querySelector("tbody").innerHTML =
            rows
              .map((c) => {
                const [kind, label] = consumerKeyStatus[c.key_status] || [
                  "muted",
                  "Unknown",
                ];
                return (
                  "<tr><td><strong>" +
                  esc(c.id) +
                  '</strong><span class="small">' +
                  esc(c.consumer) +
                  " · namespaces " +
                  esc((c.namespaces || []).join(", ")) +
                  '</span></td><td data-label="Access">' +
                  pill(
                    (c.permissions || []).includes("profiles:invoke")
                      ? "accent"
                      : "muted",
                    consumerRole(c),
                  ) +
                  '<span class="small">' +
                  esc((c.permissions || []).join(", ")) +
                  (c.allow_direct_models
                    ? c.models
                      ? " · direct models " + esc(c.models.join(", "))
                      : " · direct models"
                    : "") +
                  ((c.providers || []).length
                    ? " · providers " + esc(c.providers.join(", "))
                    : "") +
                  '</span></td><td data-label="Key file">' +
                  pill(kind, label) +
                  '<span class="small id">' +
                  esc(c.key_file || "No key file") +
                  '</span></td><td data-mgmt data-label="Actions"><div class="actions">' +
                  (c.managed_key_file && c.key_status === "ok"
                    ? button("data-rotate-consumer", c.id, "Rotate", "btn secondary")
                    : "") +
                  button("data-revoke-consumer", c.id, "Revoke", "btn danger") +
                  "</div></td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="4">' +
              (!cache.consumers
                ? "Credentials not loaded."
                : "No consumer credentials. Clients can still use the shared client key.") +
              "</td></tr>";
        }
        function renderProfiles() {
          const list = cache.profiles?.namespaces;
          if (!list?.length) {
            $("profiles").innerHTML =
              '<p class="small">' +
              (list ? "No profiles registered." : "Profiles not loaded.") +
              "</p>";
            return;
          }
          const holders = (ns) =>
            (cache.consumers?.consumers || [])
              .filter((c) => (c.namespaces || []).includes(ns))
              .map((c) => c.id);
          const route = (name) => (name ? modelLink(name) : "Not declared");
          // A chat profile's text route, or an audio profile's one stt/tts route.
          const mainRoute = (r) =>
            r?.stt
              ? "Speech to text: " + route(r.stt)
              : r?.tts
                ? "Text to speech: " + route(r.tts)
                : route(r?.text);
          $("profiles").innerHTML = list
            .map((n) => {
              const s = n.latest;
              return (
                '<section class="detail-section"><h3>' +
                esc(n.namespace) +
                " " +
                pill("id", "v" + s.gateway_version) +
                '</h3><div class="kv-grid">' +
                kv("Registered", esc(isoWhen(s.registered_at))) +
                kv("Source revision", esc(text(s.source_revision))) +
                kv("Default profile", esc(text(s.default_profile))) +
                kv("Credentials", esc(holders(n.namespace).join(", ") || "None")) +
                '</div><div class="scroll"><table class="inventory"><thead><tr><th>Profile</th><th>Locality</th><th>Route</th><th>Vision route</th><th>Status</th></tr></thead><tbody>' +
                s.profiles
                  .map(
                    (p) =>
                      "<tr><td><strong>" +
                      esc(p.id) +
                      "</strong>" +
                      (p.description
                        ? '<span class="small">' + esc(p.description) + "</span>"
                        : "") +
                      '</td><td data-label="Locality">' +
                      esc(
                        { local_only: "Local only", cloud_explicit: "Cloud" }[
                          p.locality
                        ] || p.locality,
                      ) +
                      '</td><td data-label="Route">' +
                      mainRoute(p.routes) +
                      '</td><td data-label="Vision route">' +
                      route(p.routes?.vision) +
                      '</td><td data-label="Status">' +
                      pill(
                        p.executable ? "ok" : "warn",
                        p.executable ? "Executable" : "Not executable",
                      ) +
                      "</td></tr>",
                  )
                  .join("") +
                "</tbody></table></div><details><summary>Version history (" +
                n.versions.length +
                ')</summary><div class="scroll"><table class="inventory"><thead><tr><th>Version</th><th>Registered</th><th>Source revision</th></tr></thead><tbody>' +
                n.versions
                  .map(
                    (v) =>
                      "<tr><td>v" +
                      esc(v.gateway_version) +
                      '</td><td data-label="Registered">' +
                      esc(isoWhen(v.registered_at)) +
                      '</td><td data-label="Source revision">' +
                      esc(text(v.source_revision)) +
                      "</td></tr>",
                  )
                  .join("") +
                "</tbody></table></div></details></section>"
              );
            })
            .join("");
        }
        const holdKinds = {
          price_change: "Price moved by more than half",
          price_missing: "Price disappeared",
          removed: "Removed from models.dev",
        };
        const perMillion = (pricing) =>
          pricing
            ? "$" + Number(pricing.input) + " in / $" + Number(pricing.output) + " out"
            : "Not priced";
        const lineLabel = (line) => {
          const [lab, words] = String(line).split("/");
          return (words || lab) + " (" + lab + ")";
        };
        function renderRecommendations(rec) {
          $("appDefaults").hidden = !rec;
          if (!rec) return;
          const slots = $("recSlot"), models = $("recModel");
          const titles = { "cloud.chatgpt": "Cloud Best · ChatGPT", "open.text": "Open Best · Text",
            "open.vision": "Open Best · Images", "local.best": "Local Best", "local.fast": "Local Fast" };
          const old = slots.value || "cloud.chatgpt";
          slots.replaceChildren(...Object.keys(rec.options).map((id) =>
            new Option(titles[id] || id.replace(".", " · "), id, false, id === old)));
          const slot = slots.value, choice = rec.choices[slot], names = rec.options[slot] || [];
          const selected = models.dataset.slot === slot && names.includes(models.value) ? models.value : rec.active[slot];
          models.dataset.slot = slot;
          models.replaceChildren(...names.map((id) => new Option(id, id, false, id === selected)));
          $("recCurrent").textContent = (rec.active[slot] || (choice ? choice.model + " (unavailable)" : "No gateway default")) +
            (slot === "cloud.chatgpt" ? choice ? " · pinned" : " · automatic" : "");
          $("recBack").hidden = !names.includes(choice?.previous);
          $("recBack").textContent = "Roll back to " + (choice?.previous || "");
          $("recAuto").hidden = slot !== "cloud.chatgpt" || !choice;
          $("recApply").textContent = slot === "cloud.chatgpt" ? "Pin Sol" : "Approve";
          renderRecommendationFacts();
        }
        function routeFacts(name) {
          const row = cache.directory?.recommendations?.routes[name];
          if (!row) return "No eligible route. Check the connection and test results.";
          return row.provider + " · " + perMillion(row.pricing) +
            (row.zdr ? " · zero retention" : "");
        }
        function renderRecommendationFacts() {
          const name = $("recModel").value;
          $("recApply").disabled = !name;
          $("recFacts").textContent = routeFacts(name);
          const slot = $("recSlot").value, rec = cache.directory.recommendations;
          const shared = (key) => key.startsWith("open.") || (key.startsWith("cloud.") && key !== "cloud.chatgpt");
          $("recAlso").innerHTML = !shared(slot) ? "" : Object.keys(rec.options)
            .filter((key) => key !== slot && shared(key) && rec.options[key].includes(name) && rec.active[key] !== name)
            .map((key) => '<label class="small"><input type="checkbox" value="' + esc(key) + '"> Also use for ' +
              esc(key) + '</label>').join("");
        }
        function changeRecommendation(action) {
          const rec = cache.directory.recommendations, slot = $("recSlot").value;
          const expected = rec.active[slot] || rec.choices[slot]?.model || null;
          const model = action === "recAuto" ? null : action === "recBack" ? rec.choices[slot].previous : $("recModel").value;
          const next = model ? model + " (" + routeFacts(model) + ")" : "automatic Sol updates";
          const changes = { [slot]: { model, expected } };
          if (action === "recApply") {
            for (const box of $("recAlso").querySelectorAll("input:checked")) {
              changes[box.value] = { model, expected: rec.active[box.value] || rec.choices[box.value]?.model || null };
            }
          }
          const before = Object.entries(changes).map(([key, c]) => key + " (" + (c.expected || "app default") + ")");
          if (!confirm("Change " + before.join(", ") + " to " + next + " for all following apps?")) return;
          catalogPost("/admin/api/recommendations", changes, "Defaults saved. Apps update on refresh.");
        }
        function renderCatalog() {
          const d = cache.directory;
          renderRecommendations(d?.recommendations);
          if (!d) {
            $("catalogSummary").textContent = "";
            return;
          }
          const st = d.state || {},
            snap = d.snapshot || {};
          $("catalogSummary").textContent =
            (snap.origin === "synced"
              ? "models.dev snapshot from " + new Date(snap.fetched_at).toLocaleString()
              : snap.origin === "bundled"
                ? "Using the snapshot this release shipped (not synced yet)"
                : "No models.dev snapshot") +
            " · " + plural(snap.offered, "model") + " offered · " +
            plural((d.loaded || []).length, "route") + " loaded · " +
            (d.settings?.sync === "off" ? "Daily sync off" : "Syncs daily") +
            (st.error ? " · Last sync failed: " + st.error : "");
          const holds = d.holds || [],
            failed = Object.entries(d.smoke_failures || {});
          $("catalogReview").innerHTML =
            holds.length || failed.length
              ? '<section class="notice warn" aria-labelledby="catalogReviewTitle"><h2 id="catalogReviewTitle">Needs your review</h2>' +
                holds
                  .map(
                    (h) =>
                      "<p><strong>" + esc(h.provider + " · " + h.model_id) + "</strong> " +
                      pill(h.status === "rejected" ? "muted" : "warn", h.status === "rejected" ? "Kept previous" : "Held") +
                      '<span class="small"> ' + esc(holdKinds[h.kind] || h.kind) + ": " +
                      esc(perMillion(h.previous?.cost)) + " → " +
                      esc(h.proposed ? perMillion(h.proposed.cost) : "removed") +
                      '</span></p><div class="actions" data-mgmt>' +
                      button("data-hold-approve", h.id, "Apply the change", "btn secondary") +
                      (h.status === "rejected" ? "" : button("data-hold-reject", h.id, "Keep previous", "btn secondary")) +
                      "</div>",
                  )
                  .join("") +
                failed
                  .map(
                    ([name, r]) =>
                      "<p><strong>" + esc(name) + "</strong> " + pill("bad", "Test failed") +
                      '<span class="small"> ' + esc(r.error || "") + " · retried after the next sync</span></p>",
                  )
                  .join("") +
                "</section>"
              : "";
          const ready = new Map((d.providers || []).map((p) => [p.id, p]));
          const order = d.ranking || [];
          $("catalogProviders").querySelector("tbody").innerHTML =
            order
              .map((id, i) => {
                const p = ready.get(id) || { id, display_name: id };
                const zdr = d.provider_policy?.[id]?.zero_retention_only;
                return (
                  "<tr><td>" + (i + 1) + "</td><td><strong>" + esc(p.display_name) +
                  '</strong><span class="small id">' + esc(id) + '</span></td><td data-label="Status">' +
                  pill(p.ready ? "ok" : "muted", p.ready ? "Ready" : "Not connected") +
                  '</td><td data-label="Rule">' +
                  (id === "openrouter"
                    ? '<label class="small"><input type="checkbox" data-zdr-toggle ' +
                      (zdr ? "checked " : "") +
                      (document.body.dataset.writes === "true" ? "" : "disabled ") +
                      '/> Zero-retention routes only</label>'
                    : '<span class="muted">—</span>') +
                  '</td><td data-mgmt data-label="Move"><div class="actions">' +
                  (i > 0 ? button("data-rank-up", id, "Up", "btn secondary") : "") +
                  (i < order.length - 1 ? button("data-rank-down", id, "Down", "btn secondary") : "") +
                  "</div></td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="5">No providers.</td></tr>';
          const q = $("lineFilter").value.trim().toLowerCase(),
            show = $("lineShow").value;
          const lines = (d.lines || []).filter(
            (l) =>
              (!show || l.followed) &&
              (!q || (l.line + " " + l.current).toLowerCase().includes(q)),
          );
          $("catalogLines").querySelector("tbody").innerHTML =
            lines
              .slice(0, 300)
              .map(
                (l) =>
                  "<tr><td><strong>" + esc(l.label || lineLabel(l.line)) + '</strong><span class="small">' +
                  esc(l.line.split("/")[0]) + '</span></td><td data-label="Newest model">' +
                  esc(l.current_name || l.current.split("/").slice(1).join("/")) +
                  '<span class="small">' + esc((l.providers || []).join(", ") || "No connected provider") +
                  '</span></td><td data-label="Following">' +
                  pill(l.followed ? "ok" : "muted", l.followed ? "Following" : "Not following") +
                  '<span class="small">' + (l.owner == null ? "Default" : "Your choice") +
                  '</span></td><td data-mgmt data-label="Change"><div class="actions">' +
                  button(
                    l.followed ? "data-line-unfollow" : "data-line-follow",
                    l.line,
                    l.followed ? "Stop following" : "Follow",
                    "btn secondary",
                  ) +
                  (l.owner == null ? "" : button("data-line-default", l.line, "Use default", "linklike")) +
                  "</div></td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="4">No lines match.</td></tr>';
          const sel = $("dirProvider"),
            current = sel.value;
          const ids = (d.providers || []).filter((p) => p.ready).map((p) => p.id);
          if (sel.options.length - 1 !== ids.length) {
            sel.innerHTML =
              '<option value="">All providers</option>' +
              ids.map((id) => '<option value="' + esc(id) + '">' + esc(id) + "</option>").join("");
            sel.value = ids.includes(current) ? current : "";
          }
          renderDirectoryModels();
        }
        let dirTimer;
        async function loadDirectoryModels() {
          if (!unlocked) return;
          const params = new URLSearchParams({ limit: "100", offered: "1" });
          const q = $("dirSearch").value.trim();
          if (q) params.set("q", q);
          if ($("dirProvider").value) params.set("provider", $("dirProvider").value);
          setStatus("dirStatus", "Searching…");
          try {
            cache.directoryModels = await request("/admin/api/directory/models?" + params);
            setStatus("dirStatus", plural(cache.directoryModels.total, "model") + (cache.directoryModels.total > 100 ? " · showing the newest 100" : ""));
          } catch (e) {
            if (e instanceof AuthError) return lock(e.message);
            setStatus("dirStatus", e.message, true);
          }
          renderDirectoryModels();
        }
        function renderDirectoryModels() {
          const list = cache.directoryModels?.models;
          if (!list) return;
          const on = new Set(cache.directory?.settings?.models || []);
          const retired = cache.directory?.retired || {};
          $("dirModels").querySelector("tbody").innerHTML =
            list
              .map((m) => {
                const name = m.row?.name || m.model_id;
                const status = m.loaded
                  ? pill("ok", "Loaded")
                  : retired[name] !== undefined
                    ? pill("muted", "Replaced by " + (retired[name] || "a newer model"))
                    : pill("muted", m.current ? "Newest in its line" : "Available");
                return (
                  "<tr><td><strong>" + esc(name) + '</strong><span class="small">' +
                  esc(m.provider + " · " + m.model_id + (m.release_date ? " · " + m.release_date : "")) +
                  '</span></td><td data-label="Price">' + esc(perMillion(m.row?.pricing)) +
                  '</td><td data-label="Context">' + compact(m.row?.context) +
                  '</td><td data-label="Status">' + status +
                  '</td><td data-mgmt data-label="Action"><div class="actions">' +
                  (on.has(name)
                    ? button("data-dir-off", name, "Turn off", "btn secondary")
                    : m.loaded
                      ? '<span class="muted small">Via its line</span>'
                      : button("data-dir-on", name, "Turn on", "btn secondary")) +
                  "</div></td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="5">No models match.</td></tr>';
        }
        async function catalogChange(body, done) {
          if (document.body.dataset.writes !== "true" || mutationBusy) return;
          mutationBusy = true;
          setMsg("catalogMsg", "Saving…", true);
          try {
            await request("/admin/api/directory/settings", "PUT", body);
            setMsg("catalogMsg", done, true);
            await refresh();
            if (cache.directoryModels) loadDirectoryModels();
          } catch (e) {
            if (e instanceof AuthError) lock(e.message);
            else setMsg("catalogMsg", e.message);
          } finally {
            mutationBusy = false;
          }
        }
        async function catalogPost(path, body, done) {
          if (document.body.dataset.writes !== "true" || mutationBusy) return;
          mutationBusy = true;
          setMsg("catalogMsg", "Working…", true);
          try {
            await request(path, "POST", body);
            setMsg("catalogMsg", done, true);
            await refresh();
          } catch (e) {
            if (e instanceof AuthError) lock(e.message);
            else setMsg("catalogMsg", e.message);
          } finally {
            mutationBusy = false;
          }
        }
        function moveProvider(id, step) {
          const order = [...(cache.directory?.ranking || [])];
          const i = order.indexOf(id);
          if (i < 0 || !order[i + step]) return;
          [order[i], order[i + step]] = [order[i + step], order[i]];
          catalogChange({ provider_preference: order }, "Provider order saved.");
        }
        function renderBackups() {
          const b = cache.backups,
            m = cache.bundle;
          $("backupDetails").innerHTML = b
            ? kv("Location", "<code>" + esc(b.directory) + "</code>") +
              kv("Retention", esc(num(b.retention) + " per file")) +
              kv(
                "Other snapshots",
                esc(
                  b.other.count
                    ? num(b.other.count) + " · newest " + epochWhen(b.other.newest)
                    : "None",
                ),
              )
            : "";
          $("backupGenerations").querySelector("tbody").innerHTML =
            (b?.generations || [])
              .map(
                (g) =>
                  "<tr><td><code>" +
                  esc(g.file) +
                  '</code></td><td class="num" data-label="Kept">' +
                  num(g.count) +
                  '</td><td data-label="Newest">' +
                  esc(epochWhen(g.newest)) +
                  '</td><td data-label="Oldest">' +
                  esc(epochWhen(g.oldest)) +
                  "</td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="4">' +
              (!b
                ? "Backups not loaded."
                : b.exists
                  ? "No managed backups yet."
                  : "No backup directory yet. It is created on the first change.") +
              "</td></tr>";
          $("bundleDetails").innerHTML = m
            ? kv("Contents", esc(Object.keys(m.files || {}).join(", "))) +
              kv("Size", esc(num(Math.ceil(m.size / 1024)) + " KB")) +
              kv("Left out", esc((m.removed || []).join(", ") || "Nothing"))
            : "";
          $("downloadBundleBtn").disabled = !m?.downloadable;
          if (m?.downloadable && $("bundleMsg").textContent.startsWith("Download is off"))
            setMsg("bundleMsg", "", true);
          if (m && !m.downloadable)
            setMsg(
              "bundleMsg",
              "Download is off because some URLs embed credentials or query parameters (" +
                m.credential_urls.join(", ") +
                "). Export on the gateway host with model-gateway bundle export.",
            );
        }
        async function downloadBundle() {
          const btn = $("downloadBundleBtn");
          if (btn.disabled) return;
          btn.disabled = true;
          setMsg("bundleMsg", "Preparing bundle…", true);
          try {
            const headers = {},
              key = $("adminKey").value.trim();
            if (key) headers.Authorization = "Bearer " + key;
            const response = await fetch(api("/admin/api/bundle"), { headers });
            if (response.status === 401)
              throw new AuthError(
                "Your admin key was rejected. Unlock with a valid key.",
              );
            if (!response.ok) {
              let data = {};
              try {
                data = await response.json();
              } catch {}
              throw new Error(
                data.error?.message ||
                  "Download failed (HTTP " + response.status + "). Try again.",
              );
            }
            const name =
              /filename="([^"]+)"/.exec(
                response.headers.get("Content-Disposition") || "",
              )?.[1] || "model-gateway-bundle.tar.gz";
            const url = URL.createObjectURL(await response.blob());
            const a = document.createElement("a");
            a.href = url;
            a.download = name;
            document.body.append(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            setMsg("bundleMsg", "Downloaded " + name + ".", true);
          } catch (e) {
            if (e instanceof AuthError) lock(e.message);
            else setMsg("bundleMsg", e.message);
          } finally {
            btn.disabled = !cache.bundle?.downloadable;
          }
        }
        let pendingConsumer = null;
        function showNewKey(r, action) {
          $("newKeyValue").value = r.key;
          $("newKeyMeta").textContent =
            action +
            " " +
            r.id +
            ". The gateway saved it to " +
            r.key_file +
            "; consumers that read that file use it once they re-read it. Copies elsewhere, such as env files or other machines, need this value." +
            (r.enables_client_auth
              ? " /v1 now requires a key for every client."
              : "");
          $("newKeyPanel").hidden = false;
          $("newKeyPanel").scrollIntoView({ block: "start" });
          $("newKeyValue").focus();
          $("newKeyValue").select();
        }
        function clearNewKey() {
          $("newKeyValue").value = "";
          $("newKeyMeta").textContent = "";
          $("newKeyPanel").hidden = true;
        }
        function resetConsumer() {
          $("cConsumer").value = "";
          $("cRole").value = "runtime";
          $("cNamespaces").value = "";
          $("cProviders").value = "";
          $("cDirect").checked = false;
          setMsg("cMsg", "", true);
        }
        function resetConsumerConfirm() {
          pendingConsumer = null;
          $("cConfirm").value = "";
          setMsg("ccMsg", "", true);
          $("consumerConfirm").open = false;
          $("consumerConfirm").hidden = true;
        }
        function openConsumerConfirm(action, id) {
          if (mutationBusy) {
            toast("Wait for the current operation to finish.");
            return;
          }
          if (document.body.dataset.writes !== "true") {
            toast("Management is read-only. See Settings.");
            return;
          }
          const c = (cache.consumers?.consumers || []).find((x) => x.id === id);
          if (!c) return;
          const live = (c.permissions || []).includes("profiles:invoke")
            ? " This credential serves live model traffic."
            : "";
          pendingConsumer = { action, id };
          $("consumerConfirmTitle").textContent =
            (action === "rotate" ? "Rotate " : "Revoke ") + id;
          $("consumerConfirmWarn").textContent =
            action === "rotate"
              ? "The current key stops working immediately. Everything using " +
                id +
                " fails to authenticate until it has the new key, which is shown once." +
                live
              : "Requests with this key fail immediately and its managed key file is deleted. To restore access, add the credential again and distribute its new key." +
                live;
          $("confirmConsumerBtn").textContent =
            action === "rotate" ? "Rotate key" : "Revoke credential";
          $("cConfirmLabel").textContent = "Type " + id + " to confirm";
          $("cConfirm").value = "";
          setMsg("ccMsg", "", true);
          $("consumerConfirm").hidden = false;
          $("consumerConfirm").open = true;
          $("consumerConfirm").scrollIntoView({ block: "start" });
          $("cConfirm").focus();
        }
        async function saveConsumer() {
          return mutation("saveConsumerBtn", "cMsg", async () => {
            const consumer = $("cConsumer").value.trim();
            if (!consumer) throw new Error("Enter a consumer ID.");
            const namespaces = $("cNamespaces")
              .value.split(",")
              .map((s) => s.trim())
              .filter(Boolean);
            const role = $("cRole").value,
              providers = $("cProviders")
                .value.split(",")
                .map((s) => s.trim())
                .filter(Boolean);
            const r = await request("/admin/api/consumers", "POST", {
              consumer,
              role,
              namespaces: namespaces.length ? namespaces : null,
              allow_direct_models: $("cDirect").checked,
              ...(role === "manager" ? { providers } : {}),
            });
            if (r.status === "unchanged") {
              setMsg(
                "cMsg",
                r.id + " already exists with these settings. Its key is unchanged.",
                true,
              );
              await refresh();
              return;
            }
            resetConsumer();
            $("consumerFormset").open = false;
            if (r.key)
              showNewKey(
                r,
                r.status === "repaired" ? "Replaced the missing key for" : "Created",
              );
            else toast("Created " + r.id + " with its existing key file.");
            await refresh();
          });
        }
        async function confirmConsumer() {
          return mutation("confirmConsumerBtn", "ccMsg", async () => {
            const p = pendingConsumer;
            if (!p) throw new Error("Choose a credential first.");
            if ($("cConfirm").value.trim() !== p.id)
              throw new Error("Type " + p.id + " exactly to confirm.");
            const path = "/admin/api/consumers/" + encodeURIComponent(p.id);
            const r =
              p.action === "rotate"
                ? await request(path + "/rotate", "POST", { confirm: p.id })
                : await request(path, "DELETE", { confirm: p.id });
            resetConsumerConfirm();
            if (p.action === "rotate") showNewKey(r, "Rotated");
            else
              toast(
                "Revoked " +
                  r.id +
                  (r.warning
                    ? ". " + r.warning
                    : r.key_file_deleted
                      ? " and deleted its key file."
                      : "."),
              );
            await refresh();
          });
        }
        function rangeText(u) {
          const since = u.range?.since ?? u.summary?.first_ts,
            day = (ts) => {
              const d = new Date(ts * 1000);
              return d.toLocaleDateString([], {
                month: "short",
                day: "numeric",
                ...(d.getFullYear() !== new Date().getFullYear()
                  ? { year: "numeric" }
                  : {}),
              });
            };
          if (!since) return "";
          return u.range?.since == null
            ? " (since " + day(since) + ")"
            : u.range.bucket === "day"
              ? " (" + day(since) + " – " + day(u.range.until ?? Date.now() / 1000) + ")"
              : "";
        }
        async function loadUsage(window, gen = generation) {
          currentWindow = window;
          const seq = ++usageSeq;
          for (const b of document.querySelectorAll("#winSeg button"))
            b.setAttribute("aria-pressed", String(b.dataset.w === window));
          const preset = [...document.querySelectorAll("#winSeg button")].some(
            (b) => b.dataset.w === window,
          );
          $("customDays").value = preset ? "" : window.slice(0, -1);
          $("usageRange").textContent =
            "Loading " +
            windowLabel(window).toLowerCase() +
            "…" +
            (cache.usage
              ? " Previous data: " + windowLabel(cache.usageWindow) + "."
              : "");
          try {
            const u = await request(
              "/admin/api/usage" +
                (window ? "?window=" + encodeURIComponent(window) : ""),
            );
            if (seq !== usageSeq || gen !== generation || !unlocked) return;
            cache.usage = u;
            cache.usageWindow = window;
            delete failures.Usage;
            $("usageErr").classList.add("hidden");
            renderUsage();
            $("usageRange").textContent =
              windowLabel(window) + rangeText(u) + " · updated " + stamp();
          } catch (e) {
            if (seq !== usageSeq || gen !== generation) return;
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            failures.Usage = e.message;
            $("usageErr").textContent = "Could not refresh usage. " + e.message;
            $("usageErr").classList.remove("hidden");
            $("usageRange").textContent = cache.usage
              ? "Stale data: " +
                windowLabel(cache.usageWindow) +
                ". Retry by choosing a window."
              : "Usage unavailable. Choose a window to retry.";
          } finally {
            if (gen === generation) updateErrors();
          }
        }
        const usageSortValue = {
          model: (g) => g.model || "",
          tokens: (g) => (g.input_tokens || 0) + (g.output_tokens || 0),
        };
        function renderUsage() {
          const u = cache.usage;
          if (!u) return;
          const s = u.summary || {},
            groups = u.by_catalog_model || [];
          $("uRequests").textContent = num(s.requests);
          $("uRequestsDetail").textContent =
            num(s.ok || 0) + " successful · " + plural(s.errors || 0, "error");
          $("uTokens").textContent = compact(
            (s.input_tokens || 0) + (s.output_tokens || 0),
          );
          $("uTokensDetail").textContent =
            compact(s.input_tokens || 0) +
            " in · " +
            compact(s.output_tokens || 0) +
            " out · " +
            num(s.usage_reported_requests || 0) +
            "/" +
            num(s.requests || 0) +
            " reported";
          $("uCost").textContent = cost(s.cost_usd);
          $("uCostDetail").textContent =
            num(s.known_cost_requests || 0) +
            "/" +
            num(s.requests || 0) +
            " requests with a known cost" +
            (s.partial_pricing_requests
              ? " · " + num(s.partial_pricing_requests) + " partial"
              : "");
          $("uLatency").textContent = duration(s.avg_latency_ms);
          $("uLatencyDetail").textContent = "Recorded request latency";
          const charted = groups.filter((g) => g.cost_usd > 0 && g.model);
          const chartSelect = $("chartModel"),
            selected = chartSelect.value;
          chartSelect.innerHTML =
            '<option value="">All models</option>' +
            charted
              .map(
                (g) =>
                  '<option value="' + esc(g.model) + '">' + esc(g.model) + "</option>",
              )
              .join("");
          chartSelect.value = charted.some((g) => g.model === selected)
            ? selected
            : "";
          const unit = bucketUnit(u.series);
          $("usageChart").innerHTML = chartMarkup(
            u.series,
            chartSelect.value || null,
            "Known cost per " +
              unit +
              (chartSelect.value ? " · " + chartSelect.value : " · all models"),
          );
          const q = $("usageFilter").value.trim().toLowerCase(),
            { key, dir } = usageSort,
            value = usageSortValue[key] || ((g) => g[key] ?? -1);
          const rows = groups
            .filter(
              (g) =>
                !q ||
                [g.model, ...(g.providers || [])]
                  .join(" ")
                  .toLowerCase()
                  .includes(q),
            )
            .sort((a, b) => {
              const x = value(a),
                y = value(b);
              return (
                (typeof x === "string" ? x.localeCompare(y) : x - y) * dir
              );
            });
          for (const th of $("usageByModel").querySelectorAll("th")) {
            const b = th.querySelector("[data-sort]");
            if (b?.dataset.sort === key)
              th.setAttribute("aria-sort", dir < 0 ? "descending" : "ascending");
            else th.removeAttribute("aria-sort");
          }
          $("usageByModel").querySelector("tbody").innerHTML =
            rows
              .map(
                (g) =>
                  "<tr><td>" +
                  usageModelCell(g) +
                  '</td><td class="num" data-label="Requests">' +
                  num(g.requests) +
                  '</td><td class="num" data-label="Errors">' +
                  num(g.errors || 0) +
                  '</td><td class="num" data-label="Tokens in / out">' +
                  (g.usage_reported_requests
                    ? compact(g.input_tokens) + " / " + compact(g.output_tokens)
                    : '<span class="muted">Not reported</span>') +
                  '</td><td class="num" data-label="Avg duration">' +
                  duration(g.avg_latency_ms) +
                  '</td><td class="num" data-label="Known cost">' +
                  costCell(g.cost_usd, g.locality === "local") +
                  (g.unknown_cost_requests
                    ? '<span class="small">' +
                      num(g.unknown_cost_requests) +
                      " unknown</span>"
                    : "") +
                  '</td><td data-label="Share of cost">' +
                  share(g.cost_usd, s.cost_usd) +
                  "</td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="7">' +
              (groups.length
                ? "No models match this filter."
                : "No requests in this window.") +
              "</td></tr>";
          $("tokenAccounting").querySelector("tbody").innerHTML =
            groups
              .map(
                (g) =>
                  "<tr><td>" +
                  esc(text(g.model)) +
                  '</td><td class="num">' +
                  num(g.input_tokens) +
                  '</td><td class="num">' +
                  num(g.output_tokens) +
                  '</td><td class="num">' +
                  num(g.cached_read_tokens) +
                  '</td><td class="num">' +
                  num(g.reasoning_tokens) +
                  '</td><td class="num">' +
                  num(g.usage_reported_requests || 0) +
                  "/" +
                  num(g.requests) +
                  '</td><td class="num">' +
                  num(g.known_cost_requests || 0) +
                  "/" +
                  num(g.requests) +
                  "</td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="7">No accounting data.</td></tr>';
          $("usageByProvider").querySelector("tbody").innerHTML =
            (u.by_provider || [])
              .map(
                (r) =>
                  "<tr><td>" +
                  providerLink(r.dim) +
                  '</td><td class="num">' +
                  num(r.requests) +
                  '</td><td class="num">' +
                  num(r.errors || 0) +
                  '</td><td class="num">' +
                  costCell(r.cost_usd, localProviders.has(r.dim)) +
                  "</td></tr>",
              )
              .join("") ||
            '<tr class="empty"><td colspan="4">No requests in this window.</td></tr>';
        }
        let editingCostLimitId = null;
        let editingCostLimitOriginal = null;
        function costLimitScopeHtml(p) {
          const parts = [];
          if (p.provider) parts.push("Provider: " + p.provider);
          if (Array.isArray(p.providers) && p.providers.length)
            parts.push("Providers: " + p.providers.join(", "));
          if (p.account) parts.push("Account: " + p.account);
          if (p.source) parts.push("Source: " + p.source);
          if (!parts.length) parts.push("Global");
          return parts.map((s) => pill("", s)).join(" ");
        }
        function costLimitActionHtml(p) {
          if (p.on_exceeded === "fallback") {
            const target = p.fallback_provider
              ? "Fallback → " + p.fallback_provider
              : "Fallback (next ranked)";
            return pill(p.exceeded ? "warn" : "accent", target);
          }
          if (p.on_exceeded === "alert")
            return pill(p.exceeded ? "warn" : "", "Soft alert");
          return pill(p.exceeded ? "bad" : "", p.exceeded ? "Blocked" : "Block");
        }
        function costLimitWindowText(r) {
          if (!r) return "—";
          const w = r.window;
          let label = w || "—";
          if (w === "calendar_month")
            label = "Monthly" + (r.reset_day && r.reset_day !== 1 ? " (day " + r.reset_day + ")" : "");
          else if (w === "calendar_day") label = "Daily";
          else if (w === "calendar_week")
            label = "Weekly" + (r.week_start ? " (" + r.week_start + ")" : "");
          else if (w === "rolling_hours") label = "Rolling " + (r.hours || "?") + "h";
          else if (w === "rolling_days") label = "Rolling " + (r.days || "?") + "d";
          else if (w === "interval") label = "Every " + (r.interval_days || "?") + "d";
          else if (w === "lifetime") label = "Lifetime";
          let reset = "";
          if (r.resets_at) {
            const d = new Date(r.resets_at * 1000);
            reset =
              "Resets " +
              d.toLocaleDateString([], { month: "short", day: "numeric" });
          }
          return (
            esc(label) +
            (reset ? '<span class="small">' + esc(reset) + "</span>" : "")
          );
        }
        function costLimitProgressHtml(r) {
          if (!r) return '<span class="muted">—</span>';
          const pct = Math.max(0, Number(r.percent_used || 0));
          const width = Math.min(100, pct);
          const cls = r.exceeded || pct >= 100 ? " bad" : pct >= 80 ? " warn" : "";
          const note = r.exceeded
            ? "Exceeded"
            : cost(r.remaining_usd) + " left";
          return (
            '<span class="small">' +
            pct.toFixed(pct >= 10 ? 0 : 1) +
            "% · " +
            esc(note) +
            '</span><span class="share' +
            cls +
            '" aria-hidden="true"><span style="width:' +
            width.toFixed(1) +
            '%"></span></span>'
          );
        }
        function renderCostLimits() {
          const tbody = $("costLimitsTable").querySelector("tbody");
          if (!cache.costLimits) return;
          const items = cache.costLimits.cost_limits || [];
          tbody.innerHTML =
            items
              .map((p) => {
                const rules = p.rules || [];
                const r = rules[0] || null;
                const title = (r && r.label) || p.id;
                const statusBadge = !p.enabled
                  ? " " + pill("", "Disabled")
                  : p.exceeded
                    ? " " + pill(p.on_exceeded === "alert" ? "warn" : "bad", "Exceeded")
                    : "";
                const spentText = r
                  ? cost(r.spent_usd) + " / " + cost(r.limit_usd)
                  : "—";
                const extraRules =
                  rules.length > 1
                    ? '<span class="small">+' + (rules.length - 1) + " more rule(s)</span>"
                    : "";
                return (
                  "<tr><td><strong>" +
                  esc(title) +
                  "</strong>" +
                  statusBadge +
                  '<span class="small"><code>' +
                  esc(p.id) +
                  "</code></span>" +
                  extraRules +
                  '</td><td data-label="Scope">' +
                  costLimitScopeHtml(p) +
                  '</td><td data-label="Action">' +
                  costLimitActionHtml(p) +
                  '</td><td data-label="Window">' +
                  costLimitWindowText(r) +
                  '</td><td class="num" data-label="Spent / Limit">' +
                  esc(spentText) +
                  (r && r.requests != null
                    ? '<span class="small">' + plural(r.requests, "req") + "</span>"
                    : "") +
                  '</td><td data-label="Progress">' +
                  costLimitProgressHtml(r) +
                  '</td><td data-mgmt><div class="actions">' +
                  '<button class="btn secondary" data-edit-cost-limit="' +
                  esc(p.id) +
                  '">Edit</button>' +
                  '<button class="btn secondary" data-delete-cost-limit="' +
                  esc(p.id) +
                  '">Delete</button>' +
                  "</div></td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="7">No cost-limit policies configured.</td></tr>';
        }
        function syncCostLimitFormFields() {
          const scope = $("clScopeType").value;
          const scopeCfg = {
            provider: ["Provider ID", "google", "Provider ID from Connections (e.g. google)."],
            providers: ["Provider IDs", "google, openrouter", "Comma-separated provider IDs."],
            account: ["Account name", "personal", "Matches providers.<id>.account (e.g. personal, gtlabs)."],
            source: ["Caller source", "pi", "Consumer name, credential:<id>, or peer:<node>."],
            global: ["Scope value", "Applies to all providers", "No target needed for a global policy."],
          }[scope] || ["Target", "", ""];
          $("clScopeValueLabel").textContent = scopeCfg[0];
          $("clScopeValue").placeholder = scopeCfg[1];
          $("clScopeValueHint").textContent = scopeCfg[2];
          $("clScopeValue").disabled = scope === "global";
          if (scope === "global") $("clScopeValue").value = "";

          const allowFallback = scope === "provider";
          const fallbackOpt = $("clAction").querySelector('option[value="fallback"]');
          if (fallbackOpt) fallbackOpt.disabled = !allowFallback;
          if (!allowFallback && $("clAction").value === "fallback")
            $("clAction").value = "block";
          const isFallback = $("clAction").value === "fallback" && allowFallback;
          $("clFallback").disabled = !isFallback;
          if (!isFallback) $("clFallback").value = "";

          const win = $("clWindow").value;
          const winCfg = {
            calendar_month: ["Reset day (1–28)", "1", "Day of month when the window resets (default 1).", false],
            calendar_day: ["Window parameter", "Not used", "Resets daily at midnight in the chosen timezone.", true],
            calendar_week: ["Week start day", "monday", "Weekday name (default monday).", false],
            rolling_hours: ["Hours", "24", "Rolling window size in hours (required).", false],
            rolling_days: ["Days", "7", "Rolling window size in days (required).", false],
            interval: ["Interval (days)", "14", "Number of days per interval (required).", false],
            lifetime: ["Since (ISO date)", "", "Optional ISO date/timestamp start (blank = all time).", false],
          }[win] || ["Window parameter", "", "", true];
          $("clWindowParamLabel").textContent = winCfg[0];
          $("clWindowParam").placeholder = winCfg[1];
          $("clWindowParamHint").textContent = winCfg[2];
          $("clWindowParam").disabled = winCfg[3];
          if (winCfg[3]) $("clWindowParam").value = "";
        }
        function resetCostLimit() {
          editingCostLimitId = null;
          editingCostLimitOriginal = null;
          $("costLimitFormTitle").textContent = "Add or edit a cost-limit policy";
          $("clId").value = "";
          $("clId").readOnly = false;
          $("clLabel").value = "";
          $("clScopeType").value = "provider";
          $("clScopeValue").value = "";
          $("clAction").value = "block";
          $("clFallback").value = "";
          $("clWindow").value = "calendar_month";
          $("clLimit").value = "";
          $("clWindowParam").value = "1";
          $("clTimezone").value = "America/New_York";
          $("clEnabled").checked = true;
          syncCostLimitFormFields();
          setMsg("clMsg", "", true);
        }
        function editCostLimit(id) {
          const p = (cache.costLimits?.cost_limits || []).find((x) => x.id === id);
          if (!p) return;
          editingCostLimitId = id;
          editingCostLimitOriginal = p;
          const r = (p.rules || [])[0] || {};
          $("costLimitFormTitle").textContent = "Edit policy: " + id;
          $("clId").value = p.id;
          $("clId").readOnly = true;
          $("clLabel").value = r.label || "";
          if (p.provider) {
            $("clScopeType").value = "provider";
            $("clScopeValue").value = p.provider;
          } else if (Array.isArray(p.providers) && p.providers.length) {
            $("clScopeType").value = "providers";
            $("clScopeValue").value = p.providers.join(", ");
          } else if (p.account) {
            $("clScopeType").value = "account";
            $("clScopeValue").value = p.account;
          } else if (p.source) {
            $("clScopeType").value = "source";
            $("clScopeValue").value = p.source;
          } else {
            $("clScopeType").value = "global";
            $("clScopeValue").value = "";
          }
          $("clAction").value = p.on_exceeded || "block";
          $("clFallback").value = p.fallback_provider || "";
          $("clWindow").value = r.window || "calendar_month";
          $("clLimit").value = r.limit_usd != null ? String(r.limit_usd) : "";
          syncCostLimitFormFields();
          const w = $("clWindow").value;
          if (w === "calendar_month")
            $("clWindowParam").value = r.reset_day != null ? String(r.reset_day) : "1";
          else if (w === "calendar_week")
            $("clWindowParam").value = r.week_start || "monday";
          else if (w === "rolling_hours")
            $("clWindowParam").value = r.hours != null ? String(r.hours) : "";
          else if (w === "rolling_days")
            $("clWindowParam").value = r.days != null ? String(r.days) : "";
          else if (w === "interval")
            $("clWindowParam").value = r.interval_days != null ? String(r.interval_days) : "";
          else if (w === "lifetime")
            $("clWindowParam").value = r.since || "";
          $("clTimezone").value = r.timezone || "";
          $("clEnabled").checked = p.enabled !== false;
          setMsg("clMsg", "", true);
          $("costLimitFormset").open = true;
          $("costLimitFormset").scrollIntoView({ block: "start" });
          $("clLimit").focus();
        }
        async function saveCostLimit() {
          return mutation("saveCostLimitBtn", "clMsg", async () => {
            const id = $("clId").value.trim();
            if (!id) throw new Error("Enter a policy ID.");
            const limitUsd = Number($("clLimit").value);
            if (!Number.isFinite(limitUsd) || limitUsd <= 0)
              throw new Error("Enter a positive USD limit.");
            const scope = $("clScopeType").value;
            const scopeVal = $("clScopeValue").value.trim();
            const payload = {
              enabled: $("clEnabled").checked,
              on_exceeded: $("clAction").value,
            };
            if (scope === "provider") {
              if (!scopeVal) throw new Error("Enter a provider ID.");
              payload.provider = scopeVal;
              if (
                editingCostLimitOriginal &&
                editingCostLimitOriginal.provider === scopeVal &&
                editingCostLimitOriginal.source
              ) {
                payload.source = editingCostLimitOriginal.source;
              }
            } else if (scope === "providers") {
              const list = scopeVal
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);
              if (!list.length) throw new Error("Enter at least one provider ID.");
              payload.providers = list;
            } else if (scope === "account") {
              if (!scopeVal) throw new Error("Enter an account name.");
              payload.account = scopeVal;
            } else if (scope === "source") {
              if (!scopeVal) throw new Error("Enter a caller source.");
              payload.source = scopeVal;
            }
            const fb = $("clFallback").value.trim();
            if (payload.on_exceeded === "fallback" && fb)
              payload.fallback_provider = fb;

            const win = $("clWindow").value;
            const rule = { window: win, limit_usd: limitUsd };
            const label = $("clLabel").value.trim();
            if (label) rule.label = label;
            const tz = $("clTimezone").value.trim();
            if (tz) rule.timezone = tz;
            const param = $("clWindowParam").value.trim();
            if (win === "calendar_month" && param) {
              const d = Number(param);
              if (!Number.isInteger(d) || d < 1 || d > 28)
                throw new Error("Reset day must be an integer from 1 to 28.");
              rule.reset_day = d;
            } else if (win === "calendar_week" && param) {
              rule.week_start = param.toLowerCase();
            } else if (win === "rolling_hours") {
              const h = Number(param);
              if (!Number.isFinite(h) || h <= 0)
                throw new Error("Enter a positive number of hours.");
              rule.hours = h;
            } else if (win === "rolling_days") {
              const d = Number(param);
              if (!Number.isFinite(d) || d <= 0)
                throw new Error("Enter a positive number of days.");
              rule.days = d;
            } else if (win === "interval") {
              const d = Number(param);
              if (!Number.isInteger(d) || d < 1)
                throw new Error("Enter an integer interval in days (>= 1).");
              rule.interval_days = d;
              const origR = (editingCostLimitOriginal?.rules || [])[0];
              if (origR && origR.anchor_date) rule.anchor_date = origR.anchor_date;
            } else if (win === "lifetime" && param) {
              rule.since = param;
            }

            const extraRules = (editingCostLimitOriginal?.rules || [])
              .slice(1)
              .map((er) => {
                const kept = { window: er.window, limit_usd: er.limit_usd };
                for (const k of [
                  "label",
                  "timezone",
                  "hours",
                  "days",
                  "week_start",
                  "reset_day",
                  "interval_days",
                  "anchor_date",
                  "since",
                ]) {
                  if (er[k] != null) kept[k] = er[k];
                }
                return kept;
              });
            payload.rules = [rule, ...extraRules];

            await request(
              "/admin/api/cost-limits/" + encodeURIComponent(id),
              "PUT",
              payload,
            );
            resetCostLimit();
            $("costLimitFormset").open = false;
            toast("Saved cost-limit policy " + id + ".");
            await refresh();
          });
        }
        async function deleteCostLimit(id) {
          if (mutationBusy) {
            toast("Wait for the current operation to finish.");
            return;
          }
          if (!confirm("Delete cost-limit policy " + id + "?")) return;
          mutationBusy = true;
          try {
            await request(
              "/admin/api/cost-limits/" + encodeURIComponent(id),
              "DELETE",
            );
            if (editingCostLimitId === id) {
              resetCostLimit();
              $("costLimitFormset").open = false;
            }
            toast("Deleted cost-limit policy " + id + ".");
            await refresh();
          } catch (e) {
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            toast("Could not delete policy: " + e.message);
          } finally {
            mutationBusy = false;
          }
        }
        function renderAlerts() {
          const tbody = $("alertsTable").querySelector("tbody");
          if (!cache.alerts) return;
          const items = cache.alerts.alerts || [];
          tbody.innerHTML =
            items
              .map((ev) => {
                const sev = String(ev.severity || ev.data?.severity || "info").toLowerCase();
                const sevCls =
                  sev === "error" || sev === "critical"
                    ? "bad"
                    : sev === "warning" || sev === "warn"
                      ? "warn"
                      : "accent";
                const title = ev.title || ev.data?.title || ev.type || "Alert";
                const msg = ev.description || ev.data?.message || "";
                const tsEpoch = ev.time ? Date.parse(ev.time) / 1000 : null;
                const timeStr = tsEpoch && Number.isFinite(tsEpoch) ? ago(tsEpoch) : text(ev.time);
                const acked = ev.acknowledged_at != null;
                return (
                  "<tr><td title=\"" +
                  esc(ev.time || "") +
                  '">' +
                  esc(timeStr) +
                  '</td><td data-label="Severity">' +
                  pill(sevCls, sev) +
                  '</td><td data-label="Alert"><strong>' +
                  esc(title) +
                  "</strong>" +
                  (msg ? '<span class="small">' + esc(msg) + "</span>" : "") +
                  (ev.subject
                    ? '<span class="small"><code>' + esc(ev.subject) + "</code></span>"
                    : "") +
                  '</td><td data-label="Status">' +
                  pill(acked ? "ok" : "warn", acked ? "Acknowledged" : "Active") +
                  '</td><td data-mgmt>' +
                  (acked
                    ? '<span class="muted">—</span>'
                    : '<button class="btn secondary" data-ack-alert="' +
                      esc(ev.id) +
                      '">Acknowledge</button>') +
                  "</td></tr>"
                );
              })
              .join("") ||
            '<tr class="empty"><td colspan="5">No alerts recorded.</td></tr>';
        }
        async function ackAlert(id) {
          if (mutationBusy) return;
          mutationBusy = true;
          try {
            await request(
              "/admin/api/alerts/" +
                id.split("/").map(encodeURIComponent).join("/") +
                "/ack",
              "POST",
            );
            toast("Alert acknowledged.");
            await refresh();
          } catch (e) {
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            toast("Could not acknowledge alert: " + e.message);
          } finally {
            mutationBusy = false;
          }
        }
        async function sendTestAlert() {
          if (mutationBusy) return;
          mutationBusy = true;
          $("testAlertBtn").disabled = true;
          try {
            await request("/admin/api/alerts/test", "POST", {});
            toast("Test alert sent.");
            await refresh();
          } catch (e) {
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            toast("Could not send test alert: " + e.message);
          } finally {
            mutationBusy = false;
            $("testAlertBtn").disabled = false;
          }
        }
        function openDrawer(kind, name) {
          detailKind = kind;
          detailName = name;
          if ($("drawer").hidden) {
            returnFocus = document.activeElement;
            $("drawer").hidden = false;
            $("drawerScrim").hidden = false;
            $("appChrome").inert = true;
            document.body.classList.add("drawer-open");
          }
          $("drawer").setAttribute("aria-label", kind + ": " + name);
          $("drawer").focus();
        }
        function closeDrawer(opts = {}) {
          ++detailSeq;
          $("drawer").hidden = true;
          $("drawerScrim").hidden = true;
          $("appChrome").inert = false;
          document.body.classList.remove("drawer-open");
          $("drawerBody").innerHTML = "";
          detailKind = null;
          detailName = null;
          if (!opts.skipHash) setHash(currentTab);
          if (
            returnFocus?.isConnected &&
            returnFocus.getClientRects().length &&
            !returnFocus.closest("[inert]")
          )
            returnFocus.focus();
          else if (unlocked) $("tab-" + currentTab).focus();
          returnFocus = null;
        }
        function detailHeader(name, kind) {
          return (
            '<div class="detail-head"><div><p class="small">' +
            esc(kind) +
            "</p><h2>" +
            esc(name) +
            '</h2></div><button class="close" data-close-detail type="button">Close</button></div>'
          );
        }
        async function detail(kind, name, path, render, opts = {}) {
          const tab = {
            model: "models",
            provider: "connections",
            request: "activity",
          }[kind];
          showTab(tab, { skipHash: true });
          if (!opts.skipHash) setHash(tab, name);
          openDrawer(kind, name);
          const seq = ++detailSeq,
            gen = generation;
          $("drawerBody").innerHTML =
            detailHeader(name, kind) +
            '<div class="loading-bar">Loading details…</div>';
          try {
            const data = await request(path);
            if (seq === detailSeq && gen === generation && unlocked)
              render(name, data);
          } catch (e) {
            if (seq !== detailSeq || gen !== generation) return;
            if (e instanceof AuthError) {
              lock(e.message);
              return;
            }
            $("drawerBody").innerHTML =
              detailHeader(name, kind) +
              '<div class="inline-err" role="alert">' +
              esc(e.message) +
              "</div>" +
              button(
                "data-retry-detail",
                kind,
                "Retry details",
                "btn secondary",
              );
          }
        }
        function showModelDetail(name, opts) {
          return detail(
            "model",
            name,
            "/admin/api/models/" +
              encodeURIComponent(name) +
              "/stats?window=" +
              modelWindow,
            renderModelDetail,
            opts,
          );
        }
        function showProviderDetail(name, opts) {
          return detail(
            "provider",
            name,
            "/admin/api/providers/" +
              encodeURIComponent(name) +
              "/stats?window=7d",
            renderProviderDetail,
            opts,
          );
        }
        function showRequestDetail(name, opts) {
          return detail(
            "request",
            name,
            "/admin/api/requests/" + encodeURIComponent(name),
            (n, d) => renderRequestDetail(d.request || {}),
            opts,
          );
        }
        function shellQuote(value) {
          return "'" + String(value).replace(/'/g, "'\\''") + "'";
        }
        function usageExample(name) {
          return (
            "curl " +
            shellQuote(location.origin + api("/v1/chat/completions")) +
            ' \\\n  -H "Authorization: Bearer $MODEL_GATEWAY_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d ' +
            shellQuote(
              JSON.stringify({
                model: name,
                messages: [{ role: "user", content: "Hello" }],
              }),
            )
          );
        }
        function recentTable(rows) {
          return (
            '<p class="small">Latest 25 recorded requests, independent of the usage window.</p><div class="scroll"><table class="inventory"><thead><tr><th>When</th><th>Model</th><th>Outcome</th><th class="num">Duration</th><th class="num">Cost</th></tr></thead><tbody>' +
            ((rows || [])
              .map(
                (r) =>
                  "<tr><td>" +
                  whenCell(r) +
                  '</td><td data-label="Model">' +
                  requestModel(r) +
                  '</td><td data-label="Outcome">' +
                  outcomePill(r) +
                  '</td><td class="num" data-label="Duration">' +
                  duration(r.latency_ms) +
                  '</td><td class="num" data-label="Cost">' +
                  costCell(r.cost_usd, localProviders.has(r.provider)) +
                  "</td></tr>",
              )
              .join("") ||
              '<tr class="empty"><td colspan="5">No requests recorded.</td></tr>') +
            "</tbody></table></div>"
          );
        }
        const modelWindows = {
          "24h": "24 hours",
          "7d": "7 days",
          "30d": "30 days",
          "90d": "90 days",
        };
        function modelUsageMarkup(data) {
          const unit = bucketUnit(data.series),
            last = data.recent?.[0]?.ts;
          return (
            '<div class="sec-head" style="margin-top:0"><h3>Usage</h3><div class="segmented" aria-label="Model usage window">' +
            Object.entries(modelWindows)
              .map(
                ([w, label]) =>
                  '<button type="button" data-model-window="' +
                  w +
                  '" aria-pressed="' +
                  (w === modelWindow) +
                  '">' +
                  label +
                  "</button>",
              )
              .join("") +
            '</div></div><p class="small">' +
            esc(windowLabel(modelWindow)) +
            ". Last request: " +
            esc(last ? ago(last) + " (" + clock(last) + ")" : "Not recorded") +
            '.</p><div class="strip">' +
            stats(data.usage || {}) +
            "</div>" +
            chartMarkup(data.series, null, "Known cost per " + unit)
          );
        }
        async function loadModelUsage(name, window) {
          modelWindow = window;
          const seq = ++modelUsageSeq,
            detail = detailSeq,
            gen = generation;
          for (const b of document.querySelectorAll("[data-model-window]"))
            b.setAttribute("aria-pressed", String(b.dataset.modelWindow === window));
          try {
            const data = await request(
              "/admin/api/models/" +
                encodeURIComponent(name) +
                "/stats?window=" +
                window,
            );
            if (
              seq !== modelUsageSeq ||
              detail !== detailSeq ||
              gen !== generation ||
              !unlocked ||
              !$("modelUsage")
            )
              return;
            $("modelUsage").innerHTML = modelUsageMarkup(data);
            $("modelUsage")
              .querySelector('[data-model-window="' + window + '"]')
              ?.focus();
          } catch (e) {
            if (seq !== modelUsageSeq || detail !== detailSeq) return;
            if (e instanceof AuthError) lock(e.message);
            else toast("Could not load model usage. " + e.message);
          }
        }
        function renderModelDetail(name, data) {
          if (!data.model) {
            $("drawerBody").innerHTML =
              detailHeader(name, "Model") +
              '<p class="empty-state">This model is no longer in the catalog.</p>';
            return;
          }
          const m = data.model,
            groups = modelPools(m),
            example = usageExample(name),
            price = m.pricing_status || "unknown";
          let html =
            detailHeader(name, "Model") +
            '<div class="toolbar">' +
            modelStatus(m) +
            button("data-edit-model", name, "Edit model", "btn secondary") +
            "</div>";
          html +=
            '<section class="detail-section"><h3>Use this model</h3><p>Client-facing ID: <code>' +
            esc(name) +
            "</code> " +
            button("data-copy-command", name, "Copy ID") +
            '</p><p class="small">Accepted IDs: ' +
            esc((data.routable_ids || m.routable_ids || [name]).join(", ")) +
            '</p><p class="small">Set <code>MODEL_GATEWAY_API_KEY</code> to an authorized client key in your terminal. Running this example sends a real request and may incur charges.</p><pre>' +
            esc(example) +
            "</pre>" +
            button(
              "data-copy-command",
              example,
              "Copy request example",
              "btn secondary",
            ) +
            "</section>";
          html +=
            '<section class="detail-section"><h3>Capabilities & cost</h3><div class="kv-grid">' +
            kv(
              "Vision",
              m.vision ? "Native image input" : "No native image input",
            ) +
            kv(
              "Tools",
              m.tools == null
                ? "Support not recorded"
                : m.tools
                  ? "Supported"
                  : "Not supported",
            ) +
            kv("Reasoning", esc(m.thinking || "Not recorded")) +
            kv(
              "Reasoning levels",
              esc((m.thinking_levels || []).join(", ") || "Not recorded"),
            ) +
            kv("Context limit", num(m.context) + " tokens") +
            kv("Maximum output", num(m.max_output_tokens) + " tokens") +
            kv("Pricing status", esc(price)) +
            kv(
              "USD / million tokens",
              m.pricing
                ? Object.entries(m.pricing)
                    .map(([k, v]) =>
                      k === "long_context" && v && typeof v === "object"
                        ? "over " + num(v.above_prompt_tokens) + " prompt tokens: " +
                          Object.entries(v)
                            .filter(([tk]) => tk !== "above_prompt_tokens")
                            .map(([tk, tv]) => esc(tk.replace(/_/g, " ")) + " $" + esc(tv))
                            .join(", ")
                        : esc(k.replace(/_/g, " ")) + ": $" + esc(v),
                    )
                    .join(" · ")
                : price === "unmetered"
                  ? "Unmetered; recorded cost is zero"
                  : "Pricing not configured",
            ) +
            "</div></section>";
          html +=
            '<section class="detail-section"><h3>Routing</h3>' +
            (groups.length
              ? groups.map(poolMarkup).join("")
              : m.pool
                ? "<p>Routing group: " +
                  esc(m.pool) +
                  ". Workspace details are unavailable; refresh routing data.</p>"
                : "<p>Active connection: " +
                  liveConnectionCell(m, []) +
                  '</p>' +
                  rankedTiersMarkup(m) +
                  '<p class="small">Configuration readiness does not verify upstream availability.</p>') +
            '<div class="kv-grid">' +
            kv(
              "Upstream model ID",
              "<code>" +
                esc(text(m.provider_model_id || m.omlx_id)) +
                "</code>",
            ) +
            kv(
              "Configured model fallback",
              m.fallback_model
                ? modelLink(m.fallback_model)
                : "None configured",
            ) +
            kv("Image handling", visionRouting(m)) +
            "</div></section>";
          html +=
            '<section class="detail-section" id="modelUsage">' +
            modelUsageMarkup(data) +
            '</section><section class="detail-section"><h3>Recent requests</h3>' +
            recentTable(data.recent) +
            "</section>";
          $("drawerBody").innerHTML = html;
          $("drawerBody")
            .querySelector("[data-edit-model]")
            .setAttribute("data-mgmt", "");
        }
        function visionRouting(m) {
          return m.vision
            ? "Native image input."
            : "Text only: each image is replaced with a note saying it was omitted.";
        }
        function renderProviderDetail(id, data) {
          const p = data.provider;
          if (!p) {
            $("drawerBody").innerHTML =
              detailHeader(id, "Connection") +
              '<p class="empty-state">This connection is no longer configured.</p>';
            return;
          }
          const member = memberRows().find((m) => m.id === id),
            assigned = associatedModels(p),
            groups = pools().filter((g) => g.members.some((m) => m.id === id));
          let html =
            detailHeader(id, "Connection") +
            '<div class="toolbar">' +
            connectionPill(p, "Configuration complete") +
            button(
              "data-edit-provider",
              id,
              "Edit connection",
              "btn secondary",
            ) +
            '</div><p class="small" style="margin-top:12px">Readiness is a local configuration check, not an upstream availability test.</p>';
          const check = checks.get(id);
          html +=
            '<section class="detail-section"><h3>Connection</h3><div class="kv-grid">' +
            kv(
              "Base URL",
              "<code>" + esc(p.base_url || "Not configured") + "</code>",
            ) +
            kv("Protocol", esc(p.protocol)) +
            kv("API key", esc(keySourceText(p))) +
            kv(
              "Last explicit check",
              esc(
                check
                  ? check.label + " · " + check.at + " (this browser session)"
                  : "Not recorded",
              ),
            ) +
            "</div>" +
            (p.issues?.length
              ? '<p class="notice warn">' + esc(issuesText(p.issues)) + "</p>"
              : "") +
            (p.warnings?.length
              ? '<p class="notice warn">' + esc(keyWarningsText(p.warnings)) + "</p>"
              : "") +
            '</section><section class="detail-section"><h3>Assigned models</h3><div class="assigned-models">' +
            (assigned.map((m) => modelLink(modelName(m))).join(" · ") ||
              "Unused: no enabled models assigned.") +
            "</div></section>";
          if (groups.length)
            html +=
              '<section class="detail-section"><h3>Routing groups (workspace pools)</h3>' +
              groups.map(poolMarkup).join("") +
              "</section>";
          if (member)
            html +=
              '<section class="detail-section"><h3>Workspace diagnostics</h3>' +
              workspaceMarkup(member) +
              "</section>";
          html +=
            '<section class="detail-section"><h3>Last 7 days</h3><div class="strip">' +
            stats(data.usage || {}) +
            '</div></section><section class="detail-section"><h3>Recent requests</h3>' +
            recentTable(data.recent) +
            "</section>";
          $("drawerBody").innerHTML = html;
          $("drawerBody")
            .querySelector("[data-edit-provider]")
            .setAttribute("data-mgmt", "");
        }
        function renderRequestDetail(r) {
          let html =
            detailHeader("Request " + text(r.id), "Activity") +
            "<p>" +
            outcomePill(r) +
            " " +
            esc(when(r)) +
            "</p>" +
            (r.error ? '<p class="inline-err">' + esc(r.error) + "</p>" : "");
          html +=
            '<section class="detail-section"><h3>Recorded routing</h3><div class="kv-grid">' +
            kv("Requested model", modelLink(r.model)) +
            kv("Recorded connection", providerLink(r.provider)) +
            kv(
              "Recorded upstream ID",
              "<code>" + esc(text(r.provider_model_id)) + "</code>",
            ) +
            kv("Failover / attempt chain", "Not recorded") +
            kv("Vision extraction link", "Not recorded") +
            kv("Endpoint", "<code>" + esc(text(r.endpoint)) + "</code>") +
            '</div><p class="small">The ledger does not record the complete attempt chain or guarantee the final workspace after failover. Do not infer that no failover occurred.</p></section>';
          html +=
            '<section class="detail-section"><h3>Timing & cost</h3><div class="kv-grid">' +
            kv("Recorded latency", duration(r.latency_ms)) +
            kv("Mode", r.is_stream ? "Streaming" : "Non-streaming") +
            kv("Known cost", cost(r.cost_usd)) +
            kv(
              "Accounting",
              r.cost_usd == null
                ? "Cost unknown"
                : r.pricing_complete
                  ? "Complete"
                  : "Partial: some pricing classes missing",
            ) +
            '</div><p class="small">Recorded latency is not a time-to-first-token or a guaranteed full stream duration.</p></section><details><summary>Token accounting & protocol details</summary><div class="kv-grid">' +
            kv("Usage reported", r.usage_reported ? "Yes" : "No") +
            kv("Input tokens", num(r.input_tokens)) +
            kv("Output tokens", num(r.output_tokens)) +
            kv("Cached read", num(r.cached_read_tokens)) +
            kv("Cache write", num(r.cache_write_tokens)) +
            kv("Extended cache write", num(r.cache_write_1h_tokens)) +
            kv("Reasoning tokens", num(r.reasoning_tokens)) +
            kv(
              "Missing pricing classes",
              esc(
                Array.isArray(r.missing_pricing_classes)
                  ? r.missing_pricing_classes.join(", ") || "None"
                  : text(r.missing_pricing_classes),
              ),
            ) +
            kv("HTTP status", esc(text(r.status))) +
            "</div></details>";
          $("drawerBody").innerHTML = html;
        }
        function resetProvider() {
          editingProvider = null;
          for (const id of ["pId", "pBaseUrl", "pApiKey"]) $(id).value = "";
          $("pId").readOnly = false;
          $("pProtocol").value = "openai";
          $("pMsg").textContent = "";
          $("providerFormTitle").textContent = "Add a connection";
          $("deleteProviderBtn").hidden = true;
          $("discoverPanel").classList.add("hidden");
        }
        function resetModel() {
          editingModel = null;
          for (const id of [
            "mName",
            "mPmid",
            "mAlias",
            "mContext",
            "mMaxOut",
            "mThinking",
            "mThinkingLevels",
            "mThinkingFmt",
            "mPricing",
            "mDesc",
          ])
            $(id).value = "";
          $("mName").readOnly = false;
          $("mVision").checked = false;
          $("mEnabled").checked = true;
          $("mPricingStatus").value = "unknown";
          $("mMsg").textContent = "";
          $("modelFormTitle").textContent = "Register a model";
          $("deleteModelBtn").hidden = true;
          $("previewPanel").classList.add("hidden");
          fillSelect(
            "mProvider",
            providers().map((p) => p.id),
            "Choose a connection",
          );
          fillSelect(
            "mPool",
            pools().map((p) => p.id),
            "Direct connection",
          );
          $("mPool").disabled = true;
        }
        function openForm(kind) {
          if (mutationBusy) {
            toast("Wait for the current operation to finish.");
            return false;
          }
          if (document.body.dataset.writes !== "true") {
            toast("Management is read-only. See Settings.");
            return false;
          }
          closeDrawer({ skipHash: true });
          const [tab, formId, fieldId] = {
            model: ["models", "modelFormset", "mName"],
            provider: ["connections", "providerFormset", "pId"],
            consumer: ["consumers", "consumerFormset", "cConsumer"],
          }[kind];
          showTab(tab);
          $(formId).open = true;
          $(formId).scrollIntoView({ block: "start" });
          $(fieldId).focus();
          return true;
        }
        function editProvider(id) {
          if (mutationBusy) {
            toast("Wait for the current operation to finish.");
            return;
          }
          const p = providers().find((p) => p.id === id);
          if (!p || failures.Connections) {
            toast("Refresh connections successfully before editing.");
            return;
          }
          resetProvider();
          editingProvider = id;
          $("pId").value = id;
          $("pId").readOnly = true;
          $("pBaseUrl").value = p.base_url || "";
          $("pProtocol").value = p.protocol || "openai";
          $("pApiKey").value = "";
          if (p.base_url_redacted)
            setMsg(
              "pMsg",
              "This URL contains hidden authentication components. Enter a complete replacement URL before saving; the displayed redacted URL cannot safely replace it.",
            );
          $("providerFormTitle").textContent = "Edit connection: " + id;
          $("deleteProviderBtn").hidden = false;
          openForm("provider");
        }
        function editModel(name) {
          if (mutationBusy) {
            toast("Wait for the current operation to finish.");
            return;
          }
          const m = findModel(name);
          if (
            !m ||
            failures.Models ||
            !cache.pools ||
            failures["Routing groups"]
          ) {
            toast(
              "Refresh models and routing groups successfully before editing.",
            );
            return;
          }
          resetModel();
          editingModel = m;
          $("mName").value = modelName(m);
          $("mName").readOnly = true;
          $("mProvider").value = m.configured_provider || m.provider || "";
          for (const [field, value] of Object.entries({
            mPmid: m.provider_model_id || m.omlx_id,
            mAlias: m.alias,
            mContext: m.context,
            mMaxOut: m.max_output_tokens,
            mThinking: m.thinking,
            mThinkingLevels: (m.thinking_levels || []).join(", "),
            mThinkingFmt: m.thinking_format,
            mPricing: m.pricing ? JSON.stringify(m.pricing) : "",
            mDesc: m.desc,
          }))
            $(field).value = value ?? "";
          $("mVision").checked = !!m.vision;
          $("mEnabled").checked = m.enabled !== false;
          $("mPricingStatus").value = m.pricing_status || "unknown";
          $("mPool").value = m.pool || modelPools(m)[0]?.id || "";
          $("mPool").disabled = true;
          $("modelFormTitle").textContent = "Edit model: " + modelName(m);
          $("deleteModelBtn").hidden = false;
          openForm("model");
        }
        function setMsg(id, message, ok = false) {
          $(id).textContent = message;
          $(id).className = "msg " + (ok ? "ok-c" : "bad-c");
        }
        async function mutation(buttonId, messageId, fn) {
          if (
            document.body.dataset.writes !== "true" ||
            mutationBusy ||
            $(buttonId).disabled
          )
            return;
          mutationBusy = true;
          const epoch = sessionEpoch;
          const controls = [
            ...document.querySelectorAll(
              ".formset input, .formset select, .formset textarea, .formset button, [data-add-model], [data-add-provider], [data-edit-model], [data-edit-provider], [data-add-consumer], [data-rotate-consumer], [data-revoke-consumer]",
            ),
          ].map((el) => [el, el.disabled]);
          for (const [el] of controls) el.disabled = true;
          setMsg(messageId, "Working…", true);
          try {
            await fn();
          } catch (e) {
            if (epoch !== sessionEpoch) return;
            if (e instanceof AuthError) lock(e.message);
            else setMsg(messageId, e.message);
          } finally {
            mutationBusy = false;
            for (const [el, disabled] of controls) el.disabled = disabled;
            $("mPool").disabled = true;
          }
        }
        function collectModel() {
          const name = $("mName").value.trim(),
            provider = $("mProvider").value,
            upstream = $("mPmid").value.trim();
          if (!name || !provider || !upstream)
            throw new Error(
              "Enter a model ID, connection, and upstream model ID.",
            );
          const body = {
            provider,
            provider_model_id: upstream,
            vision: $("mVision").checked,
            enabled: $("mEnabled").checked,
            alias: $("mAlias").value.trim(),
            desc: $("mDesc").value.trim(),
            thinking: $("mThinking").value.trim(),
            thinking_levels: $("mThinkingLevels")
              .value.split(",")
              .map((v) => v.trim())
              .filter(Boolean),
            thinking_format: $("mThinkingFmt").value.trim(),
            pricing_status: $("mPricingStatus").value,
          };
          for (const [field, key] of [
            ["mContext", "context"],
            ["mMaxOut", "max_output_tokens"],
          ]) {
            if ($(field).value) {
              const n = Number($(field).value);
              if (!Number.isSafeInteger(n) || n <= 0)
                throw new Error("Token limits must be positive whole numbers.");
              body[key] = n;
            }
          }
          if (body.pricing_status === "metered") {
            try {
              body.pricing = JSON.parse($("mPricing").value);
            } catch {
              throw new Error(
                "Enter valid pricing JSON with input and output rates.",
              );
            }
          } else body.pricing = null;
          return { name, body };
        }
        async function saveProvider() {
          return mutation("saveProviderBtn", "pMsg", async () => {
            const id = $("pId").value.trim().toLowerCase();
            if (!id || !$("pBaseUrl").value.trim())
              throw new Error("Enter a connection ID and base URL.");
            const existing = providers().find((p) => p.id === id);
            if (
              existing?.base_url_redacted &&
              $("pBaseUrl").value.trim() === existing.base_url
            )
              throw new Error(
                "The displayed URL is redacted. Enter a complete replacement URL or use the operator CLI to preserve its hidden components.",
              );
            const body = {
              base_url: $("pBaseUrl").value.trim(),
              protocol: $("pProtocol").value,
            };
            if ($("pApiKey").value) body.api_key = $("pApiKey").value;
            await request(
              "/admin/api/providers/" + encodeURIComponent(id),
              "POST",
              body,
            );
            $("pApiKey").value = "";
            checks.delete(id);
            editingProvider = id;
            $("pId").readOnly = true;
            $("deleteProviderBtn").hidden = false;
            setMsg(
              "pMsg",
              "Saved and activated. Check the saved connection, then discover models.",
              true,
            );
            await refresh();
          });
        }
        async function validateProvider() {
          return mutation("validateProviderBtn", "pMsg", async () => {
            const id = $("pId").value.trim();
            if (!providers().some((p) => p.id === id))
              throw new Error("Save this connection before checking it.");
            const r = await request(
              "/admin/api/providers/" + encodeURIComponent(id) + "/validate",
              "POST",
            );
            checks.set(id, {
              at: stamp(),
              label: r.ok ? "Inventory accessible" : "Inventory check failed",
            });
            renderProviders();
            setMsg(
              "pMsg",
              r.ok
                ? "Model inventory accessible: " +
                    num(r.model_count) +
                    " models. Inference was not tested."
                : "Inventory check failed: " + text(r.error || r.status_code),
              !!r.ok,
            );
          });
        }
        async function discoverModels() {
          return mutation("discoverBtn", "pMsg", async () => {
            const id = $("pId").value.trim();
            if (!providers().some((p) => p.id === id))
              throw new Error(
                "Save this connection before discovering models.",
              );
            const r = await request(
              "/admin/api/providers/" + encodeURIComponent(id) + "/discover",
              "POST",
            );
            if (r.status !== "verified")
              throw new Error(
                "Discovery did not verify this connection: " +
                  text(r.status) +
                  ". Check authentication and protocol support.",
              );
            $("discoverPanel").classList.remove("hidden");
            $("discoverMeta").textContent =
              (r.models || []).length +
              " upstream IDs. Review capabilities and pricing before registering.";
            $("discoverTable").querySelector("tbody").innerHTML =
              (r.models || [])
                .map(
                  (m) =>
                    "<tr><td><code>" +
                    esc(m.id) +
                    "</code></td><td>" +
                    (m.registered
                      ? "Already registered"
                      : button(
                          "data-register-discovered",
                          m.id,
                          "Register",
                          "btn secondary",
                        )) +
                    "</td></tr>",
                )
                .join("") ||
              '<tr class="empty"><td colspan="2">No models were discovered.</td></tr>';
            setMsg(
              "pMsg",
              "Discovery complete. Select an unregistered model below.",
              true,
            );
          });
        }
        async function saveModel() {
          return mutation("saveModelBtn", "mMsg", async () => {
            const { name, body } = collectModel();
            await request(
              "/admin/api/models/" + encodeURIComponent(name),
              "POST",
              body,
            );
            setMsg(
              "mMsg",
              "Saved and activated. Changes are live in the machine-local catalog.",
              true,
            );
            $("previewPanel").classList.add("hidden");
            await refresh();
            editingModel = findModel(name);
            $("mName").readOnly = true;
            $("deleteModelBtn").hidden = false;
          });
        }
        async function previewModel() {
          return mutation("previewModelBtn", "mMsg", async () => {
            const { name, body } = collectModel();
            const pool =
              editingModel?.pool || modelPools(editingModel || { name })[0]?.id;
            if (pool) body.pool = pool;
            const r = await request(
              "/admin/api/models/" + encodeURIComponent(name) + "/preview",
              "POST",
              body,
            );
            $("previewPanel").classList.remove("hidden");
            $("previewPanel").innerHTML =
              "<h3>Configuration preview</h3><p>" +
              pill(
                r.routable ? "ok" : "warn",
                r.routable ? "Locally routable" : "Needs attention",
              ) +
              '</p><p class="small">No upstream request was made. Circuit state is not checked. No configuration was saved.</p><ol>' +
              (r.route || [])
                .map(
                  (p) =>
                    "<li>" +
                    esc(p.provider) +
                    ": " +
                    esc(
                      p.usable
                        ? "configuration complete"
                        : p.reason || "unavailable",
                    ) +
                    "</li>",
                )
                .join("") +
              "</ol>" +
              (r.issues || [])
                .concat(
                  (r.clashes || []).map(
                    (c) => "ID " + c.id + " belongs to " + c.model,
                  ),
                )
                .map((i) => '<p class="bad-c">' + esc(i) + "</p>")
                .join("");
            setMsg(
              "mMsg",
              r.ok
                ? "Preview complete. Review before saving."
                : "Resolve the preview issues before saving.",
              !!r.ok,
            );
          });
        }
        async function deleteProvider() {
          return mutation("deleteProviderBtn", "pMsg", async () => {
            const id = $("pId").value.trim(),
              p = providers().find((p) => p.id === id);
            if (!p) throw new Error("Select an existing connection.");
            if (p.pool_memberships?.length)
              throw new Error(
                "This connection belongs to workspace pools. Use the transactional workspace CLI to change membership before deletion.",
              );
            const n = associatedModels(p).length;
            if (
              !confirm(
                "Delete connection " +
                  id +
                  "? " +
                  n +
                  " enabled model(s) reference it. Configuration is reloaded immediately.",
              )
            ) {
              setMsg("pMsg", "Deletion canceled.", true);
              return;
            }
            await request(
              "/admin/api/providers/" + encodeURIComponent(id),
              "DELETE",
            );
            resetProvider();
            setMsg(
              "pMsg",
              "Connection deleted and configuration reloaded.",
              true,
            );
            await refresh();
          });
        }
        async function deleteModel() {
          return mutation("deleteModelBtn", "mMsg", async () => {
            const name = $("mName").value.trim();
            if (!name) throw new Error("Select a model.");
            if (
              !confirm(
                "Delete " +
                  name +
                  " and its aliases from the catalog? Clients using these IDs will no longer be able to route requests.",
              )
            ) {
              setMsg("mMsg", "Deletion canceled.", true);
              return;
            }
            await request(
              "/admin/api/models/" + encodeURIComponent(name),
              "DELETE",
            );
            resetModel();
            setMsg("mMsg", "Model deleted from the catalog.", true);
            await refresh();
          });
        }
        document.addEventListener("click", (e) => {
          const b = e.target.closest("button");
          if (!b) return;
          if (b.dataset.tab) {
            closeDrawer({ skipHash: true });
            showTab(b.dataset.tab);
            return;
          }
          if (b.dataset.go) {
            closeDrawer({ skipHash: true });
            showTab(b.dataset.go);
            return;
          }
          if (b.hasAttribute("data-view-failures")) {
            showTab("activity");
            $("requestOutcome").value = "failed";
            renderRequests();
            return;
          }
          if (b.dataset.sort) {
            usageSort =
              usageSort.key === b.dataset.sort
                ? { key: b.dataset.sort, dir: -usageSort.dir }
                : { key: b.dataset.sort, dir: b.dataset.sort === "model" ? 1 : -1 };
            renderUsage();
            return;
          }
          if (b.dataset.modelWindow) {
            if (detailKind === "model")
              loadModelUsage(detailName, b.dataset.modelWindow);
            return;
          }
          if (b.hasAttribute("data-close-detail")) {
            closeDrawer();
            return;
          }
          if (b.hasAttribute("data-copy-command")) {
            copy(b.dataset.copyCommand);
            return;
          }
          if (b.dataset.openModel) {
            showModelDetail(b.dataset.openModel);
            return;
          }
          if (b.dataset.openProvider) {
            showProviderDetail(b.dataset.openProvider);
            return;
          }
          if (b.dataset.openRequest) {
            showRequestDetail(b.dataset.openRequest);
            return;
          }
          if (b.dataset.showPool) {
            closeDrawer({ skipHash: true });
            showTab("connections");
            $("routingGroups").open = true;
            document
              .getElementById("pool-" + b.dataset.showPool)
              ?.scrollIntoView({ block: "start" });
            return;
          }
          if (b.dataset.editProvider) {
            editProvider(b.dataset.editProvider);
            return;
          }
          if (b.dataset.editModel) {
            editModel(b.dataset.editModel);
            return;
          }
          if (b.hasAttribute("data-add-provider")) {
            if (mutationBusy) return;
            resetProvider();
            openForm("provider");
            return;
          }
          if (b.hasAttribute("data-add-model")) {
            if (mutationBusy) return;
            resetModel();
            openForm("model");
            return;
          }
          if (b.hasAttribute("data-add-consumer")) {
            if (mutationBusy) return;
            resetConsumer();
            openForm("consumer");
            return;
          }
          if (b.hasAttribute("data-cancel-consumer")) {
            resetConsumer();
            $("consumerFormset").open = false;
            return;
          }
          if (b.dataset.rotateConsumer) {
            openConsumerConfirm("rotate", b.dataset.rotateConsumer);
            return;
          }
          if (b.dataset.revokeConsumer) {
            openConsumerConfirm("revoke", b.dataset.revokeConsumer);
            return;
          }
          if (["recApply", "recBack", "recAuto"].includes(b.id)) {
            changeRecommendation(b.id);
            return;
          }
          if (b.id === "catalogSyncBtn") {
            catalogPost("/admin/api/directory/sync", undefined, "Synced with models.dev.");
            return;
          }
          if (b.id === "catalogResetRanking") {
            catalogChange({ provider_preference: [] }, "Default provider order restored.");
            return;
          }
          if (b.dataset.rankUp || b.dataset.rankDown) {
            moveProvider(b.dataset.rankUp || b.dataset.rankDown, b.dataset.rankUp ? -1 : 1);
            return;
          }
          if (b.dataset.lineFollow || b.dataset.lineUnfollow || b.dataset.lineDefault) {
            const line = b.dataset.lineFollow || b.dataset.lineUnfollow || b.dataset.lineDefault;
            const value = b.dataset.lineDefault ? null : !!b.dataset.lineFollow;
            catalogChange(
              { lines: { [line]: value } },
              value === null ? "Line back to its default." : value ? "Following " + line + "." : "Stopped following " + line + ".",
            );
            return;
          }
          if (b.dataset.dirOn || b.dataset.dirOff) {
            const name = b.dataset.dirOn || b.dataset.dirOff;
            const models = new Set(cache.directory?.settings?.models || []);
            if (b.dataset.dirOn) models.add(name);
            else models.delete(name);
            catalogChange({ models: [...models] }, (b.dataset.dirOn ? "Turned on " : "Turned off ") + name + ".");
            return;
          }
          if (b.dataset.holdApprove || b.dataset.holdReject) {
            const id = b.dataset.holdApprove || b.dataset.holdReject;
            catalogPost(
              "/admin/api/directory/holds/" + id.split("/").map(encodeURIComponent).join("/"),
              { approve: !!b.dataset.holdApprove },
              b.dataset.holdApprove ? "Change applied." : "Kept the previous entry.",
            );
            return;
          }
          if (b.hasAttribute("data-cancel-consumer-confirm")) {
            resetConsumerConfirm();
            return;
          }
          if (b.hasAttribute("data-cancel-provider")) {
            resetProvider();
            $("providerFormset").open = false;
            return;
          }
          if (b.hasAttribute("data-cancel-model")) {
            resetModel();
            $("modelFormset").open = false;
            return;
          }
          if (b.hasAttribute("data-add-cost-limit")) {
            if (mutationBusy) return;
            resetCostLimit();
            $("costLimitFormset").open = true;
            $("costLimitFormset").scrollIntoView({ block: "start" });
            $("clId").focus();
            return;
          }
          if (b.hasAttribute("data-cancel-cost-limit")) {
            resetCostLimit();
            $("costLimitFormset").open = false;
            return;
          }
          if (b.dataset.editCostLimit) {
            if (mutationBusy) return;
            editCostLimit(b.dataset.editCostLimit);
            return;
          }
          if (b.dataset.deleteCostLimit) {
            deleteCostLimit(b.dataset.deleteCostLimit);
            return;
          }
          if (b.dataset.ackAlert) {
            ackAlert(b.dataset.ackAlert);
            return;
          }
          if (b.dataset.registerDiscovered) {
            const p = $("pId").value;
            resetModel();
            $("mName").value = b.dataset.registerDiscovered.split("/").pop();
            $("mProvider").value = p;
            $("mPmid").value = b.dataset.registerDiscovered;
            openForm("model");
            setMsg(
              "mMsg",
              "Discovered IDs do not include capabilities or prices. Review the fields and preview the route.",
              true,
            );
            return;
          }
          if (b.dataset.retryDetail) {
            const f = {
              model: showModelDetail,
              provider: showProviderDetail,
              request: showRequestDetail,
            }[b.dataset.retryDetail];
            f?.(detailName);
          }
        });
        document.addEventListener("change", (e) => {
          const box = e.target.closest?.("input[data-zdr-toggle]");
          if (!box) return;
          if (
            !box.checked &&
            !confirm(
              "Allow OpenRouter routes that keep prompts? Some providers behind OpenRouter store or train on requests.",
            )
          ) {
            box.checked = true;
            return;
          }
          catalogChange(
            { provider_policy: { openrouter: { zero_retention_only: box.checked } } },
            box.checked ? "OpenRouter: zero-retention routes only." : "OpenRouter: all routes allowed.",
          );
        });
        for (const [id, event, fn] of [
          ["modelFilter", "input", renderModels],
          ["recSlot", "change", () => renderRecommendations(cache.directory?.recommendations)],
          ["recModel", "change", renderRecommendationFacts],
          ["lineFilter", "input", renderCatalog],
          ["lineShow", "change", renderCatalog],
          [
            "dirSearch",
            "input",
            () => {
              clearTimeout(dirTimer);
              dirTimer = setTimeout(loadDirectoryModels, 250);
            },
          ],
          ["dirProvider", "change", loadDirectoryModels],
          ["modelLocality", "change", renderModels],
          ["modelProviderFilter", "change", renderModels],
          ["modelCapability", "change", renderModels],
          ["modelUsed", "change", renderModels],
          ["modelSort", "change", renderModels],
          ["usageFilter", "input", renderUsage],
          ["chartModel", "change", renderUsage],
          ["clScopeType", "change", syncCostLimitFormFields],
          ["clAction", "change", syncCostLimitFormFields],
          ["clWindow", "change", syncCostLimitFormFields],
          [
            "requestLimit",
            "change",
            () =>
              loadResource(
                "requests",
                "/admin/api/requests?limit=" + $("requestLimit").value,
                "Requests",
                "requestsStatus",
                generation,
              ),
          ],
          ["providerFilter", "input", renderProviders],
          ["requestFilter", "input", renderRequests],
          ["requestOutcome", "change", renderRequests],
        ])
          $(id).addEventListener(event, fn);
        for (const [id, fn] of [
          ["unlockBtn", unlock],
          ["refreshBtn", refresh],
          ["lockBtn", () => lock()],
          ["saveProviderBtn", saveProvider],
          ["validateProviderBtn", validateProvider],
          ["discoverBtn", discoverModels],
          ["deleteProviderBtn", deleteProvider],
          ["saveModelBtn", saveModel],
          ["previewModelBtn", previewModel],
          ["deleteModelBtn", deleteModel],
          ["saveConsumerBtn", saveConsumer],
          ["confirmConsumerBtn", confirmConsumer],
          ["saveCostLimitBtn", saveCostLimit],
          ["testAlertBtn", sendTestAlert],
          ["copyNewKeyBtn", () => copy($("newKeyValue").value)],
          ["dismissNewKeyBtn", clearNewKey],
          ["downloadBundleBtn", downloadBundle],
        ])
          $(id).addEventListener("click", fn);
        $("keyToggle").addEventListener("click", () => {
          const show = $("adminKey").type === "password";
          $("adminKey").type = show ? "text" : "password";
          $("keyToggle").textContent = show ? "Hide" : "Show";
          $("keyToggle").setAttribute(
            "aria-label",
            show ? "Hide admin key" : "Show admin key",
          );
        });
        $("adminKey").addEventListener("keydown", (e) => {
          if (e.key === "Enter") unlock();
        });
        $("drawerScrim").addEventListener("click", () => closeDrawer());
        document.querySelector(".nav").addEventListener("keydown", (e) => {
          const target = e.target.closest("[data-tab]");
          if (!target) return;
          let i = tabs.indexOf(target.dataset.tab);
          if (e.key === "ArrowRight") i = (i + 1) % tabs.length;
          else if (e.key === "ArrowLeft")
            i = (i + tabs.length - 1) % tabs.length;
          else if (e.key === "Home") i = 0;
          else if (e.key === "End") i = tabs.length - 1;
          else return;
          e.preventDefault();
          showTab(tabs[i]);
          $("tab-" + tabs[i]).focus();
        });
        document.addEventListener("keydown", (e) => {
          if (!$("drawer").hidden) {
            if (e.key === "Escape") {
              e.preventDefault();
              closeDrawer();
            }
            if (e.key === "Tab") {
              const els = [
                ...$("drawer").querySelectorAll(
                  'button:not(:disabled),a[href],input,select,textarea,summary,[tabindex="0"]',
                ),
              ].filter((el) => el.getClientRects().length);
              const first = els[0],
                last = els.at(-1);
              if (!first) {
                e.preventDefault();
                $("drawer").focus();
              } else if (
                e.shiftKey &&
                (document.activeElement === first ||
                  document.activeElement === $("drawer"))
              ) {
                e.preventDefault();
                last.focus();
              } else if (
                !e.shiftKey &&
                (document.activeElement === last ||
                  document.activeElement === $("drawer"))
              ) {
                e.preventDefault();
                first.focus();
              }
            }
            return;
          }
          if (
            e.key === "r" &&
            !/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) &&
            !e.metaKey &&
            !e.ctrlKey &&
            !e.altKey
          )
            refresh();
        });
        for (const b of document.querySelectorAll("#winSeg button"))
          b.addEventListener("click", () => loadUsage(b.dataset.w));
        $("customWindow").addEventListener("submit", (e) => {
          e.preventDefault();
          const days = Number($("customDays").value);
          if (Number.isInteger(days) && days >= 1 && days <= 3650)
            loadUsage(days + "d");
        });
        window.addEventListener("pagehide", clearNewKey);
        window.addEventListener("popstate", applyHash);
        window.addEventListener("hashchange", applyHash);
        $("thinkingLink").href = api("/v1/debug/thinking");
        resetProvider();
        resetModel();
        resetConsumer();
        resetCostLimit();
        showTab(location.hash.slice(1).split("/")[0] || "overview", {
          skipHash: true,
        });
        let stored = "";
        try {
          stored = sessionStorage.getItem(STORAGE_KEY) || "";
        } catch {}
        if (stored) {
          $("adminKey").value = stored;
          unlock();
        } else $("adminKey").focus();
      })();
    </script>
  </body>
</html>
"""
