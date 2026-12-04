"""Built-in alerting & CloudEvents 1.0 publishing for model-gateway.

Every alert is persisted in ``ledger.db`` (``alerts`` table, deduplicated by
deterministic CloudEvents ``id`` per billing window) and published as a CNCF
CloudEvents 1.0 JSON envelope so ``pi-jobs`` (via Webhook or NDJSON Watch),
Home Assistant, ntfy, Slack/Discord bridges, and custom subscribers can consume
events without custom adapters.

Configured in ``config.yaml``::

    alerts:
      macos_notification: true          # native macOS Notification Center (osascript)
      webhooks:
        - id: pi-jobs-cost-alerts
          url: http://127.0.0.1:8790/api/hooks/12
          bearer_token_file: ~/.config/model-gateway/secrets/pi-jobs-hook.token
          # events: [com.model-gateway.cost_limit.exceeded]  # optional filter
      # command: /path/to/notify-script # optional shell command (receives MODEL_GATEWAY_ALERT_* env)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from src import ledger
from src.secret_files import read_api_key_file

log = logging.getLogger("model-gateway.alerts")

CLOUDEVENTS_SPEC_VERSION = "1.0"
CLOUDEVENTS_SOURCE = "urn:model-gateway"
EVENT_COST_LIMIT_EXCEEDED = "com.model-gateway.cost_limit.exceeded"
EVENT_TEST = "com.model-gateway.alert.test"

# Rolling windows slide continuously; deduplicate rolling alerts once per cooldown window.
_ROLLING_ALERT_BUCKET_SECONDS = 6 * 3600
_WEBHOOK_TIMEOUT_SECONDS = 10.0
_COMMAND_TIMEOUT_SECONDS = 30.0
_ALERTS_KEYS = frozenset({"macos_notification", "webhooks", "command"})
_WEBHOOK_KEYS = frozenset({"id", "url", "bearer_token_file", "headers", "events", "enabled"})

# Active SSE subscribers (asyncio.Queue instances per connected /admin/api/alerts/stream client).
_subscribers_lock = threading.Lock()
_subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()


def subscribe() -> tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
    """Register an SSE subscriber queue for real-time CloudEvents delivery."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=64)
    entry = (loop, q)
    with _subscribers_lock:
        _subscribers.add(entry)
    return entry


def unsubscribe(entry: tuple[asyncio.AbstractEventLoop, asyncio.Queue]) -> None:
    with _subscribers_lock:
        _subscribers.discard(entry)


def _broadcast_sse(event: dict) -> None:
    with _subscribers_lock:
        targets = list(_subscribers)
    for loop, q in targets:
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_put_nowait_drop_oldest, q, event)
        except RuntimeError:
            pass


def _put_nowait_drop_oldest(q: asyncio.Queue, event: dict) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(event)
    except asyncio.QueueFull:
        pass


def validate_alerts_config(raw: object) -> dict:
    """Validate and normalize the top-level ``alerts:`` config block."""
    if raw is None or raw == {}:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("alerts must be a mapping")
    unknown = set(raw) - _ALERTS_KEYS
    if unknown:
        raise ValueError(f"alerts has unknown field(s): {', '.join(sorted(unknown))}")

    out: dict = {}
    if "macos_notification" in raw:
        if not isinstance(raw["macos_notification"], bool):
            raise ValueError("alerts.macos_notification must be a boolean")
        out["macos_notification"] = raw["macos_notification"]

    if "command" in raw and raw["command"] is not None:
        if not isinstance(raw["command"], str) or not raw["command"].strip():
            raise ValueError("alerts.command must be a non-empty command string")
        out["command"] = raw["command"].strip()

    if "webhooks" in raw and raw["webhooks"] is not None:
        if not isinstance(raw["webhooks"], list):
            raise ValueError("alerts.webhooks must be a list")
        normalized_hooks: list[dict] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw["webhooks"]):
            if not isinstance(item, dict):
                raise ValueError(f"alerts.webhooks[{idx}] must be a mapping")
            bad = set(item) - _WEBHOOK_KEYS
            if bad:
                raise ValueError(f"alerts.webhooks[{idx}] has unknown field(s): {', '.join(sorted(bad))}")
            url = item.get("url")
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"alerts.webhooks[{idx}].url is required")
            parsed = urlparse(url.strip())
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"alerts.webhooks[{idx}].url must be an http(s) URL")
            hook_id = str(item.get("id") or f"webhook-{idx + 1}").strip()
            if not hook_id or hook_id in seen_ids:
                raise ValueError(f"alerts.webhooks[{idx}].id must be non-empty and unique")
            seen_ids.add(hook_id)
            enabled = item.get("enabled", True)
            if not isinstance(enabled, bool):
                raise ValueError(f"alerts.webhooks[{idx}].enabled must be a boolean")
            hook: dict = {"id": hook_id, "url": url.strip(), "enabled": enabled}
            if item.get("bearer_token_file") is not None:
                if not isinstance(item["bearer_token_file"], str) or not item["bearer_token_file"].strip():
                    raise ValueError(f"alerts.webhooks[{idx}].bearer_token_file must be a path string")
                hook["bearer_token_file"] = item["bearer_token_file"].strip()
            if item.get("headers") is not None:
                if not isinstance(item["headers"], dict) or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in item["headers"].items()
                ):
                    raise ValueError(f"alerts.webhooks[{idx}].headers must be a string-to-string mapping")
                hook["headers"] = dict(item["headers"])
            if item.get("events") is not None:
                if not isinstance(item["events"], list) or any(not isinstance(e, str) or not e.strip() for e in item["events"]):
                    raise ValueError(f"alerts.webhooks[{idx}].events must be a list of event type strings")
                hook["events"] = [e.strip() for e in item["events"]]
            normalized_hooks.append(hook)
        out["webhooks"] = normalized_hooks

    return out


def masked_alerts_config(config: dict) -> dict:
    """Return a safe-to-expose summary of the alerts configuration (no tokens/secrets)."""
    raw = config.get("alerts")
    if not isinstance(raw, dict):
        return {"macos_notification": False, "webhooks": [], "command": None}
    hooks = []
    for item in raw.get("webhooks") or []:
        if not isinstance(item, dict):
            continue
        hooks.append({
            "id": item.get("id"),
            "url": item.get("url"),
            "enabled": item.get("enabled", True),
            "has_bearer_token_file": bool(item.get("bearer_token_file")),
            "events": list(item.get("events") or []),
        })
    return {
        "macos_notification": bool(raw.get("macos_notification", False)),
        "webhooks": hooks,
        "command": raw.get("command") or None,
    }


def _iso_now(now: float) -> str:
    return datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")


def build_cloudevent(
    *,
    alert_id: str,
    event_type: str,
    subject: str,
    severity: str,
    title: str,
    message: str,
    data: dict,
    now: float | None = None,
) -> dict:
    """Build a CNCF CloudEvents 1.0 JSON envelope.

    Top-level ``title`` and ``description`` are also mirrored inside ``data`` so
    both strict CloudEvents consumers and ``pi-jobs`` Watch/Webhook templates get
    clean human-readable fields immediately.
    """
    ts = time.time() if now is None else float(now)
    return {
        "specversion": CLOUDEVENTS_SPEC_VERSION,
        "id": alert_id,
        "source": CLOUDEVENTS_SOURCE,
        "type": event_type,
        "time": _iso_now(ts),
        "subject": subject,
        "datacontenttype": "application/json",
        "title": title,
        "description": message,
        "severity": severity,
        "data": {
            "severity": severity,
            "title": title,
            "message": message,
            **data,
        },
    }


def cost_limit_alert_id(policy_eval, *, now: float | None = None) -> str:
    """Deterministic per-window id so each policy alerts once per window."""
    rule_ev = policy_eval.blocking_rule
    if rule_ev is None:
        return f"cost-limit:{policy_eval.policy_id}"
    window = rule_ev.rule["window"]
    if window in ("rolling_hours", "rolling_days"):
        current = time.time() if now is None else float(now)
        bucket = int(current // _ROLLING_ALERT_BUCKET_SECONDS)
        return f"cost-limit:{policy_eval.policy_id}:{window}:{bucket}"
    if rule_ev.window_start is not None:
        return f"cost-limit:{policy_eval.policy_id}:{window}:{int(rule_ev.window_start)}"
    return f"cost-limit:{policy_eval.policy_id}:{window}:all"


def _send_macos_notification(title: str, message: str) -> str | None:
    if platform.system() != "Darwin":
        return "not macOS"
    if os.environ.get("MODEL_GATEWAY_ALERTS_MACOS", "").strip().lower() in ("0", "false", "off"):
        return "disabled by env"
    # Escape backslashes and double quotes for AppleScript string literals; no shell invocation.
    def _esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")[:240]

    script = f'display notification "{_esc(message)}" with title "{_esc(title)}"'
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            log.warning("macOS notification failed (rc=%d): %s", proc.returncode, err)
            return err or f"exit {proc.returncode}"
    except Exception as exc:  # noqa: BLE001
        log.warning("macOS notification failed: %s", exc)
        return str(exc)
    return None


def _send_webhook(hook: dict, event: dict, config_path: Path | None) -> str | None:
    if not hook.get("enabled", True):
        return None
    allowed_events = hook.get("events")
    if allowed_events and event.get("type") not in allowed_events:
        return None

    headers = {
        "Content-Type": "application/cloudevents+json; charset=utf-8",
        "ce-specversion": str(event.get("specversion", CLOUDEVENTS_SPEC_VERSION)),
        "ce-id": str(event.get("id", "")),
        "ce-source": str(event.get("source", CLOUDEVENTS_SOURCE)),
        "ce-type": str(event.get("type", "")),
        "ce-subject": str(event.get("subject", "")),
        "ce-time": str(event.get("time", "")),
    }
    if isinstance(hook.get("headers"), dict):
        headers.update(hook["headers"])
    token_file = hook.get("bearer_token_file")
    if token_file and config_path is not None:
        try:
            token = read_api_key_file(token_file, config_path)
            if token:
                headers["Authorization"] = f"Bearer {token}"
        except OSError as exc:
            log.warning("Alert webhook %r token file unreadable: %s", hook.get("id"), exc)
            return f"token_file unreadable: {exc}"
    try:
        resp = httpx.post(
            hook["url"],
            content=json.dumps(event).encode("utf-8"),
            headers=headers,
            timeout=_WEBHOOK_TIMEOUT_SECONDS,
        )
        if resp.status_code >= 400:
            msg = f"HTTP {resp.status_code}"
            log.warning("Alert webhook %r returned %s", hook.get("id"), msg)
            return msg
    except Exception as exc:  # noqa: BLE001
        log.warning("Alert webhook %r failed: %s", hook.get("id"), exc)
        return str(exc)
    return None


def _send_command(command: str, event: dict) -> str | None:
    env = {
        **os.environ,
        "MODEL_GATEWAY_ALERT_ID": str(event.get("id", "")),
        "MODEL_GATEWAY_ALERT_EVENT": str(event.get("type", "")),
        "MODEL_GATEWAY_ALERT_SUBJECT": str(event.get("subject", "")),
        "MODEL_GATEWAY_ALERT_SEVERITY": str(event.get("severity", "")),
        "MODEL_GATEWAY_ALERT_TITLE": str(event.get("title", "")),
        "MODEL_GATEWAY_ALERT_MESSAGE": str(event.get("description", "")),
        "MODEL_GATEWAY_ALERT_JSON": json.dumps(event),
    }
    try:
        proc = subprocess.run(
            ["/bin/sh", "-c", command],
            capture_output=True,
            text=True,
            timeout=_COMMAND_TIMEOUT_SECONDS,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            log.warning("Alert command failed (rc=%d): %s", proc.returncode, err)
            return err or f"exit {proc.returncode}"
    except Exception as exc:  # noqa: BLE001
        log.warning("Alert command failed: %s", exc)
        return str(exc)
    return None


def dispatch_sinks(event: dict, config: dict, *, config_path: Path | None = None) -> dict:
    """Deliver a CloudEvent to all configured sinks (macOS, webhooks, command, SSE)."""
    _broadcast_sse(event)
    raw = config.get("alerts")
    if not isinstance(raw, dict):
        return {"delivered": [], "errors": {}}

    delivered: list[str] = []
    errors: dict[str, str] = {}

    if raw.get("macos_notification"):
        err = _send_macos_notification(str(event.get("title", "Model Gateway")), str(event.get("description", "")))
        if err is None:
            delivered.append("macos_notification")
        else:
            errors["macos_notification"] = err

    for hook in raw.get("webhooks") or []:
        if not isinstance(hook, dict) or not hook.get("enabled", True):
            continue
        hid = str(hook.get("id") or hook.get("url"))
        err = _send_webhook(hook, event, config_path)
        if err is None:
            delivered.append(f"webhook:{hid}")
        else:
            errors[f"webhook:{hid}"] = err

    if raw.get("command"):
        err = _send_command(str(raw["command"]), event)
        if err is None:
            delivered.append("command")
        else:
            errors["command"] = err

    return {"delivered": delivered, "errors": errors}


def emit_cost_limit_alert(
    policy_eval,
    config: dict,
    *,
    config_path: Path | None = None,
    now: float | None = None,
    async_dispatch: bool = True,
) -> dict | None:
    """Persist and publish a deduplicated CloudEvent for an exceeded cost-limit policy.

    Returns the CloudEvent dict if newly fired, or ``None`` if already emitted for this window.
    """
    if not policy_eval.exceeded or policy_eval.blocking_rule is None:
        return None
    ts = time.time() if now is None else float(now)
    alert_id = cost_limit_alert_id(policy_eval, now=ts)
    severity = "warning" if policy_eval.on_exceeded == "alert" else "critical"
    kind_label = "Soft cost limit reached" if policy_eval.on_exceeded == "alert" else (
        "Cost limit fallback triggered" if policy_eval.on_exceeded == "fallback" else "Hard cost limit reached"
    )
    title = f"Model Gateway: {kind_label} ({policy_eval.policy_id})"
    message = policy_eval.error_message()
    rule_dict = policy_eval.blocking_rule.to_dict()
    event = build_cloudevent(
        alert_id=alert_id,
        event_type=EVENT_COST_LIMIT_EXCEEDED,
        subject=policy_eval.policy_id,
        severity=severity,
        title=title,
        message=message,
        data={
            "policy_id": policy_eval.policy_id,
            "action": policy_eval.on_exceeded,
            "account": getattr(policy_eval, "account", None),
            "provider": policy_eval.provider,
            "providers": list(getattr(policy_eval, "providers", ()) or ()),
            "source": policy_eval.source,
            "fallback_provider": policy_eval.fallback_provider,
            "rule": rule_dict,
        },
        now=ts,
    )
    inserted = ledger.record_alert_once(
        alert_id=alert_id,
        ts=ts,
        event_type=EVENT_COST_LIMIT_EXCEEDED,
        subject=policy_eval.policy_id,
        severity=severity,
        title=title,
        message=message,
        payload=event,
    )
    if not inserted:
        return None

    log.warning("ALERT [%s] %s", severity.upper(), message)
    if async_dispatch:
        threading.Thread(
            target=dispatch_sinks,
            args=(event, config),
            kwargs={"config_path": config_path},
            daemon=True,
        ).start()
    else:
        dispatch_sinks(event, config, config_path=config_path)
    return event


def send_test_alert(config: dict, *, config_path: Path | None = None, message: str | None = None) -> dict:
    """Emit a live test CloudEvent through all configured sinks (not persisted as a cost breach)."""
    ts = time.time()
    alert_id = f"alert-test:{int(ts * 1000)}"
    title = "Model Gateway: Test Alert"
    msg = message or "Cost-limit alerting is active on Model Gateway."
    event = build_cloudevent(
        alert_id=alert_id,
        event_type=EVENT_TEST,
        subject="test",
        severity="info",
        title=title,
        message=msg,
        data={"test": True},
        now=ts,
    )
    ledger.record_alert_once(
        alert_id=alert_id,
        ts=ts,
        event_type=EVENT_TEST,
        subject="test",
        severity="info",
        title=title,
        message=msg,
        payload=event,
    )
    delivery = dispatch_sinks(event, config, config_path=config_path)
    return {"event": event, **delivery}
