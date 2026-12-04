"""Per-provider spend limits with rolling, calendar, interval, and lifetime windows.

Configured per provider in ``config.yaml``::

    providers:
      google:
        base_url: https://generativelanguage.googleapis.com/v1beta/openai
        api_key_file: ~/.config/model-gateway/secrets/google.api-key
        cost_limits:
          on_exceeded: fallback           # "fallback" (default) | "block"
          fallback_provider: openrouter   # optional; defaults to next ranked provider
          rules:
            - limit_usd: 10.0
              window: calendar_month      # reset_day: 1..31 (default 1)
            - limit_usd: 3.0
              window: rolling_hours
              hours: 24

Supported windows:
  - ``rolling_hours``  (``hours`` > 0): sliding window ``[now - hours*3600, now]``
  - ``rolling_days``   (``days`` > 0): sliding window ``[now - days*86400, now]``
  - ``calendar_day``   (optional ``timezone``): since midnight today in timezone
  - ``calendar_week``  (optional ``week_start``, ``timezone``): since start of week
  - ``calendar_month`` (optional ``reset_day`` 1..31, ``timezone``): monthly billing cycle
  - ``interval``       (``interval_days`` >= 1, ``anchor_date`` YYYY-MM-DD, optional ``timezone``):
                       repeating N-day billing cycle anchored on ``anchor_date``
  - ``lifetime``       (optional ``since`` YYYY-MM-DD or ISO-8601 datetime, ``timezone``):
                       cumulative spend since ``since`` (or all time)
"""

from __future__ import annotations

import calendar
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src import catalog, ledger

VALID_WINDOWS = frozenset({
    "rolling_hours",
    "rolling_days",
    "calendar_day",
    "calendar_week",
    "calendar_month",
    "interval",
    "lifetime",
})

VALID_ACTIONS = frozenset({"fallback", "block"})

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_BLOCK_KEYS = frozenset({"enabled", "on_exceeded", "fallback_provider", "rules"})
_COMMON_RULE_KEYS = frozenset({"limit_usd", "window", "label", "timezone"})
_WINDOW_RULE_KEYS: dict[str, frozenset[str]] = {
    "rolling_hours": frozenset({"hours"}),
    "rolling_days": frozenset({"days"}),
    "calendar_day": frozenset(),
    "calendar_week": frozenset({"week_start"}),
    "calendar_month": frozenset({"reset_day"}),
    "interval": frozenset({"interval_days", "anchor_date"}),
    "lifetime": frozenset({"since"}),
}


@dataclass(frozen=True)
class RuleEvaluation:
    rule: dict
    window_start: float | None
    resets_at: float | None
    spent_usd: float
    limit_usd: float
    remaining_usd: float
    requests: int
    unpriced_requests: int
    exceeded: bool

    def to_dict(self) -> dict:
        out = {
            "window": self.rule["window"],
            "limit_usd": self.limit_usd,
            "spent_usd": round(self.spent_usd, 6),
            "remaining_usd": round(self.remaining_usd, 6),
            "percent_used": round((self.spent_usd / self.limit_usd) * 100.0, 2) if self.limit_usd > 0 else 0.0,
            "requests": self.requests,
            "unpriced_requests": self.unpriced_requests,
            "exceeded": self.exceeded,
            "window_start": self.window_start,
            "window_start_iso": _format_ts(self.window_start, self.rule.get("timezone")),
            "resets_at": self.resets_at,
            "resets_at_iso": _format_ts(self.resets_at, self.rule.get("timezone")),
        }
        for key in ("label", "hours", "days", "week_start", "reset_day", "interval_days", "anchor_date", "since", "timezone"):
            if key in self.rule:
                out[key] = self.rule[key]
        return out


@dataclass(frozen=True)
class ProviderLimitStatus:
    provider: str
    configured: bool
    enabled: bool = True
    on_exceeded: str = "fallback"
    fallback_provider: str | None = None
    exceeded: bool = False
    blocking_rule: RuleEvaluation | None = None
    rules: tuple[RuleEvaluation, ...] = field(default_factory=tuple)
    error: str | None = None

    def retry_after_seconds(self, now: float | None = None) -> int | None:
        if not self.exceeded or self.blocking_rule is None or self.blocking_rule.resets_at is None:
            return None
        current = time.time() if now is None else now
        delta = int(math.ceil(self.blocking_rule.resets_at - current))
        return max(1, delta)

    def error_message(self) -> str:
        if not self.exceeded or self.blocking_rule is None:
            return f"Provider {self.provider!r} cost limit exceeded"
        r = self.blocking_rule
        window_desc = _describe_window(r.rule)
        label = f" ({r.rule['label']})" if r.rule.get("label") else ""
        reset_note = ""
        if r.resets_at is not None:
            reset_iso = _format_ts(r.resets_at, r.rule.get("timezone"))
            reset_note = f"; resets at {reset_iso}"
        return (
            f"Provider {self.provider!r} exceeded its cost limit{label}: "
            f"${r.spent_usd:.4f} / ${r.limit_usd:.2f} in {window_desc}{reset_note}"
        )

    def to_dict(self) -> dict | None:
        if not self.configured:
            return None
        out: dict = {
            "enabled": self.enabled,
            "on_exceeded": self.on_exceeded,
            "exceeded": self.exceeded,
            "rules": [r.to_dict() for r in self.rules],
        }
        if self.fallback_provider:
            out["fallback_provider"] = self.fallback_provider
        if self.blocking_rule is not None:
            out["blocking_rule"] = self.blocking_rule.to_dict()
        if self.error:
            out["error"] = self.error
        return out


def _describe_window(rule: dict) -> str:
    w = rule["window"]
    if w == "rolling_hours":
        h = rule["hours"]
        return f"rolling {h:g}h window"
    if w == "rolling_days":
        d = rule["days"]
        return f"rolling {d:g}d window"
    if w == "calendar_day":
        return "calendar day"
    if w == "calendar_week":
        return f"calendar week ({rule.get('week_start', 'monday')})"
    if w == "calendar_month":
        day = rule.get("reset_day", 1)
        return "calendar month" if day == 1 else f"monthly cycle (day {day})"
    if w == "interval":
        return f"{rule['interval_days']}-day interval from {rule['anchor_date']}"
    if w == "lifetime":
        return f"lifetime since {rule['since']}" if rule.get("since") else "lifetime"
    return w


def _resolve_tz(tz_name: str | None) -> tzinfo:
    if not tz_name:
        return datetime.now().astimezone().tzinfo or ZoneInfo("UTC")
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown timezone {tz_name!r}") from exc


def _format_ts(ts: float | None, tz_name: str | None = None) -> str | None:
    if ts is None:
        return None
    tz = _resolve_tz(tz_name)
    return datetime.fromtimestamp(ts, tz=tz).isoformat(timespec="seconds")


def _parse_iso_date(value: object, field_name: str) -> date:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO date (YYYY-MM-DD): {value!r}") from exc


def _parse_since_ts(value: object, tz: tzinfo) -> float:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("since must be an ISO date (YYYY-MM-DD) or ISO-8601 datetime string")
    text = value.strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        d = _parse_iso_date(text, "since")
        return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=tz).timestamp()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"since must be a valid ISO date or datetime: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.timestamp()


def _positive_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive number")
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{field_name} must be a positive number")
    return num


def _positive_int(value: object, field_name: str, *, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1")
    if max_value is not None and value > max_value:
        raise ValueError(f"{field_name} must be between 1 and {max_value}")
    return value


def validate_rule(raw: object) -> dict:
    """Validate and normalize one cost-limit rule dict."""
    if not isinstance(raw, dict):
        raise ValueError("each cost_limits rule must be a mapping")
    window = raw.get("window")
    if not isinstance(window, str) or window not in VALID_WINDOWS:
        raise ValueError(f"window must be one of: {', '.join(sorted(VALID_WINDOWS))}")
    allowed = _COMMON_RULE_KEYS | _WINDOW_RULE_KEYS[window]
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown field(s) for {window} rule: {', '.join(sorted(unknown))}")

    limit_usd = round(_positive_number(raw.get("limit_usd"), "limit_usd"), 6)
    normalized: dict = {"window": window, "limit_usd": limit_usd}

    if "label" in raw and raw["label"] is not None:
        if not isinstance(raw["label"], str) or not raw["label"].strip() or len(raw["label"].strip()) > 80:
            raise ValueError("label must be a non-empty string up to 80 characters")
        normalized["label"] = raw["label"].strip()

    tz_name: str | None = None
    if "timezone" in raw and raw["timezone"] is not None:
        if not isinstance(raw["timezone"], str) or not raw["timezone"].strip():
            raise ValueError("timezone must be a non-empty IANA timezone name")
        tz_name = raw["timezone"].strip()
        _resolve_tz(tz_name)
        normalized["timezone"] = tz_name

    if window == "rolling_hours":
        normalized["hours"] = _positive_number(raw.get("hours"), "hours")
    elif window == "rolling_days":
        normalized["days"] = _positive_number(raw.get("days"), "days")
    elif window == "calendar_week":
        week_start = raw.get("week_start", "monday")
        if not isinstance(week_start, str) or week_start.strip().lower() not in _WEEKDAYS:
            raise ValueError(f"week_start must be one of: {', '.join(_WEEKDAYS)}")
        normalized["week_start"] = week_start.strip().lower()
    elif window == "calendar_month":
        reset_day = raw.get("reset_day", 1)
        normalized["reset_day"] = _positive_int(reset_day, "reset_day", max_value=31)
    elif window == "interval":
        normalized["interval_days"] = _positive_int(raw.get("interval_days"), "interval_days")
        anchor = _parse_iso_date(raw.get("anchor_date"), "anchor_date")
        normalized["anchor_date"] = anchor.isoformat()
    elif window == "lifetime":
        if "since" in raw and raw["since"] is not None:
            _parse_since_ts(raw["since"], _resolve_tz(tz_name))
            normalized["since"] = str(raw["since"]).strip()

    return normalized


def validate_provider_cost_limits(provider_id: str, raw: object) -> dict | None:
    """Validate and normalize a provider's ``cost_limits`` block.

    Returns ``None`` when ``raw`` is ``None`` or empty (clears limits).
    Raises ``ValueError`` on invalid config.
    """
    if raw is None or raw == {}:
        return None
    if not isinstance(raw, dict):
        raise ValueError("cost_limits must be a mapping")
    unknown = set(raw) - _BLOCK_KEYS
    if unknown:
        raise ValueError(f"cost_limits has unknown field(s): {', '.join(sorted(unknown))}")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("cost_limits.enabled must be a boolean")

    on_exceeded = raw.get("on_exceeded", "fallback")
    if not isinstance(on_exceeded, str) or on_exceeded not in VALID_ACTIONS:
        raise ValueError(f"cost_limits.on_exceeded must be one of: {', '.join(sorted(VALID_ACTIONS))}")

    fallback_provider: str | None = None
    if raw.get("fallback_provider") is not None:
        fp = raw["fallback_provider"]
        if not isinstance(fp, str) or not fp.strip():
            raise ValueError("cost_limits.fallback_provider must be a non-empty provider id")
        canonical_fp = catalog.canonical_provider(fp)
        if canonical_fp == catalog.canonical_provider(provider_id):
            raise ValueError("cost_limits.fallback_provider cannot be the same provider")
        fallback_provider = canonical_fp

    raw_rules = raw.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("cost_limits.rules must be a non-empty list of rules")
    rules = [validate_rule(item) for item in raw_rules]

    out: dict = {
        "enabled": enabled,
        "on_exceeded": on_exceeded,
        "rules": rules,
    }
    if fallback_provider is not None:
        out["fallback_provider"] = fallback_provider
    return out


def _clamped_month_start(year: int, month: int, reset_day: int, tz: tzinfo) -> datetime:
    last_day = calendar.monthrange(year, month)[1]
    return datetime(year, month, min(reset_day, last_day), 0, 0, 0, tzinfo=tz)


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta
    return divmod(total, 12)[0], divmod(total, 12)[1] + 1


def window_bounds(rule: dict, *, now: float | None = None) -> tuple[float | None, float | None]:
    """Return ``(window_start_ts, resets_at_ts)`` for a validated rule at epoch ``now``."""
    current = time.time() if now is None else float(now)
    window = rule["window"]

    if window == "rolling_hours":
        return current - float(rule["hours"]) * 3600.0, None
    if window == "rolling_days":
        return current - float(rule["days"]) * 86400.0, None

    tz = _resolve_tz(rule.get("timezone"))
    dt_now = datetime.fromtimestamp(current, tz=tz)

    if window == "calendar_day":
        start = datetime(dt_now.year, dt_now.month, dt_now.day, 0, 0, 0, tzinfo=tz)
        next_day = dt_now.date() + timedelta(days=1)
        end = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0, tzinfo=tz)
        return start.timestamp(), end.timestamp()

    if window == "calendar_week":
        start_weekday = _WEEKDAYS[rule.get("week_start", "monday")]
        days_back = (dt_now.weekday() - start_weekday) % 7
        start_date = dt_now.date() - timedelta(days=days_back)
        end_date = start_date + timedelta(days=7)
        start = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=tz)
        end = datetime(end_date.year, end_date.month, end_date.day, 0, 0, 0, tzinfo=tz)
        return start.timestamp(), end.timestamp()

    if window == "calendar_month":
        reset_day = int(rule.get("reset_day", 1))
        this_cycle = _clamped_month_start(dt_now.year, dt_now.month, reset_day, tz)
        if dt_now >= this_cycle:
            ny, nm = _shift_month(dt_now.year, dt_now.month, 1)
            next_cycle = _clamped_month_start(ny, nm, reset_day, tz)
            return this_cycle.timestamp(), next_cycle.timestamp()
        py, pm = _shift_month(dt_now.year, dt_now.month, -1)
        prev_cycle = _clamped_month_start(py, pm, reset_day, tz)
        return prev_cycle.timestamp(), this_cycle.timestamp()

    if window == "interval":
        interval_days = int(rule["interval_days"])
        anchor = date.fromisoformat(rule["anchor_date"])
        today = dt_now.date()
        if today >= anchor:
            periods = (today - anchor).days // interval_days
            start_date = anchor + timedelta(days=periods * interval_days)
        else:
            start_date = anchor
        end_date = start_date + timedelta(days=interval_days)
        start = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=tz)
        end = datetime(end_date.year, end_date.month, end_date.day, 0, 0, 0, tzinfo=tz)
        return start.timestamp(), end.timestamp()

    if window == "lifetime":
        since = rule.get("since")
        return (_parse_since_ts(since, tz) if since else None), None

    raise ValueError(f"unsupported window {window!r}")


def _raw_provider_cost_limits(config: dict, provider: str) -> object:
    canonical = catalog.canonical_provider(provider)
    providers_cfg = config.get("providers") or {}
    if not isinstance(providers_cfg, dict):
        return None
    for key, block in providers_cfg.items():
        if catalog.canonical_provider(key) == canonical and isinstance(block, dict):
            return block.get("cost_limits")
    return None


def evaluate_provider(
    provider: str,
    config: dict,
    *,
    now: float | None = None,
) -> ProviderLimitStatus:
    """Evaluate all configured cost limits for ``provider`` against ``ledger.db``."""
    canonical = catalog.canonical_provider(provider)
    raw = _raw_provider_cost_limits(config, canonical)
    if raw is None or raw == {}:
        return ProviderLimitStatus(provider=canonical, configured=False)

    try:
        normalized = validate_provider_cost_limits(canonical, raw)
    except ValueError as exc:
        # Fail safe? Keep visible in status without crashing unrelated routes.
        return ProviderLimitStatus(
            provider=canonical,
            configured=True,
            enabled=False,
            error=str(exc),
        )
    if normalized is None:
        return ProviderLimitStatus(provider=canonical, configured=False)

    enabled = bool(normalized.get("enabled", True))
    on_exceeded = str(normalized.get("on_exceeded", "fallback"))
    fallback_provider = normalized.get("fallback_provider")
    current = time.time() if now is None else float(now)

    evaluations: list[RuleEvaluation] = []
    blocking: RuleEvaluation | None = None
    for rule in normalized["rules"]:
        start_ts, resets_at = window_bounds(rule, now=current)
        spend = ledger.provider_spend(canonical, since=start_ts)
        spent = float(spend["cost_usd"])
        limit = float(rule["limit_usd"])
        remaining = max(0.0, limit - spent)
        exceeded = enabled and (spent >= limit)
        ev = RuleEvaluation(
            rule=rule,
            window_start=start_ts,
            resets_at=resets_at,
            spent_usd=spent,
            limit_usd=limit,
            remaining_usd=remaining,
            requests=int(spend["requests"]),
            unpriced_requests=int(spend["unpriced_requests"]),
            exceeded=exceeded,
        )
        evaluations.append(ev)
        if exceeded and blocking is None:
            blocking = ev

    return ProviderLimitStatus(
        provider=canonical,
        configured=True,
        enabled=enabled,
        on_exceeded=on_exceeded,
        fallback_provider=fallback_provider,
        exceeded=blocking is not None,
        blocking_rule=blocking,
        rules=tuple(evaluations),
    )


def should_fallback(provider: str, config: dict, *, now: float | None = None) -> tuple[bool, str | None]:
    """Return ``(should_step_over, explicit_fallback_provider)`` for ``provider``."""
    status = evaluate_provider(provider, config, now=now)
    if not status.exceeded or status.on_exceeded != "fallback":
        return False, None
    return True, status.fallback_provider
