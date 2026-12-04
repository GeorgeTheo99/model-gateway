"""Unified cost-limit policies: per-provider, per-source, per-(source, provider), or global.

Configured in ``config.yaml`` under top-level ``cost_limits`` (legacy inline
``providers.<id>.cost_limits`` blocks are also loaded transparently)::

    cost_limits:
      - id: google-monthly
        provider: google
        on_exceeded: fallback           # "fallback" (default when provider is set) | "block"
        fallback_provider: openrouter   # optional; defaults to next ranked provider
        rules:
          - label: 24h cap
            window: rolling_hours
            hours: 24
            limit_usd: 10.0
          - label: Monthly budget
            window: calendar_month      # reset_day: 1..31 (default 1)
            timezone: America/New_York
            limit_usd: 80.0

      - id: dessecker-monthly
        source: dessecker               # consumer name, "admin", "legacy", "anonymous",
        on_exceeded: block              # "credential:<id>", or "peer:<node_id>"
        rules:
          - window: calendar_month
            limit_usd: 25.0

      - id: pi-google-daily
        source: pi
        provider: google
        on_exceeded: fallback
        fallback_provider: openrouter
        rules:
          - window: rolling_hours
            hours: 24
            limit_usd: 5.0

Supported windows:
  - ``rolling_hours``  (``hours`` > 0): sliding window ``[now - hours*3600, now]``
  - ``rolling_days``   (``days`` > 0): sliding window ``[now - days*86400, now]``
  - ``calendar_day``   (optional ``timezone``): since midnight today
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
import re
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

_LOCAL_FREE_PROVIDERS = frozenset({"omlx", "media"})
_POLICY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
_SOURCE_RE = re.compile(r"^(?:credential:|peer:)?[a-z0-9][a-z0-9_-]{0,63}$")

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_POLICY_KEYS = frozenset({"id", "enabled", "provider", "source", "on_exceeded", "fallback_provider", "rules"})
_LEGACY_PROVIDER_KEYS = frozenset({"enabled", "on_exceeded", "fallback_provider", "rules"})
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
class CallerScope:
    """Who sent a request, used to match per-source cost-limit policies."""

    source: str | None = None
    credential: str | None = None

    def matches(self, policy_source: str | None) -> bool:
        if policy_source is None:
            return True
        if policy_source.startswith("credential:"):
            return self.credential == policy_source.removeprefix("credential:")
        return self.source == policy_source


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
class PolicyEvaluation:
    policy_id: str
    provider: str | None = None
    source: str | None = None
    enabled: bool = True
    on_exceeded: str = "block"
    fallback_provider: str | None = None
    exceeded: bool = False
    blocking_rule: RuleEvaluation | None = None
    rules: tuple[RuleEvaluation, ...] = field(default_factory=tuple)
    error: str | None = None

    @property
    def specificity(self) -> int:
        return (2 if self.source else 0) + (1 if self.provider else 0)

    def retry_after_seconds(self, now: float | None = None) -> int | None:
        if not self.exceeded or self.blocking_rule is None or self.blocking_rule.resets_at is None:
            return None
        current = time.time() if now is None else now
        delta = int(math.ceil(self.blocking_rule.resets_at - current))
        return max(1, delta)

    def scope_label(self) -> str:
        parts = []
        if self.source:
            parts.append(f"source {self.source!r}")
        if self.provider:
            parts.append(f"provider {self.provider!r}")
        return " on ".join(parts) if parts else "global"

    def error_message(self) -> str:
        if not self.exceeded or self.blocking_rule is None:
            return f"Cost limit {self.policy_id!r} ({self.scope_label()}) exceeded"
        r = self.blocking_rule
        window_desc = _describe_window(r.rule)
        label = f" ({r.rule['label']})" if r.rule.get("label") else ""
        reset_note = ""
        if r.resets_at is not None:
            reset_iso = _format_ts(r.resets_at, r.rule.get("timezone"))
            reset_note = f"; resets at {reset_iso}"
        return (
            f"Cost limit {self.policy_id!r} for {self.scope_label()} exceeded{label}: "
            f"${r.spent_usd:.4f} / ${r.limit_usd:.2f} in {window_desc}{reset_note}"
        )

    def to_dict(self) -> dict:
        out: dict = {
            "id": self.policy_id,
            "enabled": self.enabled,
            "provider": self.provider,
            "source": self.source,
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


@dataclass(frozen=True)
class ProviderDecision:
    """Combined decision across all policies matching one (provider, caller) pair."""

    exceeded: bool = False
    action: str | None = None  # "block" | "fallback" | None
    fallback_provider: str | None = None
    blocking_policy: PolicyEvaluation | None = None
    policies: tuple[PolicyEvaluation, ...] = field(default_factory=tuple)


def _describe_window(rule: dict) -> str:
    w = rule["window"]
    if w == "rolling_hours":
        return f"rolling {rule['hours']:g}h window"
    if w == "rolling_days":
        return f"rolling {rule['days']:g}d window"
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


def validate_policy_id(policy_id: object) -> str:
    if not isinstance(policy_id, str) or not _POLICY_ID_RE.fullmatch(policy_id.strip().lower()):
        raise ValueError("policy id must be 1-64 lowercase letters, digits, '.', '_', ':' or '-'")
    return policy_id.strip().lower()


def validate_source(source: object) -> str | None:
    if source is None:
        return None
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string (consumer id, 'admin', 'legacy', 'credential:<id>', or 'peer:<node>')")
    normalized = source.strip().lower()
    if not _SOURCE_RE.fullmatch(normalized):
        raise ValueError(f"invalid source {source!r}")
    return normalized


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


def validate_policy(raw: object, *, policy_id: str | None = None) -> dict:
    """Validate and normalize one unified cost-limit policy."""
    if not isinstance(raw, dict):
        raise ValueError("cost-limit policy must be a mapping")
    unknown = set(raw) - _POLICY_KEYS
    if unknown:
        raise ValueError(f"cost-limit policy has unknown field(s): {', '.join(sorted(unknown))}")

    pid = validate_policy_id(policy_id if policy_id is not None else raw.get("id"))
    if policy_id is not None and raw.get("id") is not None and validate_policy_id(raw.get("id")) != pid:
        raise ValueError("body id must match path policy_id")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")

    provider: str | None = None
    if raw.get("provider") is not None:
        if not isinstance(raw["provider"], str) or not raw["provider"].strip():
            raise ValueError("provider must be a non-empty provider id")
        provider = catalog.canonical_provider(raw["provider"])

    source = validate_source(raw.get("source"))

    default_action = "fallback" if provider is not None else "block"
    on_exceeded = raw.get("on_exceeded", default_action)
    if not isinstance(on_exceeded, str) or on_exceeded not in VALID_ACTIONS:
        raise ValueError(f"on_exceeded must be one of: {', '.join(sorted(VALID_ACTIONS))}")
    if on_exceeded == "fallback" and provider is None:
        raise ValueError("on_exceeded='fallback' requires a provider scope (omit provider only with on_exceeded='block')")

    fallback_provider: str | None = None
    if raw.get("fallback_provider") is not None:
        if provider is None:
            raise ValueError("fallback_provider requires a provider scope")
        fp = raw["fallback_provider"]
        if not isinstance(fp, str) or not fp.strip():
            raise ValueError("fallback_provider must be a non-empty provider id")
        canonical_fp = catalog.canonical_provider(fp)
        if canonical_fp == provider:
            raise ValueError("fallback_provider cannot be the same provider")
        fallback_provider = canonical_fp

    raw_rules = raw.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("rules must be a non-empty list of rules")
    rules = [validate_rule(item) for item in raw_rules]

    out: dict = {
        "id": pid,
        "enabled": enabled,
        "on_exceeded": on_exceeded,
        "rules": rules,
    }
    if provider is not None:
        out["provider"] = provider
    if source is not None:
        out["source"] = source
    if fallback_provider is not None:
        out["fallback_provider"] = fallback_provider
    return out


def validate_provider_cost_limits(provider_id: str, raw: object) -> dict | None:
    """Validate a legacy inline ``providers.<id>.cost_limits`` block."""
    if raw is None or raw == {}:
        return None
    if not isinstance(raw, dict):
        raise ValueError("cost_limits must be a mapping")
    unknown = set(raw) - _LEGACY_PROVIDER_KEYS
    if unknown:
        raise ValueError(f"cost_limits has unknown field(s): {', '.join(sorted(unknown))}")
    canonical = catalog.canonical_provider(provider_id)
    normalized = validate_policy({**raw, "provider": canonical}, policy_id=f"provider:{canonical}")
    out = {
        "enabled": normalized["enabled"],
        "on_exceeded": normalized["on_exceeded"],
        "rules": normalized["rules"],
    }
    if "fallback_provider" in normalized:
        out["fallback_provider"] = normalized["fallback_provider"]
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


def _raw_policies(config: dict) -> list[tuple[str | None, object]]:
    """Collect top-level ``cost_limits:`` entries plus any legacy inline ``providers.<id>.cost_limits``."""
    found: list[tuple[str | None, object]] = []
    top = config.get("cost_limits")
    if isinstance(top, list):
        for item in top:
            found.append((None, item))
    elif isinstance(top, dict):
        for pid, item in top.items():
            found.append((str(pid), item))

    providers_cfg = config.get("providers") or {}
    if isinstance(providers_cfg, dict):
        for key, block in providers_cfg.items():
            if not isinstance(block, dict):
                continue
            inline = block.get("cost_limits")
            if inline is None or inline == {}:
                continue
            canonical = catalog.canonical_provider(key)
            if isinstance(inline, dict):
                found.append((f"provider:{canonical}", {**inline, "provider": canonical}))
            else:
                found.append((f"provider:{canonical}", inline))
    return found


def evaluate_policy(raw: object, *, policy_id: str | None = None, now: float | None = None) -> PolicyEvaluation:
    """Validate and evaluate a single policy against ``ledger.db``."""
    try:
        normalized = validate_policy(raw, policy_id=policy_id)
    except ValueError as exc:
        fallback_id = str(policy_id or (raw.get("id") if isinstance(raw, dict) else None) or "invalid")
        return PolicyEvaluation(policy_id=fallback_id, enabled=False, error=str(exc))

    enabled = bool(normalized["enabled"])
    provider = normalized.get("provider")
    source = normalized.get("source")
    source_filter = None
    cred_filter = None
    if source is not None:
        if source.startswith("credential:"):
            cred_filter = source.removeprefix("credential:")
        else:
            source_filter = source

    current = time.time() if now is None else float(now)
    evaluations: list[RuleEvaluation] = []
    blocking: RuleEvaluation | None = None
    for rule in normalized["rules"]:
        start_ts, resets_at = window_bounds(rule, now=current)
        spend_row = ledger.spend(
            provider=provider,
            source=source_filter,
            credential=cred_filter,
            since=start_ts,
        )
        spent = float(spend_row["cost_usd"])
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
            requests=int(spend_row["requests"]),
            unpriced_requests=int(spend_row["unpriced_requests"]),
            exceeded=exceeded,
        )
        evaluations.append(ev)
        if exceeded and blocking is None:
            blocking = ev

    return PolicyEvaluation(
        policy_id=normalized["id"],
        provider=provider,
        source=source,
        enabled=enabled,
        on_exceeded=normalized["on_exceeded"],
        fallback_provider=normalized.get("fallback_provider"),
        exceeded=blocking is not None,
        blocking_rule=blocking,
        rules=tuple(evaluations),
    )


def evaluate_all(
    config: dict,
    *,
    provider: str | None = None,
    source: str | None = None,
    now: float | None = None,
) -> list[PolicyEvaluation]:
    """Evaluate all configured cost-limit policies, optionally filtered by provider/source."""
    raw_items = _raw_policies(config)
    if not raw_items:
        return []
    canon_provider = catalog.canonical_provider(provider) if provider is not None else None
    norm_source = source.strip().lower() if isinstance(source, str) and source.strip() else None
    results: list[PolicyEvaluation] = []
    for pid, raw in raw_items:
        ev = evaluate_policy(raw, policy_id=pid, now=now)
        if canon_provider is not None and ev.provider != canon_provider:
            continue
        if norm_source is not None and ev.source != norm_source:
            continue
        results.append(ev)
    return results


def evaluate_for_routing(
    provider: str,
    config: dict,
    *,
    caller: CallerScope | None = None,
    now: float | None = None,
) -> ProviderDecision:
    """Evaluate all provider-scoped policies matching ``(provider, caller)`` for route selection.

    More specific policies (``(source, provider)`` before ``(all-sources, provider)``) supply
    their ``fallback_provider`` first; any exceeded ``block`` policy overrides ``fallback``.
    """
    raw_items = _raw_policies(config)
    if not raw_items:
        return ProviderDecision()
    canonical = catalog.canonical_provider(provider)
    scope = caller or CallerScope()

    matched: list[PolicyEvaluation] = []
    for pid, raw in raw_items:
        if not isinstance(raw, dict):
            continue
        raw_prov = raw.get("provider")
        if raw_prov is None or catalog.canonical_provider(str(raw_prov)) != canonical:
            continue
        raw_src = raw.get("source")
        if raw_src is not None and not scope.matches(str(raw_src).strip().lower()):
            continue
        ev = evaluate_policy(raw, policy_id=pid, now=now)
        if ev.error is None:
            matched.append(ev)

    exceeded = [ev for ev in matched if ev.exceeded]
    if not exceeded:
        return ProviderDecision(exceeded=False, policies=tuple(matched))

    # Most specific first (source+provider before provider-only); block wins over fallback.
    exceeded.sort(key=lambda ev: ev.specificity, reverse=True)
    blockers = [ev for ev in exceeded if ev.on_exceeded == "block"]
    if blockers:
        return ProviderDecision(
            exceeded=True,
            action="block",
            blocking_policy=blockers[0],
            policies=tuple(matched),
        )
    fallback_target = next((ev.fallback_provider for ev in exceeded if ev.fallback_provider), None)
    return ProviderDecision(
        exceeded=True,
        action="fallback",
        fallback_provider=fallback_target,
        blocking_policy=exceeded[0],
        policies=tuple(matched),
    )


def evaluate_for_execution(
    provider: str,
    config: dict,
    *,
    caller: CallerScope | None = None,
    now: float | None = None,
) -> PolicyEvaluation | None:
    """Return the blocking PolicyEvaluation for a request targeting ``provider`` from ``caller``, or None.

    Checks provider-scoped policies (matching ``provider`` + ``caller``) AND provider-less policies
    (source-only and global caps, which apply to cloud/metered providers and never block free local
    ``omlx``/``media`` routes).
    """
    raw_items = _raw_policies(config)
    if not raw_items:
        return None
    canonical = catalog.canonical_provider(provider)
    scope = caller or CallerScope()
    is_local_free = canonical in _LOCAL_FREE_PROVIDERS

    exceeded: list[PolicyEvaluation] = []
    for pid, raw in raw_items:
        if not isinstance(raw, dict):
            continue
        raw_prov = raw.get("provider")
        if raw_prov is not None:
            if catalog.canonical_provider(str(raw_prov)) != canonical:
                continue
        elif is_local_free:
            continue
        raw_src = raw.get("source")
        if raw_src is not None and not scope.matches(str(raw_src).strip().lower()):
            continue
        ev = evaluate_policy(raw, policy_id=pid, now=now)
        if ev.exceeded:
            exceeded.append(ev)

    if not exceeded:
        return None
    # Prefer most specific exceeded policy (and block over fallback) for the error message.
    exceeded.sort(key=lambda ev: (ev.on_exceeded == "block", ev.specificity), reverse=True)
    return exceeded[0]


def provider_summary(provider: str, config: dict, *, now: float | None = None) -> list[dict] | None:
    """Evaluated policies scoped to ``provider`` for ``GET /admin/api/providers``, or None when none exist."""
    policies = evaluate_all(config, provider=provider, now=now)
    return [p.to_dict() for p in policies] if policies else None
