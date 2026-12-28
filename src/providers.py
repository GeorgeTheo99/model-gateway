"""Provider registry — resolve model name to endpoint + credentials."""

import asyncio
import base64
import copy
import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import yaml

from src import catalog, chatgpt_auth, cost_limits, databricks_models, shipped
from src.config_lock import config_write_lock
from src.secret_files import read_api_key_file

log = logging.getLogger("model-gateway")

_registry_lock = threading.RLock()


def _registry_locked(function):
    """Keep readers from observing a candidate registry before validation."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _registry_lock:
            return function(*args, **kwargs)
    return wrapped


@contextmanager
def registry_transaction():
    """Serialize registry replacement with all registry-backed readers."""
    with _registry_lock:
        yield


# model-info.json is the machine-local model catalog. Allow the live path to be
# supplied by the launcher/deploy; fall back to the checkout-local Git-ignored
# catalog for portable installs, tests, and local development.
_DEFAULT_MODEL_INFO = Path(__file__).resolve().parents[1] / "model-info.json"
MODEL_INFO_PATH = Path(
    os.environ.get("MODEL_GATEWAY_MODEL_INFO") or str(_DEFAULT_MODEL_INFO)
).resolve()
# Optional machine-local mirror for durable model edits. When set, admin and
# onboarding writes update it in addition to MODEL_INFO_PATH. Deploy tooling may
# use separate live/mirror paths; portable installs normally use one file.
_DEFAULT_MODEL_INFO_SOURCE = Path.home() / "local_code" / "model-gateway" / "model-info.json"
MODEL_INFO_SOURCE_PATH = (
    Path(
        os.environ.get("MODEL_GATEWAY_MODEL_INFO_SOURCE")
        or str(_DEFAULT_MODEL_INFO_SOURCE)
    ).resolve()
    if os.environ.get("MODEL_GATEWAY_MODEL_INFO_SOURCE")
    or _DEFAULT_MODEL_INFO_SOURCE.exists()
    else None
)
CONFIG_PATH = Path(
    os.environ.get("MODEL_GATEWAY_CONFIG")
    or Path(__file__).resolve().parents[1] / "config" / "config.yaml"
).resolve()

_DEFAULT_OMLX_BASE_URL = os.environ.get("MODEL_GATEWAY_OMLX_BASE_URL", "http://localhost:9110/v1")
_DEFAULT_OMLX_API_KEY = os.environ.get("MODEL_GATEWAY_OMLX_API_KEY", "omlx")
_DEFAULT_MEDIA_BASE_URL = os.environ.get("MODEL_GATEWAY_MEDIA_BASE_URL", "http://127.0.0.1:9112/v1")


@dataclass
class ProviderInfo:
    provider: str
    base_url: str
    api_key: str
    provider_model_id: str
    protocol: str = "openai"  # "openai" (Chat Completions) or "anthropic" (Messages API)
    # Path appended to base_url for chat/messages requests. None => server default
    # ("/chat/completions" or "/messages"). "" => base_url is already a complete
    # invocation URL (e.g. endpoint_style: invocations providers).
    endpoint_suffix: str | None = None
    # Gateway request style for this model: "" (default: protocol-native
    # chat/messages), or "open_responses" for Responses-only models. Providers
    # with path_prefixes use the responses prefix (or openai prefix); legacy
    # workspace providers use /serving-endpoints/open-responses.
    api_style: str = ""
    # Provider quirk flags from config (e.g. "no_stream_options",
    # "no_reasoning_params"). Generic mechanism; which providers need which
    # quirks is runtime config, not code.
    quirks: frozenset = frozenset()
    context: int = 0
    max_output_tokens: int = 0
    thinking: str = ""  # "", "optional", or "always"
    # None preserves compatibility for callers constructing ProviderInfo from
    # old entries; catalog-loaded models always carry a validated explicit tuple.
    thinking_levels: tuple[str, ...] | None = None
    thinking_format: str = ""  # optional explicit gateway normalization format
    system_instruction: str = ""
    vision: bool = False  # authoritative: True if the model can natively handle image inputs
    pricing: dict = None  # $/Mtok: input, output, cache_read?, cache_write?, cache_write_1h?, reasoning?
    modality: str = "chat"  # one of catalog.MODALITIES (docs/adr/0004-local-image-and-video-generation.md)
    video_input: str = ""  # video_url (Chat) or video_read (Responses, client execution)


_config: dict | None = None
_models: dict[str, dict] | None = None
_retired: dict[str, str | None] = {}  # retired name -> replacement, loaded with _models
# The models last loaded successfully, served when a lazy reload fails (ADR 0002 R7).
_last_good: tuple[dict[str, dict], dict[str, str | None]] | None = None
_load_error: str | None = None

# OAuth token auto-refresh via an external CLI token cache (opt-in per provider
# with `auth_refresh:` in config.yaml). See refresh_oauth_token().
_AUTH_REFRESH_MIN_INTERVAL = 60.0  # seconds between CLI refresh attempts per provider
_AUTH_LOGIN_MIN_INTERVAL = 300.0  # seconds between browser SSO attempts per provider
_AUTH_LOGIN_TIMEOUT = 300.0  # seconds to wait for the browser SSO callback


async def _communicate_or_kill(proc, timeout: float) -> tuple[bytes, bytes]:
    """communicate() with a deadline that also ends the child process.

    asyncio.wait_for only cancels the wait: an abandoned ``databricks auth login``
    keeps running and holds its OAuth callback port (127.0.0.1:8020-8024), so
    later sign-ins fail with "no local port was available". Kill and reap it.
    """
    try:
        return await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        raise
_token_refresh_locks: dict[str, "asyncio.Lock"] = {}
_last_token_refresh_attempt: dict[str, float] = {}
_last_auth_login_attempt: dict[str, float] = {}

# Provider synonym table lives in ``src.catalog`` (the single source shared with
# the downstream catalog generator). ``tests/test_catalog.py`` guards drift.


def _canonical_provider(provider: str | None) -> str:
    return catalog.canonical_provider(provider)


def _find_provider_location(config: dict, provider: str) -> tuple[str, str, dict] | None:
    """Return (section, config_key, entry), matching canonical synonyms."""
    for section in ("providers", "workspaces"):
        entries = config.get(section, {}) or {}
        if not isinstance(entries, dict):
            continue
        direct = entries.get(provider)
        if direct:
            return section, provider, direct
        for key, value in entries.items():
            if _canonical_provider(key) == provider:
                return section, key, value or {}
    return None


def _find_provider_entry(config: dict, provider: str) -> tuple[str, dict] | None:
    """Return (config_key, entry) for a provider, matching canonical synonyms."""
    found = _find_provider_location(config, provider)
    return (found[1], found[2]) if found else None


def _pools(config: dict) -> dict[str, list[str]]:
    """Ordered workspace-failover pools: pool name -> [provider names]."""
    raw = config.get("pools") or {}
    if not isinstance(raw, dict):
        return {}
    pools: dict[str, list[str]] = {}
    for name, members in raw.items():
        if isinstance(members, str):
            members = [members]
        if isinstance(members, list):
            cleaned = [str(m).strip() for m in members if str(m).strip()]
            if cleaned:
                pools[str(name)] = cleaned
    return pools


def _pool_members(entry: dict, config: dict) -> list[str]:
    """Ordered candidate providers for a model entry.

    A ``pool:`` reference expands to the pool's member list; a plain
    ``provider:`` is a single-member pool. Unknown pool names fall back to the
    entry's provider so a config typo degrades to current behavior.
    """
    pool_name = entry.get("pool")
    if pool_name == databricks_models.AUTO_POOL:
        # Every Databricks workspace that serves the model (docs/adr/0006-databricks-directory.md).
        found = [workspace for workspace, _ in databricks_models.members(entry, config)]
        return found or [_canonical_provider(entry.get("provider") or databricks_models.PROVIDER)]
    if pool_name:
        members = _pools(config).get(str(pool_name))
        if members:
            return [_canonical_provider(m) for m in members]
        log.warning("Model %r references unknown pool %r", entry.get("name"), pool_name)
    return [_canonical_provider(entry.get("provider", "local"))]


def _resolve_provider_config(config: dict, provider: str) -> dict:
    found = _find_provider_entry(config, provider)
    return found[1] if found else {}


def _provider_defaults(provider: str) -> dict:
    """Built-in provider defaults for local backends managed on this machine."""
    if provider == "omlx":
        return {
            "base_url": _DEFAULT_OMLX_BASE_URL,
            "api_key": _DEFAULT_OMLX_API_KEY,
            "protocol": "openai",
        }
    if provider == "media":
        # media-gen on this Mac. Its key comes from config (api_key_file) or the provider env vars.
        return {"base_url": _DEFAULT_MEDIA_BASE_URL, "protocol": "openai"}
    if provider == chatgpt_auth.PROVIDER:
        # The owner's ChatGPT plan (src/chatgpt_auth.py): its key is the signed-in access token.
        return {"base_url": chatgpt_auth.RESOURCE, "protocol": "openai", "auth": "chatgpt"}
    return {}


def _provider_env_prefix(provider: str) -> str:
    normalized = "".join(ch if ch.isalnum() else "_" for ch in provider.upper())
    return f"MODEL_GATEWAY_PROVIDER_{normalized}"


def _env_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return None


def _provider_env_config(provider: str) -> dict:
    """Provider config from environment variables.

    Generic shape:
      MODEL_GATEWAY_PROVIDER_<PROVIDER>_{BASE_URL,API_KEY,PROTOCOL,ENABLED}

    Databricks additionally accepts the standard workspace env vars:
      DATABRICKS_HOST + DATABRICKS_TOKEN, or DATABRICKS_SERVING_BASE_URL.
    """
    prefix = _provider_env_prefix(provider)
    env_config: dict = {}
    base_url = os.environ.get(f"{prefix}_BASE_URL")
    api_key = os.environ.get(f"{prefix}_API_KEY")
    protocol = os.environ.get(f"{prefix}_PROTOCOL")
    enabled = _env_bool(os.environ.get(f"{prefix}_ENABLED"))

    if provider == "databricks":
        db_base_url = os.environ.get("DATABRICKS_SERVING_BASE_URL")
        db_host = os.environ.get("DATABRICKS_HOST")
        db_token = os.environ.get("DATABRICKS_TOKEN")
        if not base_url:
            if db_base_url:
                base_url = db_base_url
            elif db_host:
                base_url = f"{db_host.rstrip('/')}/serving-endpoints"
        if not api_key and db_token:
            api_key = db_token
        if enabled is None and (base_url or api_key):
            enabled = True
        protocol = protocol or "openai"

    if base_url is not None:
        env_config["base_url"] = base_url
    if api_key is not None:
        env_config["api_key"] = api_key
    if protocol is not None:
        env_config["protocol"] = protocol
    if enabled is not None:
        env_config["enabled"] = enabled
    return env_config


def _effective_provider_config(config: dict, provider: str) -> dict:
    """Provider config with defaults + config.yaml + env overrides.

    ``api_key_file`` keeps long-lived secrets out of YAML. Relative paths are
    resolved beside config.yaml; an explicit environment API key still wins.
    """
    effective = _provider_defaults(provider)
    effective.update(_resolve_provider_config(config, provider))
    effective.update(_provider_env_config(provider))
    if provider == chatgpt_auth.PROVIDER:
        # Only a ChatGPT sign-in authorizes this provider, never a configured key.
        effective.update(_provider_defaults(provider))
        effective["api_key"] = chatgpt_auth.access_token()
        return effective
    if not effective.get("api_key") and effective.get("api_key_file"):
        try:
            effective["api_key"] = read_api_key_file(effective["api_key_file"], CONFIG_PATH)
        except OSError as exc:
            log.warning("Provider %r api_key_file is unusable: %s", provider, exc)
            effective["api_key"] = ""
    return effective


@_registry_locked
def _load_config() -> dict:
    global _config
    if _config is not None:
        return _config
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            _config = yaml.safe_load(f) or {}
    else:
        _config = {}
    return _config


def _entry_routable_ids(entry: dict) -> list[str]:
    """Return every gateway-facing identifier for a catalog entry."""
    return catalog.entry_routable_ids(entry)


@_registry_locked
def _load_models(*, strict: bool = False) -> dict[str, dict]:
    """Load routable models from model-info.json (keyed by name/alias/id).

    The catalog + config.yaml ``models:`` overlay merge lives in
    :func:`src.catalog.load_catalog_entries` and is shared with the downstream
    catalog generator so the router and the generator can never drift.

    A failed load keeps serving the last good registry and records the error
    (:func:`catalog_status`), unless ``strict`` validation asked for the error.
    """
    global _models, _retired, _last_good, _load_error
    if _models is not None:
        return _models
    try:
        _build_models()
    except Exception as exc:
        # Only the catalog falls back. A config that does not parse still fails, and a
        # parsed one is kept, so credential and provider changes are never reverted.
        if strict or _last_good is None or _config is None:
            raise
        _models, _retired = _last_good
        _load_error = str(exc)
        log.error("model catalog failed to load; serving the last good catalog: %s", exc)
        return _models
    _last_good, _load_error = (_models, _retired), None
    return _models


def _build_models() -> None:
    global _models, _retired
    config = _load_config()
    overlay = config.get("models", [])
    if not isinstance(overlay, list):
        raise ValueError("config models overlay must be a list")
    layer = shipped.layer(config)
    entries = catalog.load_catalog_entries(
        MODEL_INFO_PATH,
        overlay=overlay,
        shipped=layer.entries,
        shipped_names=layer.names,
        excluded=layer.hidden | frozenset(layer.retired),
        require_nonempty=True,
    )
    loaded: dict[str, dict] = {}
    for entry in entries:
        for model_id in _entry_routable_ids(entry):
            loaded[model_id] = entry

    _models = loaded
    _retired = dict(layer.retired)
    log.info("Loaded %d routable model keys (shipped + catalog + config overlay)", len(_models))


@_registry_locked
def catalog_status() -> dict:
    """Owner-facing catalog state: load error, overrides to review or reconcile, retirements.

    Never raises: admin status must stay available to recover a broken config.
    """
    try:
        entries = {id(v): v for v in _load_models().values()}.values()
    except Exception as exc:  # noqa: BLE001
        return {"load_error": str(exc), "review": [], "stale_overrides": {}, "override_errors": {}, "retired": {},
                "displaced": {}, "retired_owner_rows": [], "packs": {}}
    origins = {entry["name"]: entry.get("origin") or {} for entry in entries}
    return {
        "load_error": _load_error,
        "review": sorted(name for name, origin in origins.items() if origin.get("review")),
        "stale_overrides": {name: origin["stale_overrides"] for name, origin in origins.items()
                            if origin.get("stale_overrides")},
        "override_errors": {name: origin["override_error"] for name, origin in origins.items()
                            if origin.get("override_error")},
        # Shipped or pack models that gave way to a model using one of their identifiers.
        "displaced": {name: origin["displaced"] for name, origin in origins.items() if origin.get("displaced")},
        "retired": dict(_retired),
        # The owner's own rows under a name a release retired: they keep working.
        "retired_owner_rows": sorted(name for name, origin in origins.items()
                                     if name in _retired and origin.get("layer") == "owner"),
        "packs": _pack_summary(),
    }


def _pack_summary() -> dict:
    from src import packs

    try:
        registered = packs.load()
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}
    return {
        namespace: {
            "source_revision": pack.get("source_revision"),
            "models": [model.get("name") for model in pack.get("models") or []],
            "unmet_requires": [name for name in pack.get("requires") or [] if resolve(name) is None],
        }
        for namespace, pack in registered.items()
    }


@_registry_locked
def routable_ids(name: str) -> list[str]:
    """Return every identifier that routes to the named model.

    Used by per-model stats to match ledger rows regardless of which alias or
    upstream id the caller sent. Includes name, alias, provider_model_id,
    omlx_id, and any alternate_ids, with empties/duplicates removed.
    """
    entry = _load_models().get(name)
    if not entry:
        return [name] if name else []
    return sorted(_entry_routable_ids(entry))


@_registry_locked
def provider_quirks(provider: str) -> frozenset:
    """Return the quirk set for a provider from live runtime config.

    Used by header construction and other call sites that only have the
    provider name (no resolved ProviderInfo).
    """
    config = _load_config()
    provider_config = _effective_provider_config(config, _canonical_provider(provider))
    quirks_raw = provider_config.get("quirks") or []
    if isinstance(quirks_raw, str):
        quirks_raw = [q.strip() for q in quirks_raw.split(",") if q.strip()]
    return frozenset(quirks_raw)


@_registry_locked
def auth_config() -> dict:
    """Return the live ``auth`` section from config.yaml.

    Re-reads after :func:`reload` resets the cached config. Used by
    :mod:`src.auth` so admin/client keys can live in the gitignored
    config.yaml instead of the launchd plist environment.
    """
    config = _load_config()
    if not isinstance(config, dict):
        raise ValueError("config root must be an object")
    if "auth" not in config or config["auth"] is None:
        return {}
    if not isinstance(config["auth"], dict):
        raise ValueError("auth configuration must be an object")
    return config["auth"]


@_registry_locked
def model_overrides() -> dict:
    """Return the live ``model_overrides`` section from config.yaml.

    Runtime state for models (currently just ``enabled``) lives here, not in
    model-info.json, so admin enable/disable toggles do not rewrite the catalog.
    Keys are model names; values are
    dicts with ``enabled: bool``. Missing entry = enabled (default true).

    Example config.yaml::

        model_overrides:
          gemini-3-flash:
            enabled: false
    """
    return _load_config().get("model_overrides") or {}


def _is_model_enabled(name: str | None) -> bool:
    """Check the runtime enabled override for a model. Default True."""
    if not name:
        return True
    overrides = model_overrides()
    entry = overrides.get(name)
    if isinstance(entry, dict):
        return bool(entry.get("enabled", True))
    return True


@_registry_locked
def snapshot_registry() -> tuple:
    """Validate and capture the loaded registry so a rejected admin reload can roll back.

    The snapshot includes the last good models, so a candidate rejected after
    loading can never become what a later failed reload serves.
    """
    models = _load_models(strict=True)
    return _load_config(), models, _retired, _last_good, _load_error


@_registry_locked
def restore_registry(snapshot: tuple) -> None:
    """Restore a snapshot returned by :func:`snapshot_registry`."""
    global _config, _models, _retired, _last_good, _load_error
    _config, _models, _retired, _last_good, _load_error = snapshot


@_registry_locked
def reload():
    """Force reload of config and models (e.g. after config change)."""
    global _config, _models, _retired
    _config = None
    _models = None
    _retired = {}
    _provider_exhausted_until.clear()


# When a prepaid provider (e.g. Google AI Studio Prepay) runs out of credits, bare model names
# step over to the next provider in the owner's ranking for a while; the provider's own pinned
# route names (``*-google``) still reach it directly.
PROVIDER_CREDIT_BACKOFF_SECONDS = 60 * 60
_provider_exhausted_until: dict[str, float] = {}

_GOOGLE_CREDIT_MARKERS = (
    "prepayment credits are depleted",
    "prepayment credit",
    "prepaid credit",
    "credits are depleted",
    "credits depleted",
    "insufficient credit",
    "out of credit",
    "check your plan and billing",
    "billing account",
)


def is_google_credits_exhausted(status_code: int, body_text: str = "") -> bool:
    """Whether a Google Gemini API error means prepaid/billing credits are exhausted
    (distinct from a transient per-minute rate limit)."""
    if status_code == 402:
        return True
    if status_code not in (403, 429):
        return False
    lowered = (body_text or "").lower()
    return any(marker in lowered for marker in _GOOGLE_CREDIT_MARKERS)


def note_provider_credits_exhausted(
    provider: str, *, now: float | None = None, duration: float | None = None,
) -> None:
    key = _canonical_provider(provider)
    backoff = PROVIDER_CREDIT_BACKOFF_SECONDS if duration is None else duration
    _provider_exhausted_until[key] = (time.time() if now is None else now) + backoff


def provider_credits_exhausted(provider: str, *, now: float | None = None) -> bool:
    key = _canonical_provider(provider)
    until = _provider_exhausted_until.get(key, 0.0)
    return (time.time() if now is None else now) < until


def provider_credits_exhausted_until(provider: str, *, now: float | None = None) -> float | None:
    """Epoch timestamp when ``provider``'s credit-exhaustion backoff expires, or None."""
    key = _canonical_provider(provider)
    until = _provider_exhausted_until.get(key, 0.0)
    return until if (time.time() if now is None else now) < until else None


def clear_provider_credits_exhausted(provider: str | None = None) -> None:
    if provider is None:
        _provider_exhausted_until.clear()
    else:
        _provider_exhausted_until.pop(_canonical_provider(provider), None)


chatgpt_auth.on_change(reload)


def _databricks_cli() -> str:
    """Path to the databricks CLI (launchd PATH may not include homebrew)."""
    from shutil import which
    return which("databricks") or "/opt/homebrew/bin/databricks"


def _jwt_expiry_epoch(token: str) -> float | None:
    """Return JWT ``exp`` as epoch seconds, or None when the token is opaque."""
    parts = token.split(".")
    if len(parts) < 2:
        return None
    payload = parts[1]
    payload += "=" * (-len(payload) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload.encode())
        exp = json.loads(decoded).get("exp")
    except Exception:
        return None
    if isinstance(exp, (int, float)):
        return float(exp)
    return None


def _replace_provider_api_key_line(
    lines: list[str], section: str, config_key: str, token: str,
) -> bool:
    """Replace only a direct ``api_key`` child of the selected provider block."""
    section_re = re.compile(rf"^([ \t]*){re.escape(section)}:[ \t]*(?:#.*)?$")
    key_re = re.compile(rf"^([ \t]*){re.escape(config_key)}:[ \t]*(?:#.*)?$")
    section_matches = []
    for index, line in enumerate(lines):
        match = section_re.match(line.rstrip("\n"))
        if match and not match.group(1):
            section_matches.append(index)
    if len(section_matches) != 1:
        return False
    section_start = section_matches[0]
    section_indent = 0

    provider_start = None
    provider_indent = None
    direct_indent = None
    for index in range(section_start + 1, len(lines)):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(lines[index]) - len(lines[index].lstrip(" \t"))
        if indent <= section_indent:
            break
        if direct_indent is None:
            direct_indent = indent
        if indent == direct_indent and key_re.match(lines[index].rstrip("\n")):
            provider_start = index
            provider_indent = indent
            break
    if provider_start is None or provider_indent is None:
        return False

    api_key_re = re.compile(r"^([ \t]*api_key:[ \t]*)(\S+)(.*)$")
    field_indent = None
    for index in range(provider_start + 1, len(lines)):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(lines[index]) - len(lines[index].lstrip(" \t"))
        if indent <= provider_indent:
            break
        if field_indent is None:
            field_indent = indent
        if indent != field_indent:
            continue
        match = api_key_re.match(lines[index].rstrip("\n"))
        if match:
            lines[index] = f"{match.group(1)}{token}{match.group(3)}\n"
            return True
    return False


def _atomic_replace_config_text(text: str) -> None:
    """Replace the config target without widening its secret-bearing mode."""
    target = Path(os.path.realpath(CONFIG_PATH))
    mode = target.stat().st_mode & 0o777 if target.exists() else 0o600
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _persist_api_key(
    config_key: str,
    token: str,
    *,
    expected_entry: dict | None = None,
) -> bool:
    """Compare-and-swap a rotated key under the shared config transaction."""
    with config_write_lock(CONFIG_PATH):
        with registry_transaction():
            try:
                if not CONFIG_PATH.exists():
                    return False
                text = CONFIG_PATH.read_text()
                disk_config = yaml.safe_load(text) or {}
                disk_location = _find_provider_location(disk_config, config_key)
                cached_location = _find_provider_location(_load_config(), config_key)
                if not disk_location or not cached_location:
                    return False
                section, actual_key, disk_entry = disk_location
                if expected_entry is not None and (
                    disk_entry != expected_entry or cached_location[2] != expected_entry
                ):
                    log.warning(
                        "Discarding stale OAuth refresh for provider %r after config changed",
                        config_key,
                    )
                    return False

                lines = text.splitlines(keepends=True)
                if not _replace_provider_api_key_line(lines, section, actual_key, token):
                    log.warning(
                        "Could not persist refreshed api_key for %r to %s",
                        config_key,
                        CONFIG_PATH,
                    )
                    return False
                _atomic_replace_config_text("".join(lines))
                cached_location[2]["api_key"] = token
                return True
            except (OSError, yaml.YAMLError) as exc:
                log.warning("Failed to persist refreshed api_key for %r: %s", config_key, exc)
                return False


def provider_consumers(provider: str) -> frozenset[str] | None:
    """The consumers a provider's config limits it to (``consumers: [...]``), or None for any.

    A ChatGPT plan is the owner's: without ``consumers`` only the consumer that signed it in
    through its manager may use it (src/chatgpt_auth.py), and an admin.
    """
    provider = _canonical_provider(provider)
    raw = _effective_provider_config(_load_config(), provider).get("consumers")
    if raw is None:
        return chatgpt_auth.granted_consumers() if provider == chatgpt_auth.PROVIDER else None
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",")]
    return frozenset(str(item) for item in raw if item) if isinstance(raw, list) else frozenset()


def consumer_permitted(identity, provider: str) -> bool:
    """Whether the authenticated ``identity`` (src.auth.AuthIdentity, or None) may use ``provider``
    under its ``consumers`` grant: any caller when unset, else an admin key (the owner) or a
    consumer credential the grant names."""
    allowed = provider_consumers(provider)
    if allowed is None:
        return True
    if identity is not None and identity.kind == "admin":
        return True
    principal = getattr(identity, "principal", None)
    return principal is not None and principal.consumer in allowed


def _uses_chatgpt_auth(provider: str) -> bool:
    return _canonical_provider(provider) == chatgpt_auth.PROVIDER


async def refresh_oauth_token(
    provider: str, *, force: bool = False, allow_login: bool = True, failed_token: str | None = None,
) -> str | None:
    """Refresh an expired OAuth token via an external CLI token cache.

    Opt-in per provider with config.yaml::

        providers:
          my_workspace:
            auth_refresh: databricks-cli   # only supported refresher today
            auth_profile: my-cli-profile   # optional; falls back to --host <base_url>

    Called by the server before expiry and when an upstream returns 401/403
    (e.g. a short-lived OAuth JWT expired). If the CLI token cache itself is
    broken, the gateway runs ``databricks auth login`` once per cooldown window,
    then retries token minting. Providers without ``auth_refresh`` are
    untouched. ``allow_login=False`` limits this to cached CLI authentication
    so requests with a backup workspace never wait for browser SSO.
    Returns the new token if one was obtained, else None.
    """
    if _uses_chatgpt_auth(provider):
        return await chatgpt_auth.refresh(force=True, failed_token=failed_token)
    config = _load_config()
    found = _find_provider_entry(config, provider)
    if not found:
        return None
    _config_key, entry = found
    if (entry.get("auth_refresh") or "") != "databricks-cli":
        return None
    current = entry.get("api_key", "")
    # Only short-lived OAuth JWTs ("eyJ...") benefit; PATs never expire this way.
    if not current.startswith("eyJ"):
        return None

    lock = _token_refresh_locks.setdefault(provider, asyncio.Lock())
    if allow_login:
        await lock.acquire()
    else:
        # No suspension is allowed: locked() alone misses FIFO handoff to a
        # queued owner, whose refresh may be waiting for browser SSO.
        try:
            async with asyncio.timeout(0):
                await lock.acquire()
        except TimeoutError:
            return None
    try:
        # Re-read after acquiring the async refresh lease. Admin reloads replace
        # the registry while an earlier caller may be waiting here.
        latest_found = _find_provider_entry(_load_config(), provider)
        if not latest_found:
            return None
        config_key, entry = latest_found
        latest = entry.get("api_key", "")
        if latest != current:
            return latest
        if (entry.get("auth_refresh") or "") != "databricks-cli":
            return None
        expected_entry = copy.deepcopy(entry)
        base_url = (entry.get("base_url") or "").rstrip("/")

        now = time.monotonic()
        if not force and now - _last_token_refresh_attempt.get(provider, 0.0) < _AUTH_REFRESH_MIN_INTERVAL:
            return None
        _last_token_refresh_attempt[provider] = now

        profile = entry.get("auth_profile", "")
        # --host wants the workspace origin, not an AI Gateway hostname or a
        # path under /serving-endpoints. AI Gateway providers can set
        # workspace_url specifically for auth/probes.
        workspace_url = (entry.get("workspace_url") or "").rstrip("/")
        host = workspace_url or (base_url.split("/serving-endpoints")[0] if base_url else "")
        cli_args = ["--profile", profile] if profile else ["--host", host]

        async def run_token() -> tuple[int, bytes, bytes]:
            proc = await asyncio.create_subprocess_exec(
                _databricks_cli(), "auth", "token", *cli_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await _communicate_or_kill(proc, 30)
            return proc.returncode, stdout, stderr

        try:
            returncode, stdout, stderr = await run_token()
        except (OSError, asyncio.TimeoutError) as exc:
            log.error("OAuth token refresh for %r failed: %s", provider, exc)
            return None

        if returncode != 0 and allow_login and entry.get("auth_login", True) is not False:
            log.error(
                "OAuth token refresh for %r failed (exit %d): %s",
                provider, returncode, stderr.decode(errors="replace")[:300],
            )
            login_now = time.monotonic()
            if not host:
                log.error("Cannot launch Databricks browser SSO for %r: missing base_url", provider)
            elif login_now - _last_auth_login_attempt.get(provider, 0.0) >= _AUTH_LOGIN_MIN_INTERVAL:
                _last_auth_login_attempt[provider] = login_now
                login_args = ["auth", "login", "--host", host]
                if profile:
                    login_args.extend(["--profile", profile])
                log.warning(
                    "Launching Databricks browser SSO for provider %r (%s, profile %r)",
                    provider, host, profile or "<host>",
                )
                try:
                    login = await asyncio.create_subprocess_exec(
                        _databricks_cli(), *login_args,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    login_stdout, login_stderr = await _communicate_or_kill(login, _AUTH_LOGIN_TIMEOUT)
                except asyncio.TimeoutError:
                    log.error(
                        "Databricks browser SSO for %r timed out after %.0fs; stopped the login process",
                        provider, _AUTH_LOGIN_TIMEOUT,
                    )
                    return None
                except OSError as exc:
                    log.error("Databricks browser SSO for %r failed: %s", provider, exc)
                    return None
                if login.returncode != 0:
                    detail = (login_stderr or login_stdout).decode(errors="replace")[:300]
                    log.error(
                        "Databricks browser SSO for %r failed (exit %d): %s",
                        provider, login.returncode, detail,
                    )
                    return None
                try:
                    returncode, stdout, stderr = await run_token()
                except (OSError, asyncio.TimeoutError) as exc:
                    log.error("OAuth token refresh for %r failed after SSO: %s", provider, exc)
                    return None
            else:
                log.warning(
                    "Skipping Databricks browser SSO for %r; attempted within the last %.0fs",
                    provider, _AUTH_LOGIN_MIN_INTERVAL,
                )
        if returncode != 0:
            log.error(
                "OAuth token refresh for %r failed (exit %d): %s",
                provider, returncode, stderr.decode(errors="replace")[:300],
            )
            return None
        try:
            token = json.loads(stdout).get("access_token", "")
        except json.JSONDecodeError:
            log.error("OAuth token refresh for %r: unparseable CLI output", provider)
            return None
        if not token or token == current:
            return None

        if not _persist_api_key(config_key, token, expected_entry=expected_entry):
            latest_found = _find_provider_entry(_load_config(), provider)
            latest = latest_found[1].get("api_key", "") if latest_found else ""
            return latest if latest and latest != current else None
        log.warning("Refreshed expired OAuth token for provider %r via CLI token cache", provider)
        return token
    finally:
        lock.release()


async def ensure_fresh_oauth_token(
    provider: str, *, min_valid_seconds: int = 300, allow_login: bool = True,
) -> str | None:
    """Refresh a configured OAuth JWT before it expires.

    PAT-backed providers and opaque API keys are left untouched. This is a
    lightweight preflight used by request routing so OAuth-backed Databricks
    workspaces do not depend on an external timer job.
    """
    if _uses_chatgpt_auth(provider):
        return await chatgpt_auth.refresh()
    config = _load_config()
    found = _find_provider_entry(config, provider)
    if not found:
        return None
    _config_key, entry = found
    if (entry.get("auth_refresh") or "") != "databricks-cli":
        return None
    current = entry.get("api_key", "")
    if not current.startswith("eyJ"):
        return None
    exp = _jwt_expiry_epoch(current)
    if exp is None or exp - time.time() > min_valid_seconds:
        return None
    return await refresh_oauth_token(provider, force=True, allow_login=allow_login)


def _configured_pool_members(entry: dict, config: dict) -> list[str]:
    """Pool members that have usable local config (base_url + api_key, enabled).

    An owner-added provider (``managed_by: custom``) may be a local server that takes no key.
    """
    members = []
    if entry.get("pool") == databricks_models.AUTO_POOL:
        # No workspace serves it: nothing to route to, whatever the fallback name.
        declared = [workspace for workspace, _ in databricks_models.members(entry, config)]
    else:
        declared = _pool_members(entry, config)
    for member in declared:
        provider_config = _effective_provider_config(config, member)
        if provider_config.get("enabled") is False:
            continue
        keyless = provider_config.get("managed_by") == "custom"
        if provider_config.get("base_url") and (provider_config.get("api_key") or keyless):
            members.append(member)
    return members


def _availability_for_entry(model_id: str, entry: dict | None) -> dict:
    if not entry:
        return {
            "available": False,
            "reason": "model_not_found",
            "message": f"Model {model_id!r} is not in model-info.json",
        }

    name = entry.get("name") or model_id
    provider = _pool_members(entry, _load_config())[0]
    override_error = (entry.get("origin") or {}).get("override_error")
    if override_error:
        return {
            "available": False,
            "reason": "override_invalid",
            "model": name,
            "provider": provider,
            "message": f"Model {name!r} has an owner override this release no longer accepts: {override_error}",
        }
    smoke_error = (entry.get("origin") or {}).get("smoke_error")
    if smoke_error:
        return {
            "available": False,
            "reason": "smoke_test_failed",
            "model": name,
            "provider": provider,
            "message": f"Model {name!r} failed its test completion: {smoke_error}",
        }
    if not _is_model_enabled(name):
        return {
            "available": False,
            "reason": "model_disabled",
            "model": name,
            "provider": provider,
            "message": f"Model {name!r} is disabled by runtime model_overrides",
        }

    if entry.get("composite") is not None:
        return {
            "available": False,
            "reason": "unsupported_composite",
            "model": name,
            "provider": provider,
            "message": (
                f"Model {name!r} uses the removed composite route; use a native vision model"
            ),
        }

    config = _load_config()
    configured = _configured_pool_members(entry, config)
    if configured:
        return {"available": True, "reason": "", "model": name, "provider": configured[0], "message": ""}
    if entry.get("pool") == databricks_models.AUTO_POOL:
        return {
            "available": False,
            "reason": "no_serving_workspace",
            "model": name,
            "provider": provider,
            "message": f"No Databricks workspace serves {name!r} with a passing test completion yet",
        }

    # Nothing in the pool is usable — report why using the first member.
    provider_config = _effective_provider_config(config, provider)
    if provider_config.get("enabled") is False:
        return {
            "available": False,
            "reason": "provider_disabled",
            "model": name,
            "provider": provider,
            "message": f"Provider {provider!r} is disabled by runtime config",
        }

    if provider == chatgpt_auth.PROVIDER:
        return {
            "available": False,
            "reason": "chatgpt_signed_out",
            "model": name,
            "provider": provider,
            "message": (
                "Sign in with ChatGPT to use this model on your ChatGPT plan "
                "(run `model-gateway chatgpt login` or open Myai → Settings → Models)"
            ),
        }
    missing = []
    if not provider_config.get("base_url"):
        missing.append("base_url")
    if not provider_config.get("api_key"):
        missing.append("api_key")
    return {
        "available": False,
        "reason": "provider_not_configured",
        "model": name,
        "provider": provider,
        "missing": missing,
        "message": f"Provider {provider!r} is missing {', '.join(missing)} in local runtime config",
    }


@_registry_locked
def model_availability(model_id: str) -> dict:
    """Return availability details for a model identifier without exposing secrets."""
    return _availability_for_entry(model_id, _load_models().get(model_id))


@_registry_locked
def is_model_available(model_id: str) -> bool:
    return bool(model_availability(model_id).get("available"))


@_registry_locked
def pool_candidates(model_id: str) -> list[str]:
    """Ordered, locally-configured pool member providers for a model id.

    Accepts any routable id (name, alias, provider_model_id). Single-provider
    models return a one-element list. Unknown models return [].
    """
    entry = _load_models().get(model_id)
    if not entry:
        return []
    return _configured_pool_members(entry, _load_config())


@contextmanager
def _preview_snapshot(config: dict, config_path: Path, model_info_path: Path):
    """Temporarily route against a staged config; always restore the registry.

    Callers hold the registry lock, which hides the snapshot from concurrent
    readers. No auth refresh, network calls, or config writes occur here.
    """
    global _config, _models, _retired, _last_good, _load_error, CONFIG_PATH, MODEL_INFO_PATH
    saved = _config, _models, _retired, _last_good, _load_error, CONFIG_PATH, MODEL_INFO_PATH
    try:
        # A staged config that fails to load must fail the preview, not borrow the live registry.
        _config, _models, _retired, _last_good = config, None, {}, None
        CONFIG_PATH, MODEL_INFO_PATH = config_path.resolve(), model_info_path.resolve()
        yield
    finally:
        _config, _models, _retired, _last_good, _load_error, CONFIG_PATH, MODEL_INFO_PATH = saved


@_registry_locked
def preview_model_route(
    config: dict, config_path: Path, model_info_path: Path, model_id: str,
    provider_override: str | None = None,
) -> ProviderInfo | None:
    """Resolve a model route against a config snapshot, without publishing it."""
    with _preview_snapshot(config, config_path, model_info_path):
        return resolve(model_id, provider_override=provider_override)


@_registry_locked
def preview_model_enabled(config: dict, config_path: Path, model_info_path: Path, name: str) -> bool:
    """Whether runtime ``model_overrides`` in a config snapshot enable ``name``."""
    with _preview_snapshot(config, config_path, model_info_path):
        return _is_model_enabled(name)


@_registry_locked
def preview_pool_member(
    config: dict, config_path: Path, model_info_path: Path, pool: str, member: str,
) -> list[ProviderInfo]:
    """Resolve a staged pool addition using runtime rules, without publishing it.

    Even failed previews restore the original caches and path configuration.
    """
    with _preview_snapshot(config, config_path, model_info_path):
        entries = {id(entry): entry for entry in _load_models().values()}
        routes = []
        for entry in entries.values():
            if entry.get("pool") != pool or not _is_model_enabled(entry.get("name")):
                continue
            name = entry["name"]
            candidate = resolve(name, provider_override=member)
            if candidate is None:
                raise ValueError(f"{name}: workspace {member!r} is not routable")
            for existing in _configured_pool_members(entry, config):
                info = resolve(name, provider_override=existing)
                if info is None or (info.protocol, info.api_style) != (candidate.protocol, candidate.api_style):
                    raise ValueError(f"{name}: incompatible wire format between {existing!r} and {member!r}")
            coverage = _effective_provider_config(config, member).get("available_model_ids")
            if coverage is not None and candidate.provider_model_id not in coverage:
                raise ValueError(f"{name}: excluded by {member!r} available_model_ids; revalidate workspace coverage first")
            routes.append(candidate)
        return routes


@_registry_locked
def retirement_redirect(model_id: str) -> str | None:
    """The available successor a retired, unpinned name is served by (docs/adr/0002-layered-model-catalog.md)."""
    models = _load_models()
    if model_id in models:
        return None
    successor, seen = _retired.get(model_id), {model_id}
    while successor in _retired and successor not in models and successor not in seen:
        seen.add(successor)
        successor = _retired[successor]
    if successor is None or successor not in models:
        return None
    return successor if _availability_for_entry(successor, models[successor])["available"] else None


@_registry_locked
def direct_model_permitted(model_id: object, allowed: frozenset[str], namespaces: frozenset[str]) -> bool:
    """Whether a credential limited to ``allowed`` may request ``model_id``
    (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 1).

    An identifier (name, alias, alternate or upstream id) counts as the catalog
    entry it names, both in ``allowed`` and in the request. Any other name (a
    base model, a retired name, a federated ``<peer>/<id>``) must be listed
    itself; a listed base model so permits only requests by that base-model
    name, which resolve as ADR 0002 R1 describes. A pack row counts only for
    credentials holding the pack's namespace.
    """
    if not isinstance(model_id, str):
        return False
    models = _load_models()
    entry = models.get(model_id)
    if entry is None:
        return model_id in allowed
    origin = entry.get("origin") or {}
    if origin.get("layer") == "pack" and origin.get("namespace") not in namespaces:
        return False
    return entry["name"] in {models[name]["name"] if name in models else name for name in allowed}


@_registry_locked
def unmatched_model_names(names: frozenset[str]) -> list[str]:
    """Listed names that are not a catalog identifier, a base model or a retired name here."""
    models = _load_models()
    base_models = {entry.get("base_model") for entry in models.values()
                   if (entry.get("origin") or {}).get("layer") != "pack"}
    return sorted(name for name in names if name not in models and name not in base_models and name not in _retired)


@_registry_locked
def resolve_base_model(
    model_id: str, *, locality: str | None = None, accept=None, caller: cost_limits.CallerScope | None = None,
) -> str | None:
    """The available route for a base-model reference (docs/adr/0002-layered-model-catalog.md R1).

    Routes sharing ``base_model`` are tried in the owner's
    ``catalog.provider_preference`` order, then catalog order. ``locality``
    (``local_only``/``cloud_explicit``) keeps only local or only cloud routes. ``accept``
    (an entry predicate) leaves out routes the caller can't use. A ChatGPT plan that just
    answered with a usage limit, a provider whose credits are depleted, or a provider that
    exceeded a ``fallback`` cost limit for ``caller`` is passed over.
    """
    models = _load_models()
    try:
        preference = shipped.provider_preference(_load_config())
    except ValueError:  # an invalid catalog block is reported as the load error
        preference = []
    # Pack routes never answer a base-model name: a consumer must not steer other consumers' traffic.
    entries = [entry for entry in {id(v): v for v in models.values()}.values()
               if entry.get("base_model") == model_id and (entry.get("origin") or {}).get("layer") != "pack"]
    if locality is not None:
        entries = [entry for entry in entries
                   if (_canonical_provider(entry.get("provider")) == "omlx") == (locality == "local_only")]

    def rank(entry: dict) -> int:
        provider = _canonical_provider(entry.get("provider"))
        return preference.index(provider) if provider in preference else len(preference)

    config = _load_config()
    ordered = sorted(entries, key=rank)
    by_provider: dict[str, list[dict]] = {}
    for entry in ordered:
        by_provider.setdefault(_canonical_provider(entry.get("provider")), []).append(entry)

    visited: set[str] = set()
    first_over_limit: str | None = None

    def pick(entry: dict) -> str | None:
        nonlocal first_over_limit
        name = entry["name"]
        if name in visited:
            return None
        visited.add(name)
        provider = _canonical_provider(entry.get("provider"))
        if provider == chatgpt_auth.PROVIDER and chatgpt_auth.usage_limited():
            return None
        if provider_credits_exhausted(provider):
            return None
        if accept is not None and not accept(entry):
            return None
        if not _availability_for_entry(name, entry)["available"]:
            return None
        decision = cost_limits.evaluate_for_routing(provider, config, caller=caller)
        if not decision.exceeded:
            return name
        if decision.action == "block":
            return name
        if first_over_limit is None:
            first_over_limit = name
        if decision.fallback_provider:
            for fb_entry in by_provider.get(decision.fallback_provider, ()):
                chosen = pick(fb_entry)
                if chosen is not None:
                    return chosen
        return None

    for entry in ordered:
        chosen = pick(entry)
        if chosen is not None:
            return chosen
    return first_over_limit


def _curated_local_name(model_id: str) -> bool:
    """A local AI model: curated by the release, or pinned by the owner."""
    from src import local_runtime

    return model_id in local_runtime.MODELS or model_id in local_runtime.pinned_models()


def _curated_local_base(model_id: str) -> str | None:
    from src import local_runtime

    curated = local_runtime.MODELS.get(model_id)
    if curated is None:
        return None  # a pin
    return curated.catalog.get("base_model") or model_id


# Why a route named after its base model may be served by another route of that base.
# A directory route that failed its test completion falls back like an unconfigured one
# (docs/adr/0005-models-dev-directory.md).
_REROUTABLE = frozenset({"model_not_found", "provider_not_configured", "smoke_test_failed"})


@_registry_locked
def is_spot_route(model_id: str) -> bool:
    """Whether ``model_id`` (any routable id) names a spot route (catalog ``spot_of``)."""
    try:
        entry = _load_models().get(model_id)
    except Exception:  # noqa: BLE001 — no catalog means no spot routes; never fail a request on it
        return False
    return bool(entry and entry.get("spot_of"))


@_registry_locked
def base_model_route(
    model_id: str, *, locality: str | None = None, accept=None, caller: cost_limits.CallerScope | None = None,
) -> str | None:
    """The route serving ``model_id`` as a base-model reference, when it is not served as named.

    A name that is no route here, or a route named after its base model whose provider is
    not set up here or that failed its test completion, is rerouted, and only within its
    locality. A models.dev route named after its base model answers as that base model even
    when available: the owner's provider order decides who serves it (the ChatGPT plan ahead
    of an OpenAI key by default; docs/adr/0005-models-dev-directory.md), and the route itself
    stays reachable by its provider-suffixed id. A provider-specific route name is never
    rerouted (that could change retention or cost), nor is a model the owner turned off, a
    turned-off provider, or an override the release no longer accepts.
    """
    entry = _load_models().get(model_id)
    availability = _availability_for_entry(model_id, entry)
    is_bare_or_alias = (
        entry is not None
        and entry.get("name") == entry.get("base_model")
        and model_id in (entry.get("name"), entry.get("alias"))
    )
    over_limit_fallback = False
    if availability["available"] and is_bare_or_alias:
        decision = cost_limits.evaluate_for_routing(
            _canonical_provider(entry.get("provider")), _load_config(), caller=caller,
        )
        over_limit_fallback = decision.exceeded and decision.action == "fallback"
    ranked = (availability["available"] and is_bare_or_alias
              and ((entry.get("origin") or {}).get("profile") == "models.dev" or over_limit_fallback))
    if not ranked and (availability["available"] or availability["reason"] not in _REROUTABLE):
        return None
    base = entry["base_model"] if ranked else model_id
    if entry is None and _curated_local_name(model_id) and locality != "cloud_explicit":
        # A gateway local AI model this Mac has not installed stays local: another local route of
        # its base model, a trusted peer, or nothing; never a cloud route that shares its base
        # model (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 4). Only a
        # profile that explicitly asks for the cloud gets a cloud route of its base model. A pin
        # has no base model, so nothing else serves it (section 6).
        base = _curated_local_base(model_id)
        if base is None:
            return None
        locality = "local_only"
    if entry is not None:
        if entry.get("base_model") != base:
            return None
        entry_locality = "local_only" if _canonical_provider(entry.get("provider")) == "omlx" else "cloud_explicit"
        if locality not in (None, entry_locality):
            return None
        locality = entry_locality
    route = (
        resolve_base_model(base, locality=locality, accept=accept, caller=caller)
        if caller is not None
        else resolve_base_model(base, locality=locality, accept=accept)
    )
    current_name = entry["name"] if entry is not None else model_id
    return route if route != current_name else None


@_registry_locked
def resolve(model_id: str, provider_override: str | None = None) -> ProviderInfo | None:
    """Resolve a model name/alias/id to provider info.

    Pooled models route to the first configured pool member whose circuit is
    not open (per-workspace failover happens here for new requests; in-flight
    failover lives in src.upstream). ``provider_override`` pins a specific
    pool member, bypassing circuit state — used by upstream failover.
    """
    models = _load_models()
    entry = models.get(model_id)
    availability = _availability_for_entry(model_id, entry)
    if not availability["available"]:
        route = base_model_route(model_id) if provider_override is None else None
        if route is not None:
            return resolve(route)
        if availability["reason"] == "model_not_found":
            return None
        log.info("Model %r unavailable: %s", model_id, availability["message"])
        return None

    config = _load_config()
    candidates = _configured_pool_members(entry, config)
    if provider_override:
        provider = _canonical_provider(provider_override)
        if provider not in candidates:
            return None
    else:
        provider = candidates[0]
        if len(candidates) > 1:
            from src import circuit  # local import: circuit has no src imports
            for member in candidates:
                if not circuit.is_tripped(member):
                    provider = member
                    break
            if provider != candidates[0]:
                log.warning("pool: %r routing to %r (circuit open on %r)", model_id, provider, candidates[0])
    return route_info(entry, model_id, provider, config)


def route_info(entry: dict, model_id: str, provider: str, config: dict) -> ProviderInfo:
    """The upstream route of a catalog entry on one of its providers (or pool members)."""
    provider_config = _effective_provider_config(config, provider)

    base_url = provider_config.get("base_url", "")
    api_key = provider_config.get("api_key", "")
    protocol = provider_config.get("protocol", "openai")

    provider_model_id = entry.get("provider_model_id", "")
    if entry.get("pool") == databricks_models.AUTO_POOL:
        # A workspace may serve the model under its legacy endpoint or its Unity name.
        provider_model_id = dict(databricks_models.members(entry, config)).get(provider, provider_model_id)
    if not provider_model_id:
        provider_model_id = entry.get("omlx_id", "")
    if not provider_model_id:
        provider_model_id = entry.get("name", "") or model_id

    endpoint_style = provider_config.get("endpoint_style", "")
    # Per-model protocol override (e.g. an AI-gateway provider that serves both
    # Anthropic- and OpenAI-protocol models under one host). Direct
    # `/serving-endpoints/<id>/invocations` routes speak the provider's
    # (OpenAI-compatible) protocol regardless of the model's native API, so a
    # model-level override left over from an AI-gateway catalog must NOT flip
    # an invocations provider to native Anthropic wire shape. A provider may
    # opt in per protocol with `invocations_native_protocols: [anthropic]`.
    entry_protocol = entry.get("protocol")
    if entry_protocol:
        if endpoint_style != "invocations":
            protocol = entry_protocol
        else:
            native = provider_config.get("invocations_native_protocols") or []
            if isinstance(native, str):
                native = [native]
            if entry_protocol in native:
                protocol = entry_protocol
            elif entry_protocol != protocol:
                log.debug("Model %r protocol %r ignored: provider %r uses %s invocations",
                          model_id, entry_protocol, provider, protocol)

    api_style = (entry.get("api_style") or "").strip().lower()
    endpoint_suffix: str | None = None
    if api_style == "open_responses":
        # Unity Gateway exposes native Responses separately from unified Chat:
        # path_prefixes: {openai: mlflow/v1, responses: openai/v1}.
        # A unified Responses provider can use its openai prefix for both.
        path_prefixes = provider_config.get("path_prefixes") or {}
        prefix = (
            path_prefixes.get("responses") or path_prefixes.get("openai")
        ) if isinstance(path_prefixes, dict) else None
        if prefix:
            base_url = base_url.rstrip("/") + "/" + str(prefix).strip("/") + "/responses"
        else:
            # Preserve explicit legacy workspace routing for other installs.
            base_url = (
                base_url.rstrip("/").removesuffix("/serving-endpoints")
                + "/serving-endpoints/open-responses"
            )
        # A complete URL keeps native passthrough and pool failover from
        # appending an operation twice or falling back to the legacy path.
        endpoint_suffix = ""
    elif endpoint_style == "invocations":
        # base_url is a workspace host; each model has its own full invocation
        # URL: <base>/serving-endpoints/<provider_model_id>/invocations. The id
        # is one path segment; encoding keeps "../" or "?" from retargeting the
        # provider's credential at another API on the same host.
        base_url = base_url.rstrip("/") + f"/serving-endpoints/{quote(provider_model_id, safe='')}/invocations"
        endpoint_suffix = ""
    else:
        # Optional per-protocol path prefixes appended to base_url, e.g.
        # path_prefixes: {anthropic: /anthropic/v1, openai: /mlflow/v1}.
        path_prefixes = provider_config.get("path_prefixes") or {}
        prefix = path_prefixes.get(protocol) if isinstance(path_prefixes, dict) else None
        if prefix:
            base_url = base_url.rstrip("/") + "/" + str(prefix).strip("/")

    quirks_raw = provider_config.get("quirks") or []
    if isinstance(quirks_raw, str):
        quirks_raw = [q.strip() for q in quirks_raw.split(",") if q.strip()]
    quirks_set = set(quirks_raw)
    # Per-model quirks merge on top of provider quirks so a single model can
    # opt into a quirk (e.g. "no_reasoning_params" for gpt-5.6-sol which rejects
    # reasoning_effort + function tools on /v1/chat/completions) without
    # affecting other models routed through the same shared provider.
    model_quirks_raw = entry.get("quirks") or []
    if isinstance(model_quirks_raw, str):
        model_quirks_raw = [q.strip() for q in model_quirks_raw.split(",") if q.strip()]
    quirks_set.update(model_quirks_raw)

    return ProviderInfo(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        provider_model_id=provider_model_id,
        api_style=api_style,
        protocol=protocol,
        endpoint_suffix=endpoint_suffix,
        quirks=frozenset(quirks_set),
        context=entry.get("context", 0),
        max_output_tokens=entry.get("max_output_tokens", 0),
        thinking=entry.get("thinking", ""),
        thinking_levels=(tuple(entry["thinking_levels"]) if "thinking_levels" in entry else None),
        thinking_format=entry.get("thinking_format", ""),
        system_instruction=entry.get("system_instruction", ""),
        vision=bool(entry.get("vision", False)),
        pricing=entry.get("pricing"),
        modality=catalog.modality(entry),
        video_input=catalog.video_input(entry, catalog.canonical_provider(provider)) if protocol == "openai" else "",
    )


def _pricing_status(entry: dict | None) -> str:
    """Classify one catalog entry as metered, unmetered, or unknown.

    Numeric rates take precedence over the marker so a malformed conflicting
    entry can never be treated as free. Catalog/admin validation prevents that
    conflict for newly written entries.
    """
    if not entry:
        return "unknown"
    pricing = entry.get("pricing")
    if isinstance(pricing, dict) and pricing:
        return "metered"
    if (
        entry.get("pricing_status") == "unmetered"
        and not entry.get("pool")
        and catalog.canonical_provider(entry.get("provider")) in catalog.LOCAL_PROVIDERS
    ):
        return "unmetered"
    return "unknown"


@_registry_locked
def pricing_for(model_id: str) -> dict | None:
    """Return the $/Mtok pricing dict for a routable model, or None if unset."""
    entry = _load_models().get(model_id)
    if not entry or _pricing_status(entry) != "metered":
        return None
    return entry["pricing"]


@_registry_locked
def pricing_status_for(model_id: str) -> str:
    """Return ``metered``, ``unmetered``, or ``unknown`` for a routable id."""
    return _pricing_status(_load_models().get(model_id))


@_registry_locked
def effective_model_inventory() -> list[dict]:
    """Return one effective runtime row per logical model.

    This is the shared discovery/admin inventory: merged catalog capabilities,
    runtime enablement, pool-aware availability, and the effective provider are
    computed once. Routing still accepts every identifier indexed by
    :func:`_load_models`.
    """
    result = []
    seen_entries: set[int] = set()
    config = _load_config()
    for entry in _load_models().values():
        identity = id(entry)
        if identity in seen_entries:
            continue
        seen_entries.add(identity)
        row = dict(entry)
        name = row.get("name") or next(iter(_entry_routable_ids(row)), "")
        availability = model_availability(name)
        row["id"] = name
        row["routable_ids"] = _entry_routable_ids(row)
        row["enabled"] = _is_model_enabled(name)
        row["available"] = bool(availability.get("available"))
        row["availability_reason"] = availability.get("reason", "")
        row["availability_message"] = availability.get("message", "")
        row["declared_providers"] = _pool_members(row, config)
        row["candidate_providers"] = _configured_pool_members(row, config)
        row["effective_provider"] = availability.get("provider") or row["declared_providers"][0]
        if row.get("video_input"):
            # Account for the actual endpoint protocol, including owner overrides.
            row["video_input"] = route_info(entry, name, row["effective_provider"], config).video_input
        result.append(row)
    return result


@_registry_locked
def list_models() -> list[dict]:
    """Return all routable identifiers, preserving discovery compatibility."""
    result = []
    for model in effective_model_inventory():
        if catalog.modality(model) != "chat":
            continue  # media models are discovered only on request (ADR 0004 section 2)
        for model_id in model["routable_ids"]:
            row = dict(model)
            row["id"] = model_id
            result.append(row)
    return result


@_registry_locked
def list_available_models() -> list[dict]:
    """Return routable identifiers for enabled, locally usable models."""
    return [m for m in list_models() if m["available"]]


def _configured_provider_ids() -> set[str]:
    config = _load_config()
    providers = config.get("providers", {}) or {}
    configured = {_canonical_provider(key) for key in providers}
    for entry in {id(v): v for v in _load_models().values()}.values():
        provider = _canonical_provider(entry.get("provider", ""))
        if _provider_defaults(provider) or _provider_env_config(provider):
            configured.add(provider)
    return configured


def _safe_url(value: str) -> str:
    """Strip URL userinfo before exposing provider config in admin APIs."""
    if not value:
        return ""
    try:
        parts = urlsplit(value)
    except ValueError:
        return ""
    if not parts.netloc:
        return value
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    # Do not expose query/fragment: provider base URLs occasionally carry
    # auth-ish parameters and admin status only needs the service origin/path.
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _api_key_source(explicit_config: dict, env_config: dict, provider: str) -> str:
    """Where a provider's effective key comes from, without reading it."""
    if provider == chatgpt_auth.PROVIDER:
        return "chatgpt_sign_in"
    if env_config.get("api_key"):
        return "env"
    if explicit_config.get("api_key"):
        return "inline"
    if explicit_config.get("api_key_file"):
        return "file"
    return "default" if _provider_defaults(provider).get("api_key") else "missing"


def _api_key_warnings(explicit_config: dict, key_source: str) -> list[str]:
    """Credential-storage findings that do not block routing."""
    if key_source != "inline" or explicit_config.get("auth_refresh"):
        return []
    if explicit_config.get("api_key_file"):
        return ["inline_api_key_shadows_file"]
    return ["inline_api_key"]


@_registry_locked
def provider_status() -> list[dict]:
    """Return masked provider configuration status for admin/observability APIs."""
    config = _load_config()
    configured = config.get("providers", {}) or {}
    models = effective_model_inventory()
    model_counts: dict[str, int] = {}
    for model in models:
        provider = _canonical_provider(model.get("effective_provider") or model.get("provider", ""))
        if model.get("enabled"):
            model_counts[provider] = model_counts.get(provider, 0) + 1

    pool_memberships: dict[str, list[dict]] = {}
    for pool_id, members in _pools(config).items():
        for position, member in enumerate(members, start=1):
            pool_memberships.setdefault(_canonical_provider(member), []).append(
                {"pool": pool_id, "position": position}
            )

    provider_ids = sorted(set(model_counts) | {_canonical_provider(key) for key in configured})
    result = []
    for provider in provider_ids:
        explicit_config = _resolve_provider_config(config, provider)
        env_config = _provider_env_config(provider)
        provider_config = _effective_provider_config(config, provider)
        base_url = _safe_url(provider_config.get("base_url", ""))
        has_api_key = bool(provider_config.get("api_key"))
        key_source = _api_key_source(explicit_config, env_config, provider)
        model_count = model_counts.get(provider, 0)
        # Connecting a provider is optional: the catalog may list models for
        # providers this machine never uses. Only a provider that is enabled
        # and has a credential configured can be misconfigured.
        problems = []
        if not base_url:
            problems.append("missing_base_url")
        if not has_api_key:
            problems.append("unreadable_api_key_file")
        if provider_config.get("enabled") is False:
            state = "disabled"
        elif not has_api_key and not provider_config.get("api_key_file"):
            state = "not_connected"
        else:
            state = "needs_attention" if problems else "ready"
        issues = problems if model_count and state == "needs_attention" else []
        result.append({
            "id": provider,
            "configured": bool(explicit_config or _provider_defaults(provider) or env_config),
            "enabled_models": model_count,
            "base_url": base_url,
            "base_url_redacted": base_url != provider_config.get("base_url", ""),
            "protocol": provider_config.get("protocol", "openai") if provider_config else "openai",
            "account": explicit_config.get("account") if isinstance(explicit_config.get("account"), str) else None,
            "has_api_key": has_api_key,
            "api_key_source": key_source,
            "state": state,
            "ready": state == "ready",
            "issues": issues,
            "warnings": _api_key_warnings(explicit_config, key_source),
            "pool_memberships": pool_memberships.get(provider, []),
            "cost_limits": cost_limits.provider_summary(provider, config),
        })
    return result


# Runtimes on this Mac: their models are local in the admin inventory.
_LOCAL_RUNTIME_PROVIDERS = frozenset({"omlx", "media"})


@_registry_locked
def provider_endpoint(provider: str) -> tuple[str, str] | None:
    """Base URL and API key of an enabled provider, for admin runtime status probes."""
    config = _effective_provider_config(_load_config(), _canonical_provider(provider))
    if config.get("enabled") is False or not config.get("base_url"):
        return None
    return str(config["base_url"]).rstrip("/"), str(config.get("api_key") or "")


def _live_routing_for_model(
    model: dict,
    *,
    raw_models: dict[str, dict],
    by_base_model: dict[str, list[dict]],
    preference: list[str],
    config: dict,
    decisions: dict[str, cost_limits.ProviderDecision],
    now: float,
) -> dict:
    """Live routing and ranked tier state for one catalog model (mirrors ``base_model_route``)."""
    name = model.get("name", "")
    provider = _canonical_provider(model.get("effective_provider") or model.get("provider", ""))
    base_model = model.get("base_model")
    is_bare_base = bool(
        base_model
        and name == base_model
        and not model.get("pool")
        and (model.get("origin") or {}).get("layer") != "pack"
    )
    if not is_bare_base:
        return {
            "effective_provider": provider,
            "effective_route": name,
            "on_fallback": False,
            "active_tier": None,
            "fallback_from": None,
            "fallback_reason": None,
            "fallback_until": None,
            "fallback_policy_id": None,
            "ranked_routes": [],
        }

    is_local = provider == "omlx"
    locality = "local_only" if is_local else "cloud_explicit"
    candidates = [
        cand for cand in by_base_model.get(base_model, ())
        if (_canonical_provider(cand.get("provider")) == "omlx") == is_local
    ]
    if len(candidates) <= 1:
        return {
            "effective_provider": provider,
            "effective_route": name,
            "on_fallback": False,
            "active_tier": None,
            "fallback_from": None,
            "fallback_reason": None,
            "fallback_until": None,
            "fallback_policy_id": None,
            "ranked_routes": [],
        }

    def rank(cand: dict) -> int:
        cand_prov = _canonical_provider(cand.get("provider"))
        return preference.index(cand_prov) if cand_prov in preference else len(preference)

    ordered = sorted(candidates, key=rank)
    rerouted = base_model_route(name, locality=locality)
    effective_route = rerouted or name
    effective_entry = raw_models.get(effective_route) or model
    effective_provider = _canonical_provider(effective_entry.get("provider") or provider)

    ranked_routes: list[dict] = []
    for cand in ordered:
        cand_name = cand["name"]
        cand_prov = _canonical_provider(cand.get("provider"))
        avail = _availability_for_entry(cand_name, cand)
        state = "ready"
        until_ts: float | None = None
        policy_id: str | None = None
        if cand_prov == chatgpt_auth.PROVIDER and chatgpt_auth.usage_limited(now=now):
            state = "usage_limited"
            until_ts = chatgpt_auth.usage_limited_until(now=now)
        elif provider_credits_exhausted(cand_prov, now=now):
            state = "credits_exhausted"
            until_ts = provider_credits_exhausted_until(cand_prov, now=now)
        elif not avail["available"]:
            continue  # unconfigured / disabled providers stay out of the live tier chain
        else:
            decision = decisions.get(cand_prov)
            if decision is None:
                decision = cost_limits.evaluate_for_routing(cand_prov, config, now=now)
                decisions[cand_prov] = decision
            if decision.exceeded:
                bp = decision.blocking_policy
                policy_id = bp.policy_id if bp is not None else None
                until_ts = bp.blocking_rule.resets_at if (bp is not None and bp.blocking_rule is not None) else None
                state = "cost_limit_block" if decision.action == "block" else "cost_limit_fallback"

        ranked_routes.append({
            "tier": len(ranked_routes) + 1,
            "provider": cand_prov,
            "route": cand_name,
            "state": state,
            "active": cand_name == effective_route,
            **({"until_ts": until_ts} if until_ts is not None else {}),
            **({"policy_id": policy_id} if policy_id is not None else {}),
        })

    if len(ranked_routes) <= 1:
        return {
            "effective_provider": effective_provider,
            "effective_route": effective_route,
            "on_fallback": False,
            "active_tier": None,
            "fallback_from": None,
            "fallback_reason": None,
            "fallback_until": None,
            "fallback_policy_id": None,
            "ranked_routes": [],
        }

    primary = ranked_routes[0]
    active_entry = next((r for r in ranked_routes if r["active"]), None)
    on_fallback = bool(active_entry and active_entry["route"] != primary["route"])
    return {
        "effective_provider": effective_provider,
        "effective_route": effective_route,
        "on_fallback": on_fallback,
        "active_tier": active_entry["tier"] if active_entry else None,
        "fallback_from": primary["provider"] if on_fallback else None,
        "fallback_reason": primary["state"] if on_fallback else None,
        "fallback_until": primary.get("until_ts") if on_fallback else None,
        "fallback_policy_id": primary.get("policy_id") if on_fallback else None,
        "ranked_routes": ranked_routes,
    }


def summarize_active_fallbacks(models: list[dict]) -> list[dict]:
    """Group currently stepped-over bare models by ``(from_provider, to_provider, reason)``."""
    grouped: dict[tuple[str, str, str], dict] = {}
    for m in models:
        if not m.get("on_fallback"):
            continue
        src = m.get("fallback_from") or ""
        dst = m.get("effective_provider") or m.get("provider") or ""
        reason = m.get("fallback_reason") or "stepped_over"
        if not src or not dst:
            continue
        key = (src, dst, reason)
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "from_provider": src,
                "to_provider": dst,
                "reason": reason,
                "until_ts": m.get("fallback_until"),
                "policy_id": m.get("fallback_policy_id"),
                "models": [],
            }
            grouped[key] = entry
        entry["models"].append(m["name"])
    return list(grouped.values())


@_registry_locked
def model_status() -> list[dict]:
    """Return the shared effective inventory in the admin API shape."""
    config = _load_config()
    states = {p["id"]: p["state"] for p in provider_status()}
    configured = _configured_provider_ids() | {"omlx"}
    fallback_map = config.get("model_fallbacks") or {}
    if not isinstance(fallback_map, dict):
        fallback_map = {}
    raw_models = _load_models()
    try:
        preference = shipped.provider_preference(config)
    except ValueError:
        preference = []
    by_base_model: dict[str, list[dict]] = {}
    for entry in {id(v): v for v in raw_models.values()}.values():
        bm = entry.get("base_model")
        if bm and (entry.get("origin") or {}).get("layer") != "pack":
            by_base_model.setdefault(bm, []).append(entry)
    routing_decisions: dict[str, cost_limits.ProviderDecision] = {}
    now = time.time()
    result = []
    for model in effective_model_inventory():
        provider = _canonical_provider(model.get("effective_provider") or model.get("provider", ""))
        declared_providers = [
            _canonical_provider(member) for member in model.get("declared_providers", [])
        ]
        localities = {"local" if member in _LOCAL_RUNTIME_PROVIDERS else "cloud" for member in declared_providers}
        locality = next(iter(localities)) if len(localities) == 1 else "mixed" if localities else None
        provider_model_id = model.get("provider_model_id") or model.get("omlx_id") or model.get("name", "")
        fallback = fallback_map.get(provider_model_id)
        provider_state = states.get(provider, "not_connected")
        # A model whose single provider was never connected (or was turned off)
        # is intentionally unused here, not broken. Pools are explicit routing
        # config, so an unroutable pool model still needs attention.
        intentionally_unavailable = not model.get("pool") and provider_state in {"not_connected", "disabled"}
        live = _live_routing_for_model(
            model,
            raw_models=raw_models,
            by_base_model=by_base_model,
            preference=preference,
            config=config,
            decisions=routing_decisions,
            now=now,
        )
        result.append({
            "id": model.get("id"),
            "name": model.get("name", ""),
            "alias": model.get("alias", ""),
            "routable_ids": model.get("routable_ids", []),
            "provider": provider,
            "configured_provider": _canonical_provider(model.get("provider", "")),
            "declared_providers": declared_providers,
            "pool": model.get("pool") if isinstance(model.get("pool"), str) else "",
            "desc": model.get("desc") if isinstance(model.get("desc"), str) else "",
            "tools": model.get("tools") if isinstance(model.get("tools"), bool) else None,
            "locality": locality,
            # model_fallbacks is keyed by upstream ID, not logical name/alias.
            "fallback_model": fallback if isinstance(fallback, str) and fallback else None,
            "candidate_providers": [
                _canonical_provider(candidate)
                for candidate in model.get("candidate_providers", [])
            ],
            "provider_model_id": provider_model_id,
            "omlx_id": model.get("omlx_id", ""),
            "provider_configured": provider in configured,
            "provider_ready": provider_state == "ready",
            "provider_state": provider_state,
            "availability_reason": model.get("availability_reason", ""),
            "availability_message": model.get("availability_message", ""),
            "available": model.get("available", False),
            "needs_attention": bool(
                model.get("enabled", True)
                and not model.get("available", False)
                and not intentionally_unavailable
            ),
            "context": model.get("context", 0),
            "max_output_tokens": model.get("max_output_tokens", 0),
            "thinking": model.get("thinking", ""),
            "thinking_levels": list(model.get("thinking_levels", [])),
            "thinking_format": model.get("thinking_format", ""),
            "vision": bool(model.get("vision", False)),
            "pricing": model.get("pricing"),
            "pricing_status": _pricing_status(model),
            "enabled": model.get("enabled", True),
            **live,
        })
    return result


@_registry_locked
def workspace_pool_status() -> list[dict]:
    """Return secret-free runtime status for configured workspace pools.

    Pools remain a routing primitive rather than a second provider system. The
    first configured member whose circuit is closed is the active member, which
    mirrors :func:`resolve` without making an upstream request.
    """
    from src import circuit  # local import keeps the registry dependency one-way

    config = _load_config()
    circuits = circuit.get_status()
    models_by_pool: dict[str, list[str]] = {}
    for model in effective_model_inventory():
        pool = str(model.get("pool") or "").strip()
        name = str(model.get("name") or model.get("id") or "").strip()
        if pool and name:
            models_by_pool.setdefault(pool, []).append(name)

    result = []
    now = time.time()
    for pool_id, configured_members in _pools(config).items():
        members = []
        for position, raw_member in enumerate(configured_members, start=1):
            member_id = _canonical_provider(raw_member)
            provider_config = _effective_provider_config(config, member_id)
            circuit_state = circuits.get(member_id, {})
            enabled = provider_config.get("enabled") is not False
            has_base_url = bool(provider_config.get("base_url"))
            has_api_key = bool(provider_config.get("api_key"))
            configured = enabled and has_base_url and has_api_key
            circuit_open = bool(circuit_state.get("is_open"))

            token = str(provider_config.get("api_key") or "")
            token_expires_at = _jwt_expiry_epoch(token)
            if provider_config.get("auth_refresh") == "databricks-cli":
                credential_type = "oauth"
            elif token.startswith("dapi"):
                credential_type = "pat"
            elif token:
                credential_type = "static"
            else:
                credential_type = "missing"

            if token_expires_at is None:
                token_state = "opaque" if token else "missing"
            elif token_expires_at <= now:
                token_state = "expired"
            elif token_expires_at - now <= 300:
                token_state = "expiring"
            else:
                token_state = "valid"

            issues = []
            if not enabled:
                issues.append("disabled")
            if not has_base_url:
                issues.append("missing_base_url")
            if not has_api_key:
                issues.append("missing_api_key")
            if circuit_open:
                issues.append("circuit_open")

            members.append({
                "id": member_id,
                "position": position,
                "role": "primary" if position == 1 else "secondary",
                "configured": configured,
                "ready": configured and not circuit_open,
                "base_url": _safe_url(str(provider_config.get("base_url") or "")),
                "workspace_url": _safe_url(str(provider_config.get("workspace_url") or "")),
                "protocol": provider_config.get("protocol", "openai"),
                "endpoint_style": provider_config.get("endpoint_style", "standard"),
                "auth_refresh": provider_config.get("auth_refresh", ""),
                "auth_profile": provider_config.get("auth_profile", ""),
                "credential_type": credential_type,
                "token_state": token_state,
                "token_expires_at": token_expires_at,
                "issues": issues,
                "circuit": {
                    "is_open": circuit_open,
                    "consecutive_failures": circuit_state.get("consecutive_failures", 0),
                    "last_failure_status": circuit_state.get("last_failure_status", 0),
                    "seconds_since_failure": circuit_state.get("seconds_since_failure"),
                    "probe_in_progress": bool(circuit_state.get("probe_in_progress")),
                },
            })

        active = next((member["id"] for member in members if member["ready"]), None)
        ready_count = sum(1 for member in members if member["ready"])
        if not active:
            state = "down"
        elif ready_count < len(members):
            state = "degraded"
        else:
            state = "healthy"
        for member in members:
            member["active"] = member["id"] == active

        result.append({
            "id": pool_id,
            "state": state,
            "active_member": active,
            "ready_members": ready_count,
            "models": sorted(set(models_by_pool.get(pool_id, []))),
            "members": members,
        })
    return result


@_registry_locked
def standalone_provider_status() -> list[dict]:
    """Return providers that sit outside every configured workspace pool.

    Models routed to a standalone provider have no cross-workspace failover:
    upstream errors surface directly to the client instead of rerouting to a
    secondary member. Pool members never appear here even if they also serve
    directly bound models; the Providers API exposes per-provider pool
    memberships for that cross-reference.
    """
    config = _load_config()
    pool_member_ids = {
        _canonical_provider(member)
        for members in _pools(config).values()
        for member in members
    }
    models_by_provider: dict[str, list[str]] = {}
    for model in effective_model_inventory():
        if not model.get("enabled", True):
            continue
        provider = _canonical_provider(model.get("effective_provider") or model.get("provider", ""))
        name = str(model.get("name") or model.get("id") or "").strip()
        if provider and name:
            models_by_provider.setdefault(provider, []).append(name)

    result = []
    for provider in provider_status():
        if provider["id"] in pool_member_ids:
            continue
        result.append({
            "id": provider["id"],
            "enabled_models": provider["enabled_models"],
            "models": sorted(set(models_by_provider.get(provider["id"], []))),
            "base_url": provider["base_url"],
            "protocol": provider["protocol"],
            "has_api_key": provider["has_api_key"],
            "ready": provider["ready"],
            "issues": provider["issues"],
        })
    return result


@_registry_locked
def config_validation() -> dict:
    """Validate current provider/model config without exposing secrets."""
    providers = provider_status()
    missing = [p for p in providers if p["enabled_models"] and p["issues"]]
    return {
        "ok": not missing,
        "model_info_path": str(MODEL_INFO_PATH),
        "config_path": str(CONFIG_PATH),
        "providers": providers,
        "issues": [
            {
                "provider": p["id"],
                "enabled_models": p["enabled_models"],
                "issues": p["issues"],
            }
            for p in missing
        ],
        # Storage findings do not affect readiness. Fix inline keys with
        # `model-gateway secrets migrate`.
        "warnings": [
            {"provider": p["id"], "warnings": p["warnings"]}
            for p in providers
            if p["warnings"]
        ],
    }
