"""Consumer-owned profile validation, persistence, and execution binding.

The public snapshot is deliberately separate from the internal route binding:
clients see canonical gateway model names only, while invocation revalidates the
stored closure digest against the live provider/catalog configuration.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import ipaddress
import json
import logging
import math
import os
import re
from types import SimpleNamespace
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src import catalog, chatgpt_auth, federation, providers

log = logging.getLogger("model-gateway")

_ID_RE = re.compile(r"^[a-z0-9-]{1,32}$")
_NAME_RE = re.compile(r"^[a-z0-9-]{1,64}$")
_CHAT_PROTOCOLS = frozenset({"openai_chat", "openai_responses", "anthropic_messages"})
# An audio profile enables exactly one audio protocol, and routes it through the one route of
# the same name as the modality of the model it targets.
AUDIO_PROTOCOLS = {"openai_audio_transcriptions": "stt", "openai_audio_speech": "tts"}
_PROTOCOLS = _CHAT_PROTOCOLS | set(AUDIO_PROTOCOLS)
# trusted_local: this Mac's oMLX, or a peer the owner marked trusted_local
# (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 4).
_LOCALITIES = {"local_only", "trusted_local", "cloud_explicit"}
_LOCAL_LOCALITIES = frozenset({"local_only", "trusted_local"})
_CREDENTIAL_POLICIES = {"gateway_local", "gateway_managed", "consumer_byok"}
_ROOT_FIELDS = {"schema_version", "namespace", "source_revision", "default_profile", "profiles"}
_PROFILE_FIELDS = {"id", "description", "locality", "credential_policy", "protocols", "routes", "defaults", "prefer_spot"}
_CHAT_ROUTE_FIELDS = frozenset({"text", "vision"})
_ROUTE_FIELDS = _CHAT_ROUTE_FIELDS | set(AUDIO_PROTOCOLS.values())
_DEFAULT_FIELDS = {"temperature", "max_output_tokens", "reasoning_effort"}
_CACHE_LATEST = "private, max-age=60, stale-if-error=86400"
_CACHE_IMMUTABLE = "private, max-age=31536000, immutable"
_MAX_REGISTRY_BYTES = 16 * 1024 * 1024
_MAX_NAMESPACE_BYTES = 4 * 1024 * 1024

_lock = threading.RLock()


@dataclass
class ProfileError(Exception):
    status: int
    code: str
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True)
class ExecutionProfile:
    selector: str
    profile_id: str
    namespace: str
    gateway_version: int
    model: str
    defaults: dict
    locality: str = "local_only"
    # With prefer_spot, ``model`` is a spot route and this is the route it falls back to.
    fallback_model: str | None = None


def is_selector(value: object) -> bool:
    return isinstance(value, str) and value.startswith("profile:")


def parse_selector(value: object) -> tuple[str, str]:
    if not is_selector(value):
        raise ProfileError(404, "profile_not_found", "Profile selector not found")
    resource = value[len("profile:"):]
    if resource.count("/") != 1:
        raise ProfileError(404, "profile_not_found", "Invalid profile selector")
    namespace, name = resource.split("/", 1)
    if not _ID_RE.fullmatch(namespace) or not _NAME_RE.fullmatch(name):
        raise ProfileError(404, "profile_not_found", "Invalid profile selector")
    return namespace, resource


def registry_path() -> Path:
    override = os.environ.get("MODEL_GATEWAY_PROFILE_REGISTRY", "").strip()
    if override:
        return Path(override).expanduser()
    config = providers._load_config()
    raw = (config.get("profiles") or {}).get("registry_path", "consumer-profiles-registry.json")
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        config_target = Path(os.path.realpath(providers.CONFIG_PATH.expanduser()))
        path = config_target.parent / path
    return path


@contextmanager
def _file_lock(*, exclusive: bool):
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = Path(f"{path}.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield path
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _empty_registry() -> dict:
    return {"format": 1, "namespaces": {}}


def _load(path: Path) -> dict:
    if not path.exists():
        return _empty_registry()
    try:
        raw = path.read_bytes()
        if len(raw) > _MAX_REGISTRY_BYTES:
            raise ValueError("registry exceeds size limit")
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or data.get("format") != 1
            or not isinstance(data.get("namespaces"), dict)
        ):
            raise ValueError("invalid registry format")
        for namespace, versions in data["namespaces"].items():
            if not isinstance(namespace, str) or not isinstance(versions, list):
                raise ValueError("invalid registry namespace")
            for expected_version, record in enumerate(versions, start=1):
                if (
                    not isinstance(record, dict)
                    or record.get("gateway_version") != expected_version
                    or not isinstance(record.get("registered_at"), str)
                    or not isinstance(record.get("etag"), str)
                    or not isinstance(record.get("manifest_digest"), str)
                    or not isinstance(record.get("manifest"), dict)
                    or record["manifest"].get("namespace") != namespace
                    or not isinstance(record.get("bindings"), dict)
                ):
                    raise ValueError("invalid registry snapshot")
        return data
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ProfileError(503, "profile_registry_unavailable", "Profile registry is unavailable") from exc


def _write_atomic(path: Path, data: dict) -> None:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    temp_name = None
    try:
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        os.chmod(path, 0o600)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError as exc:
        raise ProfileError(503, "profile_registry_unavailable", "Profile registry is unavailable") from exc
    finally:
        if temp_name:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _etag(value: object) -> str:
    return f'"{_digest(value)}"'


def _reject_unknown(value: dict, allowed: set[str], where: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ProfileError(422, "invalid_profile_manifest", f"{where} has unknown field(s): {', '.join(sorted(unknown))}")


def _bounded_text(value: object, where: str, *, maximum: int, required: bool = True) -> str:
    if not isinstance(value, str):
        raise ProfileError(422, "invalid_profile_manifest", f"{where} must be a string")
    text = value.strip()
    if (required and not text) or len(text) > maximum or any(ord(ch) < 32 for ch in text):
        raise ProfileError(422, "invalid_profile_manifest", f"{where} is invalid")
    return text


def _inventory_by_name(modality: str | None = "chat") -> dict[str, dict]:
    """Catalog models of ``modality`` (every model for None) by name. Chat profiles route chat
    models, audio profiles their own modality's; image and video models are never route
    targets (ADR 0004)."""
    return {
        str(row.get("name")): row
        for row in providers.effective_model_inventory()
        if isinstance(row.get("name"), str) and row.get("name")
        and (modality is None or catalog.modality(row) == modality)
    }


def profile_modality(profile: dict) -> str:
    """``chat``, or the modality of a (validated) audio profile's one protocol."""
    return next((AUDIO_PROTOCOLS[p] for p in profile["protocols"] if p in AUDIO_PROTOCOLS), "chat")


def _check_route_modality(model: str, modality: str, inventory: dict[str, dict]) -> None:
    """Refuse a route target of another modality by name; a chat route may still be a peer's."""
    if model in inventory:
        return
    row = _inventory_by_name(None).get(model)
    if row is not None:
        actual = catalog.modality(row)
        raise ProfileError(422, "invalid_profile_route",
                           f"Route target '{model}' is a {actual} model, not a {modality} model")
    if modality != "chat":
        raise ProfileError(422, "invalid_profile_route",
                           f"Route target '{model}' is not a canonical gateway {modality} model")


def _effective_endpoint_binding(
    model: str,
    *,
    locality: str,
    provider_override: str | None = None,
) -> dict:
    info = providers.resolve(model, provider_override=provider_override)
    if info is None and providers.model_availability(model).get("reason") == "chatgpt_signed_out":
        # A ChatGPT plan's endpoint is fixed, so its binding holds signed out too: a profile that
        # names it registers and stays registered, and fails only while it runs signed out.
        info = SimpleNamespace(provider=chatgpt_auth.PROVIDER, base_url=chatgpt_auth.RESOURCE,
                               protocol="openai", endpoint_suffix=None)
    if info is None:
        raise ProfileError(422, "invalid_profile_route", f"Route target '{model}' is unavailable")
    parsed = urlsplit(info.base_url)
    hostname = (parsed.hostname or "").lower()
    is_loopback = hostname == "localhost"
    if hostname and not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = False
    if locality == "local_only" and (
        catalog.canonical_provider(info.provider) != "omlx"
        or parsed.scheme not in {"http", "https"}
        or not is_loopback
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        raise ProfileError(
            422,
            "invalid_profile_route",
            f"Local-only route '{model}' does not use a trusted loopback oMLX endpoint",
        )
    return {
        "provider": catalog.canonical_provider(info.provider),
        "scheme": parsed.scheme.lower(),
        "host": hostname,
        "port": parsed.port,
        "path": parsed.path.rstrip("/"),
        "protocol": info.protocol,
        "endpoint_suffix": info.endpoint_suffix,
    }


def _fallback_target(entry: dict, inventory: dict[str, dict]) -> str | None:
    upstream_id = entry.get("provider_model_id") or entry.get("omlx_id") or entry.get("name")
    mapping = providers._load_config().get("model_fallbacks") or {}
    if not isinstance(mapping, dict) or upstream_id not in mapping:
        return None
    target = str(mapping[upstream_id])
    matches = [
        name for name, row in inventory.items()
        if target in (row.get("routable_ids") or [])
    ]
    if len(matches) != 1:
        raise ProfileError(422, "invalid_profile_route", "A configured model fallback does not resolve canonically")
    return matches[0]


# Request-shaping fields a spot route must share with the route it is a tier of, so the
# prepared request is valid for both and a fallback changes nothing but the model id.
_SPOT_MATCH_FIELDS = (
    "provider", "thinking", "thinking_format", "thinking_levels", "quirks", "vision", "video_input", "api_style",
    "system_instruction", "context", "max_output_tokens", "zdr",
)


def _spot_route(model: str, inventory: dict[str, dict]) -> str | None:
    """The available spot tier of ``model`` (a catalog route with ``spot_of: model``), if any."""
    matches = sorted(
        name for name, row in inventory.items()
        if row.get("spot_of") == model and row.get("available")
    )
    if len(matches) > 1:
        raise ProfileError(422, "invalid_profile_route", f"Route target '{model}' has more than one spot route")
    return matches[0] if matches else None


def _spot_closure(spot: str, primary: str, primary_closure: dict, *, locality: str, inventory: dict[str, dict]) -> dict:
    """Bind a spot route that falls back to ``primary``: the same model on the same provider
    endpoint and credential, so the fallback changes neither locality nor credential class
    (docs/adr/0001-consumer-profile-security.md)."""
    entry = inventory.get(spot)
    if entry is None or entry.get("spot_of") != primary:
        raise ProfileError(422, "invalid_profile_route", f"Spot route '{spot}' is not a spot tier of '{primary}'")
    closure = _route_closure(spot, locality=locality, inventory=inventory, stack=(primary,))
    primary_entry = inventory[primary]
    if (
        closure["providers"] != primary_closure["providers"]
        or closure["endpoints"] != primary_closure["endpoints"]
        or len(closure["endpoints"]) != 1
        or "fallback" in closure
        or any(entry.get(field) != primary_entry.get(field) for field in _SPOT_MATCH_FIELDS)
    ):
        raise ProfileError(
            422,
            "invalid_profile_route",
            f"Spot route '{spot}' must match '{primary}' on one provider endpoint with the same capabilities",
        )
    return closure


# What a peer route binds: what the model is, not release details such as forwarded_params.
_PEER_BINDING_FIELDS = ("direct_model_id", "locality", "base_model", "vision", "thinking")


def _peer_route_closure(model: str) -> dict:
    """A trusted_local profile route on a trusted peer: bound to its last-known-good exported row."""
    found = federation.manager().trusted_local_row(model)
    if found is None:
        raise ProfileError(422, "invalid_profile_route", f"Route target '{model}' is not a local model of a trusted peer")
    row = found[0]
    owner, _direct_id = model.split("/", 1)
    binding = {field: row[field] for field in _PEER_BINDING_FIELDS if field in row}
    binding["thinking_levels"] = federation._imported_thinking_levels(row)
    return {"model": model, "peer": owner, "row": binding}


def _route_entry(model: str, inventory: dict[str, dict]) -> dict:
    """The catalog entry, or for a trusted peer's route its exported row, that capability checks read."""
    if model in inventory:
        return inventory[model]
    row = (federation.manager().trusted_local_row(model) or ({}, False))[0]
    return {**row, "thinking_levels": federation._imported_thinking_levels(row)} if row else {}


def _route_closure(model: str, *, locality: str, inventory: dict[str, dict], stack: tuple[str, ...] = ()) -> dict:
    if locality == "trusted_local":
        if model not in inventory:
            return _peer_route_closure(model)
        locality = "local_only"  # this Mac's route: exactly the local_only rules
    entry = inventory.get(model)
    if entry is None:
        raise ProfileError(422, "invalid_profile_route", f"Route target '{model}' is not a canonical gateway model")
    if model in stack:
        raise ProfileError(422, "invalid_profile_route", "Profile route closure contains a cycle")
    providers_declared = sorted({catalog.canonical_provider(p) for p in entry.get("declared_providers") or []})
    if not providers_declared:
        providers_declared = [catalog.canonical_provider(entry.get("provider"))]
    if locality == "local_only" and set(providers_declared) != {"omlx"}:
        raise ProfileError(422, "invalid_profile_route", f"Local-only route '{model}' can reach a non-local provider")
    if locality == "cloud_explicit" and "omlx" in providers_declared:
        raise ProfileError(422, "invalid_profile_route", f"Cloud-explicit route '{model}' can reach a local provider")

    configured_candidates = providers.pool_candidates(model)
    endpoint_bindings = [
        _effective_endpoint_binding(
            model,
            locality=locality,
            provider_override=provider,
        )
        for provider in configured_candidates
    ]
    if not endpoint_bindings:
        endpoint_bindings = [_effective_endpoint_binding(model, locality=locality)]

    result: dict[str, Any] = {
        "model": model,
        "providers": providers_declared,
        "endpoints": endpoint_bindings,
        "provider_model_id": entry.get("provider_model_id") or entry.get("omlx_id") or entry.get("name"),
        "vision": bool(entry.get("vision")),
    }
    fallback = _fallback_target(entry, inventory)
    if fallback:
        result["fallback"] = _route_closure(fallback, locality=locality, inventory=inventory, stack=(*stack, model))
    return result


def _profile_is_executable(profile: dict) -> bool:
    return (
        profile["locality"] in _LOCAL_LOCALITIES
        and profile["credential_policy"] == "gateway_local"
    ) or (
        profile["locality"] == "cloud_explicit"
        and profile["credential_policy"] == "gateway_managed"
    )


def _validate_defaults_for_routes(profile: dict, inventory: dict[str, dict]) -> None:
    defaults = profile.get("defaults") or {}
    reasoning_effort = defaults.get("reasoning_effort")
    max_output_tokens = defaults.get("max_output_tokens")
    for model in set(profile["routes"].values()):
        entry = _route_entry(model, inventory)
        if reasoning_effort is not None:
            try:
                levels = catalog.normalized_thinking_levels(entry)
            except ValueError as exc:
                raise ProfileError(422, "invalid_profile_route", f"Route target '{model}' has invalid thinking capabilities") from exc
            if reasoning_effort == "off":
                supported = not levels or "off" in levels
            else:
                supported = reasoning_effort in levels
            if not supported:
                raise ProfileError(
                    422,
                    "invalid_profile_manifest",
                    f"reasoning_effort default is not supported by route '{model}'",
                )
        route_limit = entry.get("max_output_tokens")
        if (
            max_output_tokens is not None
            and isinstance(route_limit, int)
            and not isinstance(route_limit, bool)
            and route_limit > 0
            and max_output_tokens > route_limit
        ):
            raise ProfileError(
                422,
                "invalid_profile_manifest",
                f"max_output_tokens default exceeds route '{model}' limit",
            )


def _binding_for(profile: dict, inventory: dict[str, dict]) -> str:
    closure = {
        role: _route_closure(model, locality=profile["locality"], inventory=inventory)
        for role, model in sorted(profile["routes"].items())
    }
    for role, spot in sorted((profile.get("spot_routes") or {}).items()):
        closure[role]["spot"] = _spot_closure(
            spot, profile["routes"][role], closure[role], locality=profile["locality"], inventory=inventory,
        )
    vision_model = profile["routes"].get("vision")
    if vision_model:
        vision_entry = _route_entry(vision_model, inventory)
        if not vision_entry.get("vision"):
            raise ProfileError(422, "invalid_profile_route", f"Vision route '{vision_model}' is not vision-capable")
    _validate_defaults_for_routes(profile, inventory)
    return hashlib.sha256(_canonical_bytes(closure)).hexdigest()


def validate_manifest(raw: object, *, accept=None) -> tuple[dict, dict[str, str]]:
    """The normalized manifest and its bindings. ``accept`` (an entry predicate, see
    ``providers.resolve_base_model``) leaves out routes the registering consumer can't use, so a
    base-model reference never binds to, say, a ChatGPT plan not granted to it."""
    if not isinstance(raw, dict):
        raise ProfileError(422, "invalid_profile_manifest", "Manifest must be an object")
    _reject_unknown(raw, _ROOT_FIELDS, "manifest")
    required = {"schema_version", "namespace", "source_revision", "profiles"}
    if required - set(raw):
        raise ProfileError(422, "invalid_profile_manifest", f"Manifest is missing: {', '.join(sorted(required - set(raw)))}")
    if raw.get("schema_version") != 1 or isinstance(raw.get("schema_version"), bool):
        raise ProfileError(422, "invalid_profile_manifest", "schema_version must be 1")
    namespace = raw.get("namespace")
    if not isinstance(namespace, str) or not _ID_RE.fullmatch(namespace):
        raise ProfileError(422, "invalid_profile_manifest", "namespace is invalid")
    source_revision = _bounded_text(raw.get("source_revision"), "source_revision", maximum=512)
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles or len(raw_profiles) > 256:
        raise ProfileError(422, "invalid_profile_manifest", "profiles must be a non-empty list")

    normalized_profiles = []
    seen: set[str] = set()
    for index, value in enumerate(raw_profiles):
        if not isinstance(value, dict):
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}] must be an object")
        _reject_unknown(value, _PROFILE_FIELDS, f"profiles[{index}]")
        missing = {"id", "locality", "credential_policy", "protocols", "routes"} - set(value)
        if missing:
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}] is missing: {', '.join(sorted(missing))}")
        profile_id = value.get("id")
        if not isinstance(profile_id, str) or profile_id.count("/") != 1:
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].id is invalid")
        owner, name = profile_id.split("/", 1)
        if owner != namespace or not _NAME_RE.fullmatch(name) or profile_id in seen:
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].id is invalid")
        seen.add(profile_id)
        locality = value.get("locality")
        credential_policy = value.get("credential_policy")
        if locality not in _LOCALITIES or credential_policy not in _CREDENTIAL_POLICIES:
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}] has an unsupported policy value")
        valid_policy = (
            locality in _LOCAL_LOCALITIES and credential_policy == "gateway_local"
        ) or (
            locality == "cloud_explicit"
            and credential_policy in {"gateway_managed", "consumer_byok"}
        )
        if not valid_policy:
            raise ProfileError(
                422,
                "invalid_profile_manifest",
                f"profiles[{index}] has an invalid locality/credential policy combination",
            )
        protocols = value.get("protocols")
        if (
            not isinstance(protocols, list) or not protocols
            or any(not isinstance(p, str) or p not in _PROTOCOLS for p in protocols)
            or len(protocols) != len(set(protocols))
        ):
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].protocols is invalid")
        routes = value.get("routes")
        if not isinstance(routes, dict):
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].routes must be an object")
        _reject_unknown(routes, _ROUTE_FIELDS, f"profiles[{index}].routes")
        if any(not isinstance(v, str) or not v for v in routes.values()):
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].routes is invalid")
        audio_protocols = [p for p in protocols if p in AUDIO_PROTOCOLS]
        if audio_protocols:
            # One audio protocol, served by its one route: never mixed with chat or other audio.
            if len(protocols) != 1:
                raise ProfileError(422, "invalid_profile_manifest",
                                   f"profiles[{index}].protocols cannot mix an audio protocol with others")
            audio_role = AUDIO_PROTOCOLS[audio_protocols[0]]
            if set(routes) != {audio_role}:
                raise ProfileError(422, "invalid_profile_manifest",
                                   f"profiles[{index}].routes must be exactly one '{audio_role}' route")
        elif "text" not in routes or not set(routes) <= _CHAT_ROUTE_FIELDS:
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].routes is invalid")
        defaults = value.get("defaults", {})
        if not isinstance(defaults, dict):
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].defaults must be an object")
        _reject_unknown(defaults, _DEFAULT_FIELDS, f"profiles[{index}].defaults")
        if "temperature" in defaults and (
            isinstance(defaults["temperature"], bool) or not isinstance(defaults["temperature"], (int, float))
            or not math.isfinite(defaults["temperature"])
        ):
            raise ProfileError(422, "invalid_profile_manifest", "temperature default must be finite")
        if "max_output_tokens" in defaults and (
            isinstance(defaults["max_output_tokens"], bool) or not isinstance(defaults["max_output_tokens"], int)
            or defaults["max_output_tokens"] <= 0
        ):
            raise ProfileError(422, "invalid_profile_manifest", "max_output_tokens default must be a positive integer")
        if "reasoning_effort" in defaults and defaults["reasoning_effort"] not in catalog.THINKING_LEVELS:
            raise ProfileError(422, "invalid_profile_manifest", "reasoning_effort default is invalid")
        prefer_spot = value.get("prefer_spot", False)
        if not isinstance(prefer_spot, bool):
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].prefer_spot must be true or false")
        if prefer_spot and locality != "cloud_explicit":
            raise ProfileError(422, "invalid_profile_manifest", f"profiles[{index}].prefer_spot needs a cloud_explicit profile")
        if audio_protocols and (defaults or prefer_spot):
            # Chat request defaults and spot tiers have no meaning for audio.
            raise ProfileError(422, "invalid_profile_manifest",
                               f"profiles[{index}] is an audio profile: defaults and prefer_spot do not apply")
        profile = {
            "id": profile_id,
            "locality": locality,
            "credential_policy": credential_policy,
            "protocols": list(protocols),
            "routes": dict(routes),
            "defaults": copy.deepcopy(defaults),
        }
        if "description" in value:
            profile["description"] = _bounded_text(value["description"], f"profiles[{index}].description", maximum=1024, required=False)
        if prefer_spot:
            profile["prefer_spot"] = True
        normalized_profiles.append(profile)

    default_profile = raw.get("default_profile")
    if default_profile is not None and default_profile not in seen:
        raise ProfileError(422, "invalid_profile_manifest", "default_profile must name a profile in this manifest")
    manifest = {
        "schema_version": 1,
        "namespace": namespace,
        "source_revision": source_revision,
        "profiles": normalized_profiles,
    }
    if default_profile is not None:
        manifest["default_profile"] = default_profile

    inventories = {modality: _inventory_by_name(modality)
                   for modality in {profile_modality(profile) for profile in normalized_profiles}}
    for profile in normalized_profiles:
        modality = profile_modality(profile)
        inventory = inventories[modality]
        for role, model in profile["routes"].items():
            # A base-model reference binds to the route available now, within the
            # profile's locality (docs/adr/0002-layered-model-catalog.md R1): for
            # trusted_local, this Mac's local route first, then a trusted peer's.
            local = profile["locality"] in _LOCAL_LOCALITIES
            route = providers.base_model_route(model, locality="local_only" if local else profile["locality"],
                                               accept=accept)
            # Peers export chat models only, so only a chat route can be a peer's.
            peer_eligible = profile["locality"] == "trusted_local" and modality == "chat"
            if route is None and peer_eligible and model not in inventory:
                peer = federation.manager().trusted_local_route(model)
                route = peer.route_id if peer is not None else None
            if route is not None:
                profile["routes"][role] = route
            _check_route_modality(profile["routes"][role], modality, inventory)
            peer = federation.manager().trusted_local_row(profile["routes"][role]) if (
                peer_eligible and profile["routes"][role] not in inventory) else None
            if peer is not None and not peer[1]:
                # Bind only a route available now; the last-known-good row is for serving through outages.
                raise ProfileError(422, "invalid_profile_route",
                                   f"Route target '{profile['routes'][role]}' is on a peer that is not reachable now")
        if profile.get("prefer_spot"):
            # Bound like the routes: the spot tiers available now. A route without one runs as named.
            spot_routes = {role: spot for role, model in sorted(profile["routes"].items())
                           if (spot := _spot_route(model, inventory)) is not None}
            if spot_routes:
                profile["spot_routes"] = spot_routes
    bindings = {profile["id"]: _binding_for(profile, inventories[profile_modality(profile)])
                for profile in normalized_profiles}
    return manifest, bindings


def _public_snapshot(record: dict) -> dict:
    manifest = record["manifest"]
    public_profiles = []
    for stored in manifest["profiles"]:
        profile = {
            "id": stored["id"],
            "locality": stored["locality"],
            "credential_policy": stored["credential_policy"],
            "executable": _profile_is_executable(stored),
            "protocols": copy.deepcopy(stored["protocols"]),
            "routes": copy.deepcopy(stored["routes"]),
            "defaults": copy.deepcopy(stored.get("defaults") or {}),
        }
        if "description" in stored:
            profile["description"] = stored["description"]
        public_profiles.append(profile)
    # Explicit projection prevents internal bindings or future storage fields
    # from accidentally becoming part of the consumer-facing contract.
    return {
        "schema_version": manifest["schema_version"],
        "namespace": manifest["namespace"],
        "source_revision": manifest["source_revision"],
        "gateway_version": record["gateway_version"],
        "registered_at": record["registered_at"],
        **({"default_profile": manifest["default_profile"]} if "default_profile" in manifest else {}),
        "profiles": public_profiles,
    }


# Localities whose models the gateway-managed local runtime keeps loaded.
_PINNED_LOCALITIES = _LOCAL_LOCALITIES


def _local_routes(namespaces: dict) -> set[str]:
    return {model for versions in namespaces.values() if versions
            for profile in versions[-1]["manifest"]["profiles"] if profile["locality"] in _PINNED_LOCALITIES
            for model in profile["routes"].values()}


def routed_models(config_path=None) -> set[str]:
    """Every model the current snapshots' profiles route to.

    Read without the profile locks: the catalog build calls this under the provider registry
    lock, which registration takes inside them. Snapshots are replaced atomically.
    """
    path = registry_path() if config_path is None else Path(config_path).parent / "consumer-profiles-registry.json"
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    namespaces = data.get("namespaces") if isinstance(data, dict) else None
    if not isinstance(namespaces, dict):
        return set()
    found = set()
    for versions in namespaces.values():
        if not isinstance(versions, list) or not versions:
            continue
        for profile in ((versions[-1].get("manifest") or {}).get("profiles") or []):
            for model in (profile.get("routes") or {}).values():
                if isinstance(model, str):
                    found.add(model)
    return found


def local_route_models() -> set[str]:
    """Models the current snapshots' local profiles route to
    (docs/adr/0003-scoped-access-and-lightweight-local-models.md section 3)."""
    with _lock, _file_lock(exclusive=False) as path:
        return _local_routes(_load(path)["namespaces"])


def register(namespace: str, raw: object, *, if_match: str | None, if_none_match: str | None,
             accept=None) -> tuple[dict, str, bool]:
    manifest, bindings = validate_manifest(raw, accept=accept)
    if manifest["namespace"] != namespace:
        raise ProfileError(422, "invalid_profile_manifest", "Path namespace must match manifest namespace")
    with _lock, _file_lock(exclusive=True) as path:
        data = _load(path)
        versions = data["namespaces"].get(namespace, [])
        current = versions[-1] if versions else None
        if current is None:
            if if_none_match is None and if_match is None:
                raise ProfileError(428, "precondition_required", "First registration requires If-None-Match: *")
            if "*" not in _etag_values(if_none_match) or if_match is not None:
                raise ProfileError(412, "precondition_failed", "Profile snapshot precondition failed")
        else:
            if if_match is None:
                if if_none_match is None:
                    raise ProfileError(428, "precondition_required", "Update requires If-Match")
                raise ProfileError(412, "precondition_failed", "Profile snapshot precondition failed")
            if not if_match_succeeds(if_match, current["etag"]):
                raise ProfileError(412, "precondition_failed", "Profile snapshot precondition failed")
            if if_none_match_matches(if_none_match, current["etag"]):
                raise ProfileError(412, "precondition_failed", "Profile snapshot precondition failed")
        manifest_digest = _digest(manifest)
        if (
            current is not None
            and current["manifest_digest"] == manifest_digest
            and current["bindings"] == bindings
        ):
            return _public_snapshot(current), current["etag"], False
        record = {
            "gateway_version": (current["gateway_version"] + 1) if current else 1,
            "registered_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "manifest_digest": manifest_digest,
            "manifest": manifest,
            "bindings": bindings,
        }
        record["etag"] = _etag(_public_snapshot(record))
        from src import local_runtime  # local_runtime imports this module lazily

        pinned = _local_routes({**data["namespaces"], namespace: [record]})
        if not pinned <= _local_routes(data["namespaces"]):  # only adding a pin can exceed the budget
            try:
                error = local_runtime.pin_budget_error(pinned)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                # The budget protects latency, not access: an unreadable runtime skips it.
                log.warning("local AI pin budget not checked: %s", local_runtime.safe_message(exc))
                error = None
            if error:
                raise ProfileError(409, "local_memory_exceeded", error)
        versions.append(record)
        data["namespaces"][namespace] = versions
        if len(_canonical_bytes(versions)) > _MAX_NAMESPACE_BYTES:
            raise ProfileError(413, "profile_history_too_large", "Profile namespace history exceeds its storage quota")
        if len(_canonical_bytes(data)) > _MAX_REGISTRY_BYTES:
            raise ProfileError(413, "profile_registry_too_large", "Profile registry exceeds its storage quota")
        _write_atomic(path, data)
        return _public_snapshot(record), record["etag"], True


def get_snapshot(namespace: str, version: int | None = None) -> tuple[dict, str]:
    with _lock, _file_lock(exclusive=False) as path:
        data = _load(path)
        versions = data["namespaces"].get(namespace, [])
        if not versions:
            raise ProfileError(404, "profile_not_found", "Profile namespace not found")
        if version is None:
            record = versions[-1]
        else:
            record = next((item for item in versions if item.get("gateway_version") == version), None)
            if record is None:
                raise ProfileError(404, "profile_not_found", "Profile snapshot version not found")
        return _public_snapshot(record), record["etag"]


def cache_control(*, immutable: bool) -> str:
    return _CACHE_IMMUTABLE if immutable else _CACHE_LATEST


def _etag_values(header: str | None) -> list[str]:
    if not header:
        return []
    return [value.strip() for value in header.split(",") if value.strip()]


def if_match_succeeds(header: str | None, current: str) -> bool:
    values = _etag_values(header)
    return "*" in values or current in values


def if_none_match_matches(header: str | None, current: str) -> bool:
    current_weak = current.removeprefix("W/")
    for value in _etag_values(header):
        if value == "*" or value.removeprefix("W/") == current_weak:
            return True
    return False


def _executable_profile(data: dict, namespace: str, profile_id: str, protocol: str) -> tuple[dict, dict]:
    """The latest snapshot record in registry ``data`` and its profile ``profile_id``, when that
    profile is enabled for ``protocol`` and executable."""
    versions = data["namespaces"].get(namespace, [])
    if not versions:
        raise ProfileError(404, "profile_not_found", "Profile namespace not found")
    record = versions[-1]
    profile = next((item for item in record["manifest"]["profiles"] if item["id"] == profile_id), None)
    if profile is None:
        raise ProfileError(404, "profile_not_found", "Profile not found")
    if protocol not in profile["protocols"]:
        raise ProfileError(403, "profile_protocol_denied", "Profile is not enabled for this protocol")
    if not _profile_is_executable(profile):
        raise ProfileError(403, "profile_execution_unavailable", "Profile execution is unavailable for this policy")
    return record, profile


def _check_live_binding(profile: dict, record: dict, profile_id: str) -> None:
    """Refuse a profile whose routes no longer bind as they did at registration."""
    try:
        live_binding = _binding_for(profile, _inventory_by_name(profile_modality(profile)))
    except ProfileError as exc:
        raise ProfileError(409, "profile_binding_changed", "Profile route binding changed; re-register the profile") from exc
    if live_binding != record["bindings"].get(profile_id):
        raise ProfileError(409, "profile_binding_changed", "Profile route binding changed; re-register the profile")


def resolve_audio_profile(selector: object, *, modality: str, principal) -> ExecutionProfile:
    """Bind ``profile:<ns>/<name>`` to its ``modality`` (``stt`` or ``tts``) route, with the
    checks a chat profile gets: a consumer ``principal`` (required: None is refused, never
    skipped) with the namespace and ``profiles:invoke`` permission, the protocol, the
    locality/credential policy and the live endpoint binding."""
    protocol = next((name for name, role in AUDIO_PROTOCOLS.items() if role == modality), None)
    if protocol is None:
        raise ValueError(f"not an audio modality: {modality!r}")
    if principal is None:
        raise ProfileError(401, "consumer_credential_required", "A consumer credential is required for profile invocation")
    namespace, profile_id = parse_selector(selector)
    if namespace not in principal.namespaces or "profiles:invoke" not in principal.permissions:
        raise ProfileError(403, "profile_access_denied", "Consumer principal is not authorized for this profile")
    with _lock, _file_lock(exclusive=False) as path:
        record, profile = _executable_profile(_load(path), namespace, profile_id, protocol)
        model = profile["routes"][modality]
        _check_live_binding(profile, record, profile_id)
        if providers.resolve(model) is None:
            raise ProfileError(503, "profile_route_unavailable", "Profile route is unavailable")
        return ExecutionProfile(
            selector=str(selector),
            profile_id=profile_id,
            namespace=namespace,
            gateway_version=record["gateway_version"],
            model=model,
            defaults={},
            locality=profile["locality"],
        )


def resolve_execution(selector: object, *, protocol: str, has_image: bool) -> ExecutionProfile:
    namespace, profile_id = parse_selector(selector)
    with _lock, _file_lock(exclusive=False) as path:
        record, profile = _executable_profile(_load(path), namespace, profile_id, protocol)
        # Without a vision route, images go to the text route, which receives
        # a note in place of each image when it is text-only.
        role = "vision" if has_image and "vision" in profile["routes"] else "text"
        model = profile["routes"][role]
        spot = (profile.get("spot_routes") or {}).get(role)
        _check_live_binding(profile, record, profile_id)
        peer = federation.manager().trusted_local_row(model) if profile["locality"] == "trusted_local" else None
        if not (peer[1] if peer is not None else providers.resolve(model)):
            availability = providers.model_availability(model) if peer is None else {}
            if availability.get("reason") == "chatgpt_signed_out":
                raise ProfileError(503, "chatgpt_signed_out", availability["message"])
            raise ProfileError(503, "profile_route_unavailable", "Profile route is unavailable")
        # prefer_spot: run the spot tier (resolvable: the binding check above resolved it) first;
        # the request falls back to the route itself when spot has no capacity (src/upstream.py).
        fallback_model = model if spot else None
        return ExecutionProfile(
            selector=str(selector),
            profile_id=profile_id,
            namespace=namespace,
            gateway_version=record["gateway_version"],
            model=spot if fallback_model else model,
            defaults=copy.deepcopy(profile.get("defaults") or {}),
            locality=profile["locality"],
            fallback_model=fallback_model,
        )
