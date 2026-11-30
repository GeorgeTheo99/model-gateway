"""Tests for src.catalog — the shared catalog merge.

Validates that the generator and the router share one merge, that overlay wins
on id clash, that the synonym table stays in sync with src.providers, and that
GGUF/llama.cpp entries are skipped by default.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import catalog


def _write_model_info(path, llm, **extra):
    doc = {"llm": llm}
    doc.update(extra)
    path.write_text(json.dumps(doc))


def test_catalog_rejects_malformed_model_entries_and_overlays(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, ["not-a-model"])
    with pytest.raises(ValueError, match="entries must be objects"):
        catalog.load_catalog_entries(mi)

    mi.write_text(json.dumps({"llm": {}}))
    with pytest.raises(ValueError, match="llm must be a list"):
        catalog.load_catalog_entries(mi)

    _write_model_info(mi, [{}])
    with pytest.raises(ValueError, match="routable identifier"):
        catalog.load_catalog_entries(mi)

    _write_model_info(mi, [{"name": {"bad": "id"}, "provider": "openai"}])
    with pytest.raises(ValueError, match="name must be a string"):
        catalog.load_catalog_entries(mi)

    _write_model_info(mi, [{"name": "bad-alternates", "provider": "openai", "alternate_ids": ["ok", 7]}])
    with pytest.raises(ValueError, match="alternate_ids must contain only strings"):
        catalog.load_catalog_entries(mi)

    _write_model_info(mi, [])
    with pytest.raises(ValueError, match="effective model catalog is empty"):
        catalog.load_catalog_entries(mi, require_nonempty=True)

    _write_model_info(mi, [{"name": "valid", "provider": "openai"}])
    cfg = tmp_path / "config.yaml"
    cfg.write_text("models: not-a-list\n")
    with pytest.raises(ValueError, match="overlay must be a list"):
        catalog.load_catalog_entries(mi, cfg)
    cfg.write_text("models: {}\n")
    with pytest.raises(ValueError, match="overlay must be a list"):
        catalog.load_catalog_entries(mi, cfg)
    with pytest.raises(ValueError, match="overlay entries must be objects"):
        catalog.load_catalog_entries(mi, overlay=["not-a-model"])


def test_overlay_empty_when_no_config(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "a", "alias": "a", "provider": "openrouter"}])
    entries = catalog.load_catalog_entries(mi, tmp_path / "missing.yaml")
    assert [e["name"] for e in entries] == ["a"]


def test_base_catalog_rejects_duplicate_routable_ids(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [
        {"name": "first", "alias": "shared", "provider": "openai"},
        {"name": "second", "provider_model_id": "shared", "provider": "openai"},
    ])
    with pytest.raises(ValueError, match="collides between 'first' and 'second'"):
        catalog.load_catalog_entries(mi)


def test_merge_overlay_wins_on_name_clash(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "model-v1", "alias": "model-old", "provider": "zai", "context": 1000}])
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "models:\n  - name: model-v1\n    alias: model-new\n    provider: fireworks\n    context: 2000\n"
    )
    entries = catalog.load_catalog_entries(mi, cfg)
    # Overlay wins: single entry, overlay fields.
    assert len(entries) == 1
    assert entries[0]["name"] == "model-v1"
    assert entries[0]["alias"] == "model-new"
    assert entries[0]["provider"] == "fireworks"
    assert entries[0]["context"] == 2000


def test_merge_overlay_inherits_omitted_capabilities(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(
        mi,
        [{"name": "gpt-vision", "alias": "gv", "provider": "openai", "vision": True, "context": 1000}],
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text("models:\n  - name: gpt-vision\n    provider: databricks\n    context: 2000\n")
    entry = catalog.load_catalog_entries(mi, cfg)[0]
    assert entry["provider"] == "databricks"
    assert entry["context"] == 2000
    assert entry["vision"] is True
    assert entry["alias"] == "gv"


def test_overlay_thinking_mode_change_reinfers_levels_when_omitted(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "model", "provider": "openai", "thinking": "optional"}])
    entry = catalog.load_catalog_entries(
        mi, overlay=[{"name": "model", "thinking": "always"}],
    )[0]
    assert entry["thinking_levels"] == list(catalog.ENABLED_THINKING_LEVELS)


def test_merge_overlay_evicts_all_ids_of_replaced_entry(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(
        mi,
        [{"name": "model-v1", "alias": "model-old", "provider_model_id": "upstream-old", "provider": "zai"}],
    )
    cfg = tmp_path / "config.yaml"
    # Overlay claims only the name; the catalog entry's alias/provider_model_id
    # must be evicted so the old alias doesn't linger pointing at the old entry.
    cfg.write_text("models:\n  - name: model-v1\n    alias: model-new\n    provider: fireworks\n")
    entries = catalog.load_catalog_entries(mi, cfg)
    assert len(entries) == 1
    assert entries[0]["alias"] == "model-new"
    # The old alias must not produce a second entry.
    names = [e["name"] for e in entries]
    assert names == ["model-v1"]


def test_overlay_same_name_inherits_when_other_ids_collide(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(
        mi,
        [
            {"name": "new-model", "alias": "new", "provider": "openai", "vision": True},
            {"name": "old-model", "alias": "old", "alternate_ids": ["shared"], "provider": "openai"},
        ],
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "models:\n  - name: new-model\n    alias: shared\n    provider: databricks\n"
    )
    entries = catalog.load_catalog_entries(mi, cfg)
    assert [e["name"] for e in entries] == ["new-model"]
    assert entries[0]["vision"] is True
    assert entries[0]["alias"] == "shared"


def test_overlay_ambiguous_multi_collision_without_name_match_fails(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(
        mi,
        [
            {"name": "first", "alias": "first-alias", "provider": "openai", "vision": True},
            {"name": "second", "provider_model_id": "second-upstream", "provider": "openai"},
        ],
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "models:\n  - name: replacement\n    alias: first-alias\n"
        "    provider_model_id: second-upstream\n    provider: databricks\n"
    )
    with pytest.raises(ValueError, match="ambiguously collides"):
        catalog.load_catalog_entries(mi, cfg)


def test_overlay_only_entry_added(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "a", "alias": "a", "provider": "openrouter"}])
    cfg = tmp_path / "config.yaml"
    cfg.write_text("models:\n  - name: b\n    alias: b\n    provider: openrouter\n")
    entries = catalog.load_catalog_entries(mi, cfg)
    assert [e["name"] for e in entries] == ["a", "b"]


def test_retired_gguf_skipped_by_default(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(
        mi,
        [
            {"name": "gguf-one", "alias": "ggufone", "provider": "gguf"},
            {"name": "mlx-one", "alias": "mlxone", "provider": "local"},
        ],
    )
    entries = catalog.load_catalog_entries(mi)
    assert [e["name"] for e in entries] == ["mlx-one"]
    all_entries = catalog.load_catalog_entries(mi, include_retired=True)
    assert [e["name"] for e in all_entries] == ["gguf-one", "mlx-one"]


def test_provider_canonicalization(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(
        mi,
        [
            {"name": "local-one", "alias": "lone", "provider": "local"},
            {"name": "claude-one", "alias": "cone", "provider": "claude"},
        ],
    )
    entries = {e["name"]: e for e in catalog.load_catalog_entries(mi)}
    assert entries["local-one"]["provider"] == "omlx"
    assert entries["claude-one"]["provider"] == "anthropic"


def test_pricing_policy_accepts_local_unmetered_and_metered_cloud(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [
        {"name": "local", "provider": "omlx", "pricing_status": "unmetered"},
        {"name": "cloud", "provider": "openai", "pricing": {"input": 1.0, "output": 2.0}},
    ])
    entries = catalog.load_catalog_entries(mi)
    assert [catalog.validate_pricing_policy(entry) for entry in entries] == ["unmetered", "metered"]


def test_pricing_policy_rejects_nonfinite_rates(tmp_path):
    mi = tmp_path / "model-info.json"
    for value in (float("nan"), float("inf"), float("-inf")):
        _write_model_info(mi, [{
            "name": "bad-price", "provider": "openai",
            "pricing": {"input": value, "output": 2.0},
        }])
        with pytest.raises(ValueError, match="finite non-negative"):
            catalog.load_catalog_entries(mi)


def test_pricing_long_context_tier_validation():
    base = {"input": 1.0, "output": 2.0, "cache_read": 0.1}
    tier = {"above_prompt_tokens": 272_000, "input": 2.0, "output": 3.0, "cache_read": 0.2}
    assert catalog.pricing_problem({**base, "long_context": tier}) is None
    for bad, message in (
        ("x", "must be an object"),
        ({**tier, "above_prompt_tokens": 0}, "positive integer"),
        ({**tier, "above_prompt_tokens": True}, "positive integer"),
        ({k: v for k, v in tier.items() if k != "cache_read"}, "exactly the base classes"),
        ({**tier, "cache_write": 1.0}, "exactly the base classes"),
        ({**tier, "output": -1}, "finite non-negative"),
    ):
        assert message in catalog.pricing_problem({**base, "long_context": bad})


def test_pricing_policy_rejects_cloud_unmetered_and_conflicts(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "cloud", "provider": "openai", "pricing_status": "unmetered"}])
    with pytest.raises(ValueError, match="only valid for local"):
        catalog.load_catalog_entries(mi)

    _write_model_info(mi, [{
        "name": "local", "provider": "omlx", "pricing_status": "unmetered",
        "pricing": {"input": 0, "output": 0},
    }])
    with pytest.raises(ValueError, match="cannot combine"):
        catalog.load_catalog_entries(mi)

    _write_model_info(mi, [{
        "name": "pooled-local", "provider": "omlx", "pool": "cloud-pool",
        "pricing_status": "unmetered",
    }])
    with pytest.raises(ValueError, match="cannot use a provider pool"):
        catalog.load_catalog_entries(mi)


def test_cloud_overlay_must_clear_inherited_unmetered_marker(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "local", "provider": "omlx", "pricing_status": "unmetered"}])
    cfg = tmp_path / "config.yaml"
    cfg.write_text("models:\n  - name: local\n    provider: openai\n")
    with pytest.raises(ValueError, match="only valid for local"):
        catalog.load_catalog_entries(mi, cfg)

    cfg.write_text("models:\n  - name: local\n    provider: openai\n    pricing_status: null\n")
    assert catalog.load_catalog_entries(mi, cfg)[0]["provider"] == "openai"


def test_thinking_levels_are_validated_and_inferred_per_model(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [
        {"name": "none", "provider": "openai"},
        {"name": "optional", "provider": "openai", "thinking": "optional"},
        {"name": "always", "provider": "openai", "thinking": "always"},
        {
            "name": "max-only", "provider": "moonshot", "thinking": "always",
            "thinking_levels": ["max"],
        },
    ])
    entries = {entry["name"]: entry for entry in catalog.load_catalog_entries(mi)}
    assert entries["none"].get("thinking", "") == ""
    assert entries["none"]["thinking_levels"] == []
    assert entries["optional"]["thinking_levels"] == list(catalog.THINKING_LEVELS)
    assert entries["always"]["thinking_levels"] == list(catalog.ENABLED_THINKING_LEVELS)
    assert entries["max-only"]["thinking_levels"] == ["max"]

    for bad, message in [
        ({"thinking": "always", "thinking_levels": ["off", "high"]}, "supports off only"),
        ({"thinking": "optional", "thinking_levels": ["turbo"]}, "unknown thinking level"),
        ({"thinking_levels": ["high"]}, "without thinking"),
    ]:
        _write_model_info(mi, [{"name": "bad", "provider": "openai", **bad}])
        with pytest.raises(ValueError, match=message):
            catalog.load_catalog_entries(mi)


@pytest.mark.parametrize("legacy_mode", ["never", None])
def test_legacy_no_thinking_modes_are_canonicalized(tmp_path, legacy_mode):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{
        "name": "legacy", "provider": "openai", "thinking": legacy_mode,
    }])

    entry = catalog.load_catalog_entries(mi)[0]
    assert entry["thinking"] == ""
    assert entry["thinking_levels"] == []


def test_committed_kimi_onboarding_profile_routes_to_fireworks_with_stable_pi_id():
    from src.onboarding import load_profile

    path = Path(__file__).resolve().parents[1] / "config" / "onboarding" / "fireworks-kimi-k3.yaml"
    entries = {entry["name"]: entry for entry in load_profile(path)["models"]}
    kimi = entries["kimi-k3"]
    assert kimi["provider"] == "fireworks"
    assert kimi["provider_model_id"] == "accounts/fireworks/models/kimi-k3"
    assert kimi["thinking"] == "always"
    assert kimi["thinking_levels"] == ["low", "high", "max"]
    assert kimi["thinking_format"] == "kimi"
    assert "quirks" not in kimi
    assert kimi["pi"]["id"] == "kimi-k3"


def test_committed_kimi_moonshot_rollback_has_no_stale_retirement():
    from src.onboarding import load_profile

    path = Path(__file__).resolve().parents[1] / "config" / "onboarding" / "moonshot-kimi-k3-rollback.yaml"
    profile = load_profile(path)
    kimi = profile["models"][0]
    assert kimi["provider"] == "moonshot"
    assert kimi["provider_model_id"] == "kimi-k3"
    assert (kimi["thinking_levels"], kimi["thinking_format"]) == (["low", "high", "max"], "kimi")
    assert profile.get("retire", {}).get("models", []) == []


def test_committed_kimi_k31_pro_profile_routes_to_moonshot_as_its_own_model():
    from src.onboarding import load_profile

    path = Path(__file__).resolve().parents[1] / "config" / "onboarding" / "moonshot-kimi-k3.1-pro.yaml"
    profile = load_profile(path)
    kimi = profile["models"][0]
    assert profile["auto_add"] is True
    assert kimi["provider"] == "moonshot"
    assert kimi["provider_model_id"] == "kimi-k3.1-pro"
    # Its own base model, so clients list it beside Kimi K3 rather than as another route to it.
    assert (kimi["family"], kimi["base_model"]) == ("kimi", "kimi-k3.1-pro")
    assert (kimi["thinking_levels"], kimi["thinking_format"]) == (["low", "high", "max"], "kimi")
    assert "force_reasoning_effort_max" not in kimi["quirks"]
    assert profile.get("retire", {}).get("models", []) == []


def test_committed_fireworks_glm53_profile_uses_exact_serverless_routes():
    from src.onboarding import load_profile

    path = Path(__file__).resolve().parents[1] / "config" / "onboarding" / "fireworks-glm-5.3.yaml"
    profile = load_profile(path)
    models = {model["name"]: model for model in profile["models"]}

    full = models["glm-5.3-fw"]
    assert full["provider"] == "fireworks"
    assert full["provider_model_id"] == "accounts/fireworks/models/glm-5p3"
    assert full["alias"] == "glm53fw"
    assert full["alternate_ids"] == ["glm-5.3"]
    assert full["context"] == 1_048_576
    assert full["max_output_tokens"] == 131_072
    assert full["thinking"] == "always"
    assert full["thinking_levels"] == ["minimal", "low", "medium", "high", "xhigh", "max"]
    assert full["thinking_format"] == "openai"
    assert full["vision"] is False
    assert full["pricing"] == {"input": 1.4, "output": 4.4, "cache_read": 0.26}

    flash = models["glm-5.3-flash-fw"]
    assert flash["provider"] == "fireworks"
    assert flash["provider_model_id"] == "accounts/fireworks/models/glm-5p3-flash"
    assert flash["alias"] == "glm53flashfw"
    assert flash["alternate_ids"] == ["glm-5.3-flash"]
    assert flash["context"] == 1_048_576
    assert flash["max_output_tokens"] == 131_072
    assert flash["thinking"] == "always"
    assert flash["thinking_levels"] == ["minimal", "low", "medium", "high", "xhigh", "max"]
    assert flash["thinking_format"] == "openai"
    assert flash["vision"] is True
    assert flash["pricing"] == {"input": 0.15, "output": 0.5, "cache_read": 0.029}

    from src.profiles import _SPOT_MATCH_FIELDS

    spot = models["glm-5.3-spot-fw"]
    assert spot["provider"] == "fireworks"
    assert spot["provider_model_id"] == "accounts/fireworks/models/glm-5p3-spot"
    assert spot["alias"] == "glm53spotfw"
    assert spot["spot_of"] == "glm-5.3-fw"
    # Never a base-model answer, and a valid spot tier of the standard route.
    assert "base_model" not in spot and "alternate_ids" not in spot
    assert all(spot.get(field) == full.get(field) for field in _SPOT_MATCH_FIELDS)
    assert spot["pricing"] == {"input": 0.98, "output": 3.08, "cache_read": 0.182}
    # The key check probes the first model, which stays the standard route.
    assert profile["models"][0]["name"] == "glm-5.3-fw"
    assert flash["pi"] == {"aliases": ["glm53flash"]}

    assert profile["retire"]["models"] == [
        "glm-5.2-fw",
        "glm-5.3-zai",
        "glm-5.3-flash-zai",
    ]


def test_fable_5_explicit_levels_exclude_unsupported_values(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{
        "name": "claude-fable-5",
        "provider": "anthropic",
        "thinking": "always",
        "thinking_levels": ["low", "medium", "high", "xhigh", "max"],
    }])

    entry = catalog.load_catalog_entries(mi)[0]
    assert entry["thinking_levels"] == ["low", "medium", "high", "xhigh", "max"]
    assert "minimal" not in entry["thinking_levels"]
    assert "off" not in entry["thinking_levels"]


def test_routable_ids_includes_alternate_ids():
    ids = catalog.entry_routable_ids(
        {"name": "n", "alias": "a", "provider_model_id": "pm", "omlx_id": "omlx", "alternate_ids": ["x", "y"]}
    )
    assert ids == ["n", "a", "pm", "omlx", "x", "y"]


def test_provider_registry_rejects_empty_catalog_without_publishing(tmp_path, monkeypatch):
    import src.providers as providers

    monkeypatch.setattr(providers, "MODEL_INFO_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(providers, "_models", None)
    with pytest.raises(ValueError, match="effective model catalog is empty"):
        providers._load_models()
    assert providers._models is None


def test_explicitly_empty_catalog_is_allowed_only_with_the_marker(tmp_path, monkeypatch):
    import src.providers as providers

    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [], allow_empty=True)
    assert catalog.load_catalog_entries(mi, require_nonempty=True) == []
    monkeypatch.setattr(providers, "MODEL_INFO_PATH", mi)
    monkeypatch.setattr(providers, "_models", None)
    assert providers._load_models() == {}

    for marker in (False, "true", 1):
        _write_model_info(mi, [], allow_empty=marker)
        with pytest.raises(ValueError, match="effective model catalog is empty"):
            catalog.load_catalog_entries(mi, require_nonempty=True)


def test_routable_ids_match_providers_module():
    """catalog and providers share the same routable-id logic (providers delegates)."""
    import src.providers as providers

    sample = {"name": "n", "alias": "a", "provider_model_id": "p", "omlx_id": "o", "alternate_ids": ["x"]}
    assert catalog.entry_routable_ids(sample) == providers._entry_routable_ids(sample)
    assert catalog.canonical_provider("claude") == providers._canonical_provider("claude")
    assert catalog.canonical_provider("local") == providers._canonical_provider("local")


def test_load_model_info_document(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [], routing_profiles={"x": 1}, model_presets={"y": 2})
    doc = catalog.load_model_info_document(mi)
    assert doc["routing_profiles"] == {"x": 1}
    assert doc["model_presets"] == {"y": 2}
    assert catalog.load_model_info_document(tmp_path / "missing.json") == {}


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"display_name": ""}, "display_name must be printable"),
        ({"display_name": "x" * 81}, "display_name must be printable"),
        ({"display_name": "bad\nname"}, "display_name must be printable"),
        ({"zdr": "yes"}, "zdr must be true or false"),
        ({"quirks": ["openrouter_zdr"]}, "requires zdr: true"),
        ({"quirks": ["openrouter_zdr"], "zdr": False}, "requires zdr: true"),
        ({"quirks": ["openrouter_ai_studio_flex"], "zdr": True}, "takes no zdr"),
        ({"quirks": ["openrouter_zdr", "openrouter_ai_studio_flex"], "zdr": True}, "takes no zdr"),
        ({"family": "claude"}, "family and base_model must be set together"),
        ({"base_model": "claude-opus-5.5"}, "family and base_model must be set together"),
        ({"family": "Claude", "base_model": "claude-opus-5.5"}, "family must be 1-64 lowercase"),
        ({"family": "claude", "base_model": "claude opus"}, "base_model must be 1-64 lowercase"),
        ({"family": "claude", "base_model": 5}, "base_model must be 1-64 lowercase"),
    ],
)
def test_catalog_rejects_invalid_client_metadata(tmp_path, fields, message):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{"name": "m", "provider": "openrouter", "provider_model_id": "x/m", **fields}])
    with pytest.raises(ValueError, match=message):
        catalog.load_catalog_entries(mi)


def test_catalog_accepts_client_metadata(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{
        "name": "m", "provider": "openrouter", "provider_model_id": "x/m",
        "display_name": "Model M", "zdr": True, "quirks": ["openrouter_zdr"],
    }])
    [entry] = catalog.load_catalog_entries(mi)
    assert entry["display_name"] == "Model M" and entry["zdr"] is True


def test_catalog_accepts_route_grouping(tmp_path):
    mi = tmp_path / "model-info.json"
    _write_model_info(mi, [{
        "name": "m-or", "provider": "openrouter", "provider_model_id": "x/m",
        "family": "claude", "base_model": "claude-opus-5.5",
    }])
    [entry] = catalog.load_catalog_entries(mi)
    assert (entry["family"], entry["base_model"]) == ("claude", "claude-opus-5.5")
