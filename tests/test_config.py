# ============================================================================
# tests/test_config.py — YAML config loading, deep-merge, and profile swapping
# ============================================================================

import textwrap

import pytest

from warden.utils.config import (
    DetectionConfig,
    WardenConfig,
    load_config,
    resolve_config_path,
)


def test_defaults_are_valid():
    cfg = WardenConfig()
    assert cfg.detection.entropy_z_threshold == 2.5
    assert cfg.detection.kl_z_threshold == 2.5          # its own knob now
    assert cfg.detection.fusion.entropy > 0
    assert cfg.interceptor.analysis_model == "gpt2"


def test_load_shipped_default():
    """configs/default.yaml must parse and validate cleanly."""
    default_path = resolve_config_path()
    assert default_path is not None and default_path.name == "default.yaml"
    cfg = load_config(str(default_path))
    assert cfg.middleware.port == 8400
    assert cfg.detection.fusion.attention == pytest.approx(0.20)


def test_partial_profile_deep_merges(tmp_path):
    """A partial YAML overrides only its keys; the rest inherit from defaults."""
    profile = tmp_path / "tiny.yaml"
    profile.write_text(textwrap.dedent("""
        detection:
          entropy_z_threshold: 1.5
          fusion:
            attention: 0.5
    """), encoding="utf-8")

    cfg = load_config(str(profile))
    # Overridden:
    assert cfg.detection.entropy_z_threshold == 1.5
    assert cfg.detection.fusion.attention == 0.5
    # Inherited (not mentioned in the profile):
    assert cfg.detection.norm_z_threshold == DetectionConfig().norm_z_threshold
    assert cfg.detection.fusion.entropy == 0.30
    assert cfg.interceptor.analysis_model == "gpt2"


def test_env_var_resolution(tmp_path, monkeypatch):
    profile = tmp_path / "env.yaml"
    profile.write_text("middleware:\n  port: 9999\n", encoding="utf-8")
    monkeypatch.setenv("WARDEN_CONFIG", str(profile))

    # No explicit path → resolver falls back to $WARDEN_CONFIG.
    assert resolve_config_path() == profile
    assert load_config().middleware.port == 9999


def test_profiles_swap_thresholds():
    """strict < lenient on sensitivity (lower threshold = stricter)."""
    configs_dir = resolve_config_path().parent  # .../configs (from default.yaml)
    strict = load_config(str(configs_dir / "strict.yaml"))
    lenient = load_config(str(configs_dir / "lenient.yaml"))
    fast = load_config(str(configs_dir / "fast.yaml"))

    assert strict.detection.entropy_z_threshold < lenient.detection.entropy_z_threshold
    # fast profile swaps the model and drops the full softmax copy.
    assert fast.interceptor.analysis_model == "distilgpt2"
    assert fast.interceptor.keep_full_probabilities is False


def test_bad_yaml_top_level_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(str(bad))
