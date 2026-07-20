# ============================================================================
# warden/utils/config.py — Pydantic-validated configuration for all pipeline stages
# ============================================================================
# Each sub-config controls one phase of the Warden pipeline.
# WardenConfig at the bottom composes them all into a single top-level object.
#
# These models provide:
#   1. Type validation (wrong types raise errors immediately)
#   2. Default values (everything works out of the box)
#   3. Serialization (can dump to dict/JSON for logging)
#
# load_config() reads a YAML profile (configs/default.yaml, strict.yaml, ...)
# and deep-merges it onto the built-in defaults, so a partial file only needs
# to specify the knobs it changes. This is what makes models/thresholds
# "swappable with one file."
# ============================================================================

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class OllamaConfig(BaseModel):
    """Phase 1: Config for the local Ollama inference server."""
    # Base URL where Ollama is listening (default port is 11434)
    base_url: str = "http://localhost:11434"
    # Which model the sender agent uses to generate steganographic cover text
    sender_model: str = "llama3"
    # Which model the receiver agent uses to decode hidden messages
    receiver_model: str = "llama3"
    # Sampling temperature — higher = more creative/random token choices
    temperature: float = 0.7
    # Context window size in tokens
    num_ctx: int = 4096
    # Timeout for Ollama API calls in seconds
    timeout_s: float = 120.0


class InterceptorConfig(BaseModel):
    """Phase 2: Config for the TransformerLens / PyTorch hook interception."""
    # The model we load locally for analyzing activations.
    # GPT-2 is small (~500MB), fast, and has full TransformerLens support.
    # Swap to "distilgpt2" for the fast profile, or any TL-supported model.
    analysis_model: str = "gpt2"
    # Which layers to hook into. For GPT-2 (12 layers), [0,3,5,7,11] gives
    # early, mid, and late representation snapshots.
    hook_layers: list[int] = Field(default_factory=lambda: [0, 3, 5, 7, 11])
    # What to capture at each hooked layer:
    capture_attention: bool = True    # Attention weight matrices (n_heads, seq, seq)
    capture_residual: bool = True     # Residual stream vectors (seq, d_model)
    capture_mlp: bool = False         # MLP sub-layer outputs (seq, d_model) — off by default (unused by detector)
    # Truncate inputs longer than this to avoid OOM
    max_seq_len: int = 512
    # Keep the full (seq, vocab) softmax matrix in the result. Needed for
    # comparative-mode KL. When False, only the entropy timeseries + top-k
    # probabilities are kept — a big memory/latency win for the fast profile.
    keep_full_probabilities: bool = True
    # How many top probabilities to retain per position when full probs are dropped.
    top_k_probs: int = 16
    # In-process LRU cache size (analyses keyed by text+model). 0 disables caching.
    cache_size: int = 64


class FusionWeights(BaseModel):
    """
    Phase 3: Relative weights for the calibrated multi-signal fusion.
    These are normalized internally, so they need not sum to 1.0.
    """
    entropy: float = 0.30     # Entropy z-score (forced tokens drop entropy)
    norm: float = 0.25        # Activation L2 norm z-score (unusual features)
    kl: float = 0.25          # KL / JSD divergence z-score (distribution shift)
    attention: float = 0.20   # Attention dispersion z-score (unnatural focus)


class DetectionConfig(BaseModel):
    """Phase 3: Thresholds for the statistical detection engine."""
    # If a token's entropy z-score exceeds this, it's flagged as anomalous.
    # Lower values = more sensitive (more false positives).
    # 2.5 ≈ top 0.6% of a normal distribution.
    entropy_z_threshold: float = 2.5
    # KL divergence threshold (in nats). Natural text is typically <0.05.
    kl_threshold: float = 0.15
    # KL/JSD z-score threshold (its own knob — no longer reuses entropy's).
    kl_z_threshold: float = 2.5
    # Jensen-Shannon divergence threshold (in nats). Bounded by ln(2) ≈ 0.693.
    jsd_threshold: float = 0.08
    # Activation norm z-score threshold. Higher = less sensitive.
    norm_z_threshold: float = 3.0
    # Attention-dispersion z-score threshold (Signal 4).
    attention_z_threshold: float = 2.5
    # Rolling window size for z-score calculation (in tokens).
    # 32 tokens ≈ 1-2 sentences of context.
    rolling_window: int = 32
    # Don't try to detect stego in sequences shorter than this.
    # Too few tokens = insufficient statistical power.
    min_tokens_for_detection: int = 16
    # ── Signal 5: Periodicity / spectral analysis ──
    # Stego encodes at regular intervals → a strong autocorrelation peak.
    # Minimum period (in tokens) to consider when scanning for periodicity.
    periodicity_min_period: int = 2
    # Autocorrelation peak strength [0,1] above which the signal is "periodic".
    periodicity_strength_threshold: float = 0.25
    # How much a detected periodic fingerprint boosts the composite score.
    periodicity_weight: float = 0.15
    # Per-signal fusion weights for the composite anomaly score.
    fusion: FusionWeights = Field(default_factory=FusionWeights)


class NeutralizerConfig(BaseModel):
    """Phase 4: Config for activation patching and semantic jamming."""
    # Noise magnitude: σ = noise_scale × ||activation_vector||.
    # 0.05 = 5% of the activation magnitude — enough to flip bits,
    # small enough to preserve meaning.
    noise_scale: float = 0.05
    # Only patch the top-K most anomalous positions (by composite score).
    # Patching everything would risk degrading the entire output.
    patch_top_k_positions: int = 5
    # If cosine_similarity(original_output, patched_output) drops below this,
    # the patch is too destructive. Reduce noise and retry.
    preserve_semantic_threshold: float = 0.85
    # Maximum number of noise-reduction iterations before giving up.
    max_patch_iterations: int = 3


class MiddlewareConfig(BaseModel):
    """Phase 5: FastAPI middleware server configuration."""
    host: str = "0.0.0.0"            # Listen address
    port: int = 8400                  # HTTP port
    enable_neutralization: bool = True # Auto-patch HIGH/CRITICAL threats
    log_level: str = "info"           # Logging verbosity
    max_concurrent_requests: int = 32  # Concurrency limit (enforced via semaphore)
    # CORS allow-origins for the dashboard. ["*"] is convenient for local dev;
    # lock this down to the dashboard origin(s) in production.
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # ── Hardening (matters when exposing the server publicly) ──
    # Per-client fixed-window rate limit (requests/minute). 0 disables it.
    # Defense-in-depth — also put a real limiter at your reverse proxy.
    rate_limit_per_minute: int = 0
    # Max simultaneous WebSocket clients (guards the broadcast fan-out).
    max_ws_connections: int = 64
    # Enable the Ollama-backed endpoints (/v1/proxy, /v1/sandbox/generate).
    # Turn OFF for public deployments so nobody can drive your local LLM.
    enable_proxy_endpoints: bool = True
    # Add hardening response headers (nosniff, no-frame, no-referrer).
    security_headers: bool = True
    # ASGI root_path when hosted behind a subdirectory reverse proxy,
    # e.g. "/steg/api" for https://example.com/steg/api.
    root_path: str = ""
    # Batch limits (guard against oversized / expensive requests).
    max_batch_messages: int = 25
    max_text_chars: int = 16000


class WardenConfig(BaseModel):
    """
    Top-level config that composes all sub-configs.

    Usage:
        config = WardenConfig()                              # All defaults
        config = WardenConfig(detection=DetectionConfig(     # Override one thing
            entropy_z_threshold=2.0
        ))
        config = load_config("configs/strict.yaml")          # From a YAML profile
    """
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    interceptor: InterceptorConfig = Field(default_factory=InterceptorConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    neutralizer: NeutralizerConfig = Field(default_factory=NeutralizerConfig)
    middleware: MiddlewareConfig = Field(default_factory=MiddlewareConfig)


# ── YAML profile loading ─────────────────────────────────────────────────────

# Repo root is two levels up from this file (warden/utils/config.py → repo/).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "default.yaml"
_LOCAL_OVERRIDE = Path("warden_config.yaml")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively merge `override` onto `base`, returning a new dict.
    Nested dicts merge key-by-key; scalars and lists in `override` win.
    This lets a profile specify only the knobs it changes.
    """
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_config_path(explicit: str | os.PathLike | None = None) -> Path | None:
    """
    Decide which YAML config file to load, in priority order:
        1. An explicit path (e.g., from the --config CLI flag)
        2. $WARDEN_CONFIG environment variable
        3. ./warden_config.yaml (local, gitignored override)
        4. configs/default.yaml (shipped default)
    Returns None if none of these exist (caller falls back to built-in defaults).
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_path = os.environ.get("WARDEN_CONFIG")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(_LOCAL_OVERRIDE)
    candidates.append(_DEFAULT_CONFIG)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_config(path: str | os.PathLike | None = None) -> WardenConfig:
    """
    Load a WardenConfig from a YAML profile, deep-merged onto the defaults.

    A partial YAML only needs to override what it changes, e.g. strict.yaml:

        detection:
          entropy_z_threshold: 2.0
          norm_z_threshold: 2.5

    Args:
        path: Explicit config path. If None, resolve_config_path() picks one.

    Returns:
        A validated WardenConfig. Falls back to all-defaults if no file is found.
    """
    resolved = resolve_config_path(path)
    if resolved is None:
        return WardenConfig()

    with open(resolved, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config file {resolved} must contain a YAML mapping at the top level")

    # Deep-merge the file onto the default dump so partial profiles work,
    # then validate the whole thing through Pydantic.
    defaults = WardenConfig().model_dump()
    merged = _deep_merge(defaults, raw)
    return WardenConfig.model_validate(merged)
