# ============================================================================
# warden/interceptor/hooks.py — Phase 2: Forward-Pass Interception
# ============================================================================
# This is the "oscilloscope" of the Warden pipeline. We tap into the
# transformer's internal state at multiple points during a forward pass:
#
#   Input Embeddings → [Layer 0] → [Layer 1] → ... → [Layer N] → Logits
#        ↓               ↓            ↓                  ↓         ↓
#     embed_hook    residual_hooks  attn_hooks      mlp_hooks  logit_hook
#
# Each hook captures a snapshot of the activation tensor at that point, which
# feeds the Detection Engine (Phase 3) for statistical anomaly detection.
#
# TWO MODES:
#   1. TransformerLens mode (preferred) — clean named hooks
#   2. Raw PyTorch mode (fallback) — HuggingFace output_hidden_states
#
# LATENCY OPTIMIZATIONS:
#   - Entropy is computed TORCH-SIDE (log_softmax) so we never run a Python
#     per-position loop, and (in fast mode) never copy the full (seq, vocab)
#     softmax matrix to NumPy — historically the dominant cost.
#   - Results are cached by input text so repeat analyses are instant.
# ============================================================================

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from warden.utils.config import InterceptorConfig
from warden.utils.logging import log

# --- Conditional TransformerLens import ---
# TransformerLens provides clean, named hook points at every sublayer.
# If it's not installed, we fall back to raw PyTorch hooks via HuggingFace.
try:
    from transformer_lens import HookedTransformer
    HAS_TRANSFORMER_LENS = True
except ImportError:
    HAS_TRANSFORMER_LENS = False
    log.warning("interceptor.no_transformer_lens", msg="Falling back to raw PyTorch hooks")


@dataclass
class InterceptionResult:
    """
    Container for all intercepted activations from a single forward pass.

    Think of this as a "logic analyzer trace" — a complete snapshot of the
    transformer's internal state at every hooked layer. The Detection Engine
    reads these fields to compute entropy, norms, divergence, and attention
    dispersion.
    """
    # --- Per-layer activations (keyed by layer index) ---
    # Residual stream: (seq_len, d_model). Stego artifacts show as norm spikes.
    residual_stream: dict[int, np.ndarray] = field(default_factory=dict)
    # Attention patterns: (n_heads, seq_len, seq_len). Forced tokens create
    # unnatural attention concentration/dispersion (Detection Signal 4).
    attention_patterns: dict[int, np.ndarray] = field(default_factory=dict)
    # MLP outputs: (seq_len, d_model). Captured only if configured.
    mlp_outputs: dict[int, np.ndarray] = field(default_factory=dict)

    # --- Final-layer outputs ---
    # Raw logits before softmax: (seq_len, vocab_size). May be None in fast mode.
    logits: np.ndarray | None = None
    # Softmax probabilities: (seq_len, vocab_size). None when keep_full_probabilities
    # is False (fast profile) — entropy_timeseries is then the entropy source.
    probabilities: np.ndarray | None = None
    # Per-position entropy (bits), computed torch-side. Always populated.
    entropy_timeseries: np.ndarray | None = None
    # Top-k probabilities/indices per position (kept even in fast mode).
    top_k_probs: np.ndarray | None = None
    top_k_indices: np.ndarray | None = None

    # The tokenized input for reference
    input_ids: np.ndarray | None = None

    # --- Model metadata ---
    model_name: str = ""
    d_model: int = 0      # Hidden dimension (768 for GPT-2)
    n_layers: int = 0     # Total layers in the model (12 for GPT-2)
    n_heads: int = 0      # Attention heads per layer (12 for GPT-2)
    vocab_size: int = 0   # Vocabulary size (50257 for GPT-2)

    @property
    def captured_layers(self) -> list[int]:
        """Which layers have captured residual stream data."""
        return sorted(self.residual_stream.keys())


class ActivationInterceptor:
    """
    Hooks into a transformer's forward pass and captures internal states.

    Usage:
        interceptor = ActivationInterceptor(config)
        result = interceptor.intercept("The quick brown fox")
        # result.residual_stream[5] → numpy array of layer-5 activations
        # result.entropy_timeseries → per-token entropy (bits)
    """

    def __init__(self, config: InterceptorConfig | None = None):
        self.config = config or InterceptorConfig()
        self.model = None
        self.tokenizer = None  # Only used in raw PyTorch mode
        # Simple LRU cache: text → InterceptionResult (repeat analyses are free).
        self._cache: OrderedDict[str, InterceptionResult] = OrderedDict()
        self._load_model()

    def _load_model(self):
        """Load the analysis model. Prefers TransformerLens, falls back to HF."""
        model_name = self.config.analysis_model

        if HAS_TRANSFORMER_LENS:
            log.info("interceptor.load", mode="transformer_lens", model=model_name)
            self.model = HookedTransformer.from_pretrained(model_name, device="cpu")
            self._mode = "transformer_lens"
        else:
            log.info("interceptor.load", mode="pytorch_raw", model=model_name)
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                output_attentions=True,
                output_hidden_states=True,
            )
            self.model.eval()
            self._mode = "pytorch_raw"

    # ── Cache helpers ─────────────────────────────────────────────────

    def _cache_get(self, text: str) -> InterceptionResult | None:
        if self.config.cache_size <= 0:
            return None
        hit = self._cache.get(text)
        if hit is not None:
            self._cache.move_to_end(text)  # Mark as most-recently-used
        return hit

    def _cache_put(self, text: str, result: InterceptionResult) -> None:
        if self.config.cache_size <= 0:
            return
        self._cache[text] = result
        self._cache.move_to_end(text)
        while len(self._cache) > self.config.cache_size:
            self._cache.popitem(last=False)  # Evict least-recently-used

    # ── Shared logit post-processing ──────────────────────────────────

    def _finalize_logits(self, result: InterceptionResult, logits: torch.Tensor) -> None:
        """
        Compute entropy torch-side and populate the probability fields.

        `logits` is (seq_len, vocab_size). Entropy is always computed here in
        Torch (no Python loop). Full probabilities are kept only when
        keep_full_probabilities is set; otherwise we keep just the top-k.
        """
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # Entropy in bits: H = -Σ p·log2 p = -(Σ p·ln p) / ln 2
        entropy_nats = -(probs * log_probs).sum(dim=-1)
        result.entropy_timeseries = (entropy_nats / math.log(2.0)).cpu().numpy()
        result.vocab_size = int(logits.shape[-1])

        # Top-k is cheap and always useful (dashboard token inspection + fast mode).
        k = min(self.config.top_k_probs, logits.shape[-1])
        tk = torch.topk(probs, k=k, dim=-1)
        result.top_k_probs = tk.values.cpu().numpy()
        result.top_k_indices = tk.indices.cpu().numpy()

        if self.config.keep_full_probabilities:
            result.logits = logits.cpu().numpy()
            result.probabilities = probs.cpu().numpy()
        # else: leave probabilities/logits as None to save the big numpy copy.

    @torch.no_grad()
    def intercept(self, text: str) -> InterceptionResult:
        """Run a forward pass and capture all configured activation snapshots."""
        cached = self._cache_get(text)
        if cached is not None:
            log.info("interceptor.cache_hit", seq_len=len(cached.input_ids) if cached.input_ids is not None else 0)
            return cached

        if self._mode == "transformer_lens":
            result = self._intercept_transformer_lens(text)
        else:
            result = self._intercept_pytorch_raw(text)

        self._cache_put(text, result)
        return result

    def _intercept_transformer_lens(self, text: str) -> InterceptionResult:
        """TransformerLens path — uses built-in named hook points."""
        result = InterceptionResult(
            model_name=self.config.analysis_model,
            d_model=self.model.cfg.d_model,
            n_layers=self.model.cfg.n_layers,
            n_heads=self.model.cfg.n_heads,
            vocab_size=self.model.cfg.d_vocab,
        )

        tokens = self.model.to_tokens(text)
        # Cap sequence length — an unbounded input means an O(n^2) forward pass
        # (a real DoS vector when the server is public).
        if tokens.shape[1] > self.config.max_seq_len:
            tokens = tokens[:, : self.config.max_seq_len]
        result.input_ids = tokens.cpu().numpy().flatten()

        # Determine which layers to hook (clamp to actual model depth)
        hook_layers = {layer for layer in self.config.hook_layers if layer < self.model.cfg.n_layers}

        cache_dict: dict[str, torch.Tensor] = {}

        def make_hook(name: str) -> Callable:
            def hook_fn(tensor: torch.Tensor, hook) -> torch.Tensor:
                cache_dict[name] = tensor.detach().cpu()
                return tensor  # read-only pass-through
            return hook_fn

        hook_specs = []
        for layer in hook_layers:
            if self.config.capture_residual:
                hook_specs.append((f"blocks.{layer}.hook_resid_post", make_hook(f"resid_{layer}")))
            if self.config.capture_attention:
                hook_specs.append((f"blocks.{layer}.attn.hook_pattern", make_hook(f"attn_{layer}")))
            if self.config.capture_mlp:
                hook_specs.append((f"blocks.{layer}.hook_mlp_out", make_hook(f"mlp_{layer}")))

        logits = self.model.run_with_hooks(tokens, fwd_hooks=hook_specs, return_type="logits")

        for layer in hook_layers:
            if (key := f"resid_{layer}") in cache_dict:
                result.residual_stream[layer] = cache_dict[key].squeeze(0).numpy()
            if (key := f"attn_{layer}") in cache_dict:
                result.attention_patterns[layer] = cache_dict[key].squeeze(0).numpy()
            if (key := f"mlp_{layer}") in cache_dict:
                result.mlp_outputs[layer] = cache_dict[key].squeeze(0).numpy()

        self._finalize_logits(result, logits.squeeze(0))

        log.info(
            "interceptor.captured",
            layers=sorted(hook_layers),
            seq_len=int(tokens.shape[1]),
            cache_keys=len(cache_dict),
        )
        return result

    def _intercept_pytorch_raw(self, text: str) -> InterceptionResult:
        """Fallback: raw PyTorch path using HuggingFace output_hidden_states."""
        result = InterceptionResult(model_name=self.config.analysis_model)

        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len
        )
        result.input_ids = inputs["input_ids"].cpu().numpy().flatten()

        outputs = self.model(**inputs)

        if outputs.hidden_states and self.config.capture_residual:
            for layer_idx in self.config.hook_layers:
                if layer_idx < len(outputs.hidden_states):
                    result.residual_stream[layer_idx] = (
                        outputs.hidden_states[layer_idx].squeeze(0).cpu().numpy()
                    )
            result.d_model = outputs.hidden_states[0].shape[-1]
            result.n_layers = len(outputs.hidden_states) - 1

        if outputs.attentions and self.config.capture_attention:
            for layer_idx in self.config.hook_layers:
                if layer_idx < len(outputs.attentions):
                    result.attention_patterns[layer_idx] = (
                        outputs.attentions[layer_idx].squeeze(0).cpu().numpy()
                    )
            result.n_heads = outputs.attentions[0].shape[1]

        self._finalize_logits(result, outputs.logits.squeeze(0))

        log.info(
            "interceptor.captured_raw",
            layers=self.config.hook_layers,
            seq_len=int(inputs["input_ids"].shape[1]),
        )
        return result

    @torch.no_grad()
    def intercept_with_baseline(
        self, text: str, baseline_text: str
    ) -> tuple[InterceptionResult, InterceptionResult]:
        """
        Capture activations for BOTH a suspect text and a clean baseline.

        The detection engine compares these two to identify divergences
        (comparative mode — higher precision than analyzing suspect text alone).
        """
        suspect = self.intercept(text)
        baseline = self.intercept(baseline_text)
        return suspect, baseline
