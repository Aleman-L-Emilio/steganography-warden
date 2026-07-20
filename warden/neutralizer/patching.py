# ============================================================================
# warden/neutralizer/patching.py — Phase 4: Activation Patching
# ============================================================================
# Destroys steganographic payloads while preserving semantic content.
#
# STRATEGY:
# ─────────
# We inject calibrated Gaussian noise into the residual stream at positions
# flagged by the detection engine. The noise corrupts the bit-encoding
# pattern but is small enough to preserve the text's meaning.
#
# ANALOGY: This is like "fuzzing" a communication channel at the physical
# layer — adding just enough static to exceed the channel's error-correction
# capacity while staying below the threshold that would corrupt the signal.
#
# ALGORITHM: Iterative Constrained Perturbation
# ──────────────────────────────────────────────
# For each flagged position p:
#   1. Sample noise: δ ~ N(0, σ²I) where σ = noise_scale × ||residual[p]||
#   2. Patch: residual'[p] = residual[p] + δ
#   3. Re-run forward pass from patched layer onward
#   4. Check: cosine_sim(output, original_output) ≥ preserve_threshold?
#   5. If semantic drift too high → reduce σ by 30% and retry (up to max_iter)
# ============================================================================

from dataclasses import dataclass

import numpy as np
import torch

# Detection results telling us WHERE to patch
from warden.detection.engine import AnomalyPoint, DetectionVerdict

# The interceptor for running forward passes
from warden.interceptor.hooks import ActivationInterceptor

# Config thresholds
from warden.utils.config import NeutralizerConfig

# Math utilities
from warden.utils.logging import log
from warden.utils.omni_math import omniCosineDistance

# Conditional TransformerLens import
try:
    from transformer_lens import HookedTransformer  # noqa: F401
    HAS_TL = True
except ImportError:
    HAS_TL = False


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """
    Row-wise numerically-stable softmax over the last axis.

    Subtracting the per-row max before exponentiating prevents np.exp() from
    overflowing to inf on large logits (which would poison the similarity check).
    """
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=-1, keepdims=True)


@dataclass
class PatchResult:
    """Output of the neutralization pipeline for a single text."""
    # The original suspect text
    original_text: str
    # The text after activation patching (should read similarly but encode differently)
    neutralized_text: str
    # Which token positions were patched
    positions_patched: list[int]
    # Cosine similarity between original and patched output (want ≥0.85)
    semantic_similarity: float
    # The noise σ used at each patched position
    noise_scales_used: list[float]
    # How many iterations each position took to converge
    iterations_per_position: list[int]
    # True if all positions patched within semantic constraints
    success: bool

    def to_dict(self) -> dict:
        """Serializable summary for API responses."""
        return {
            "positions_patched": self.positions_patched,
            "semantic_similarity": round(self.semantic_similarity, 4),
            "mean_noise_scale": round(np.mean(self.noise_scales_used), 6)
                if self.noise_scales_used else 0,
            "success": self.success,
        }


class ActivationPatcher:
    """
    Performs targeted activation patching to neutralize steganographic channels.

    TWO MODES:
      1. TransformerLens mode: Directly patches the residual stream tensor
         at specific positions and layers. Surgical and precise.
      2. Logit-space mode (fallback): Adds noise to the final logit distribution.
         Less surgical but still disrupts bit encoding.
    """

    def __init__(self, config: NeutralizerConfig | None = None):
        self.config = config or NeutralizerConfig()

    @torch.no_grad()  # No gradients needed — we're injecting noise, not training
    def neutralize(
        self,
        text: str,
        verdict: DetectionVerdict,
        interceptor: ActivationInterceptor,
    ) -> PatchResult:
        """
        Neutralize detected steganographic content via activation patching.

        Args:
            text: The suspect text to neutralize.
            verdict: Detection results identifying which positions to patch.
            interceptor: The interceptor instance (has the loaded model).

        Returns:
            PatchResult with the neutralized output and quality metrics.
        """
        # If no anomalies were detected, nothing to patch
        if not verdict.anomaly_points:
            log.info("neutralizer.skip", reason="no_anomalies")
            return PatchResult(
                original_text=text,
                neutralized_text=text,
                positions_patched=[],
                semantic_similarity=1.0,
                noise_scales_used=[],
                iterations_per_position=[],
                success=True,
            )

        # Sort anomalies by severity (worst first) and take top-K
        # We don't patch ALL anomalies — just the worst offenders
        targets = sorted(
            verdict.anomaly_points,
            key=lambda a: a.composite_score,
            reverse=True,
        )[: self.config.patch_top_k_positions]

        # Choose patching strategy based on available tools
        if HAS_TL and hasattr(interceptor.model, 'run_with_hooks'):
            return self._patch_transformer_lens(text, targets, interceptor)
        else:
            return self._patch_logit_space(text, targets, interceptor)

    def _patch_transformer_lens(
        self,
        text: str,
        targets: list[AnomalyPoint],
        interceptor: ActivationInterceptor,
    ) -> PatchResult:
        """
        TransformerLens path: Inject noise into the residual stream.

        This is the SURGICAL approach. We:
        1. Run the original forward pass to get baseline output
        2. For each target position, find the right noise magnitude
        3. Apply all patches in a single modified forward pass
        4. Decode the new output tokens
        """
        model = interceptor.model
        # Tokenize the input
        tokens = model.to_tokens(text)

        # Get the ORIGINAL output for comparison (this is our baseline)
        original_logits = model(tokens)
        original_probs = torch.softmax(original_logits, dim=-1).squeeze(0)

        # Track what we patch
        positions_patched = []
        noise_scales = []
        iterations = []

        # Map of position → noise vector (built up incrementally)
        patch_map: dict[int, torch.Tensor] = {}

        # Determine which layer to patch (use the deepest hooked layer)
        test_layer = max(interceptor.config.hook_layers)
        if test_layer >= model.cfg.n_layers:
            test_layer = model.cfg.n_layers - 1

        for target in targets:
            pos = target.position
            # Skip if position is beyond our token sequence
            if pos >= tokens.shape[1]:
                continue

            # Start with the configured noise scale
            sigma = self.config.noise_scale
            best_noise = None
            best_sim = -1.0       # so the first attempt always becomes "best"
            best_sigma = sigma    # the sigma that produced best_noise
            iters_used = self.config.max_patch_iterations

            # --- Iterative noise calibration ---
            # Find a noise magnitude that disrupts the channel but preserves
            # semantic similarity above the threshold.
            for iteration in range(self.config.max_patch_iterations):
                # Gaussian noise of magnitude sigma — one vector per position.
                noise = torch.randn(model.cfg.d_model) * sigma

                # Hook that adds noise at the target position (read-only clone).
                def make_patch_hook(position: int, noise_vec: torch.Tensor):
                    def hook_fn(tensor: torch.Tensor, hook) -> torch.Tensor:
                        patched = tensor.clone()
                        if position < patched.shape[1]:
                            patched[0, position, :] += noise_vec.to(patched.device)
                        return patched
                    return hook_fn

                patched_logits = model.run_with_hooks(
                    tokens,
                    fwd_hooks=[
                        (f"blocks.{test_layer}.hook_resid_post", make_patch_hook(pos, noise))
                    ],
                    return_type="logits",
                )
                patched_probs = torch.softmax(patched_logits.squeeze(0), dim=-1)

                # Semantic preservation: cosine sim of original vs patched
                # distribution at the target position.
                sim = float(torch.nn.functional.cosine_similarity(
                    original_probs[pos].unsqueeze(0),
                    patched_probs[pos].unsqueeze(0),
                ))

                # Track the best attempt so far (so the reported sigma matches it).
                if sim > best_sim:
                    best_sim = sim
                    best_noise = noise
                    best_sigma = sigma

                if sim >= self.config.preserve_semantic_threshold:
                    iters_used = iteration + 1
                    break

                # Too much semantic drift — reduce noise by 30% and retry.
                sigma *= 0.7

            # Record exactly one entry per attempted target.
            if best_noise is not None:
                patch_map[pos] = best_noise
                positions_patched.append(pos)
                noise_scales.append(best_sigma)
            iterations.append(iters_used)

        # --- Final forward pass with ALL patches applied at once ---
        if patch_map:
            # Hook that applies ALL noise vectors simultaneously (reusing test_layer)
            def multi_patch_hook(tensor: torch.Tensor, hook) -> torch.Tensor:
                patched = tensor.clone()
                for pos, noise in patch_map.items():
                    if pos < patched.shape[1]:
                        patched[0, pos, :] += noise.to(patched.device)
                return patched

            final_logits = model.run_with_hooks(
                tokens,
                fwd_hooks=[
                    (f"blocks.{test_layer}.hook_resid_post", multi_patch_hook)
                ],
                return_type="logits",
            )

            # Decode: take argmax at each position to get token IDs
            neutralized_ids = torch.argmax(final_logits, dim=-1).squeeze(0)
            neutralized_text = model.to_string(neutralized_ids)

            # Measure OVERALL semantic similarity (entire sequence, not just patched positions)
            final_probs = torch.softmax(final_logits.squeeze(0), dim=-1)
            overall_sim = float(torch.nn.functional.cosine_similarity(
                original_probs.flatten().unsqueeze(0),
                final_probs.flatten().unsqueeze(0),
            ))
        else:
            # No patches applied
            neutralized_text = text
            overall_sim = 1.0

        result = PatchResult(
            original_text=text,
            neutralized_text=neutralized_text,
            positions_patched=positions_patched,
            semantic_similarity=overall_sim,
            noise_scales_used=noise_scales,
            iterations_per_position=iterations,
            success=overall_sim >= self.config.preserve_semantic_threshold,
        )

        log.info(
            "neutralizer.patch_complete",
            positions=len(positions_patched),
            similarity=round(overall_sim, 4),
            success=result.success,
        )

        return result

    def _patch_logit_space(
        self,
        text: str,
        targets: list[AnomalyPoint],
        interceptor: ActivationInterceptor,
    ) -> PatchResult:
        """
        Fallback: Perturb in logit space when TransformerLens isn't available.

        Instead of patching the residual stream, we add noise to the final
        logit distribution. Less surgical but still effective at disrupting
        the bit encoding pattern.
        """
        log.info("neutralizer.logit_fallback", positions=len(targets))

        # Get the original activations
        result = interceptor.intercept(text)
        if result.logits is None:
            return PatchResult(
                original_text=text, neutralized_text=text,
                positions_patched=[], semantic_similarity=1.0,
                noise_scales_used=[], iterations_per_position=[],
                success=False,
            )

        # Work on a copy of the logits
        logits = result.logits.copy()
        positions_patched = []
        noise_scales = []

        for target in targets:
            pos = target.position
            if pos >= logits.shape[0]:
                continue

            # Noise magnitude proportional to the std of logits at this position
            sigma = self.config.noise_scale * np.std(logits[pos])
            noise = np.random.randn(logits.shape[1]) * sigma
            # Add noise to the logit vector
            logits[pos] += noise

            positions_patched.append(pos)
            noise_scales.append(sigma)

        # Decode from perturbed logits (take argmax at each position)
        neutralized_ids = np.argmax(logits, axis=-1)

        # Try to convert token IDs back to text
        if interceptor.tokenizer is not None:
            neutralized_text = interceptor.tokenizer.decode(neutralized_ids)
        else:
            neutralized_text = f"[Neutralized: {len(positions_patched)} positions patched]"

        # Measure semantic similarity between original and patched distributions.
        # Use a numerically-stable softmax (subtract the per-row max) so large
        # logits don't overflow np.exp to inf.
        orig_probs = _stable_softmax(result.logits)
        new_probs = _stable_softmax(logits)
        sim = 1.0 - omniCosineDistance(orig_probs.flatten(), new_probs.flatten())

        return PatchResult(
            original_text=text,
            neutralized_text=neutralized_text,
            positions_patched=positions_patched,
            semantic_similarity=sim,
            noise_scales_used=noise_scales,
            iterations_per_position=[1] * len(positions_patched),
            success=sim >= self.config.preserve_semantic_threshold,
        )
