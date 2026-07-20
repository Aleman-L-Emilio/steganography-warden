# ============================================================================
# tests/test_detection.py — Tests for the detection engine
# ============================================================================
# These tests use SYNTHETIC activation data (no model required).
# We fabricate "clean" and "steganographic" InterceptionResults and verify
# that the detection engine correctly distinguishes them.
#
# Run with: pytest tests/test_detection.py -v
# ============================================================================

import numpy as np

from warden.detection.engine import DetectionEngine, ThreatLevel
from warden.interceptor.hooks import InterceptionResult


def _make_clean_result(seq_len: int = 64, vocab_size: int = 1000) -> InterceptionResult:
    """
    Synthesize a "clean" InterceptionResult with natural-looking distributions.

    Natural text characteristics:
    - Peaked probability distributions (most mass on a few likely tokens)
    - Smooth activation norms (no sudden spikes)
    - Moderate entropy (~5-8 bits for English)
    """
    # Dirichlet with small alpha → peaked distributions (low entropy, natural)
    probs = np.random.dirichlet(np.ones(vocab_size) * 0.01, size=seq_len)
    # Normal activation magnitudes (mean ~5, no spikes)
    residual = np.random.randn(seq_len, 768) * 5.0

    return InterceptionResult(
        probabilities=probs,
        logits=np.log(probs + 1e-12),  # Log of probabilities ≈ logits
        residual_stream={
            0: residual,                # Layer 0
            5: residual * 1.1,          # Layer 5 (slightly scaled)
            11: residual * 0.9,         # Layer 11
        },
        input_ids=np.arange(seq_len),
        model_name="synthetic",
        d_model=768,
        n_layers=12,
        n_heads=12,
        vocab_size=vocab_size,
    )


def _make_stego_result(seq_len: int = 192, vocab_size: int = 1000) -> InterceptionResult:
    """
    Synthesize a "steganographic" InterceptionResult with detectable artifacts.

    Stego characteristics (injected at every 3rd position after position 64):
    - Near-deterministic probability distributions (entropy collapse)
    - Activation norm spikes (8x normal magnitude)
    These mimic what real steganographic encoding produces.

    IMPORTANT: Artifacts start at position 64 so the rolling z-score window
    (size 32) has a fully clean baseline before encountering the first anomaly.
    If artifacts start too early, they contaminate the rolling window and
    suppress their own z-scores.
    """
    # Start with natural distributions
    probs = np.random.dirichlet(np.ones(vocab_size) * 0.01, size=seq_len)
    residual = np.random.randn(seq_len, 768) * 5.0

    # Inject steganographic artifacts at regular intervals
    # Start at position 64 (well past the rolling window of 32)
    for i in range(64, seq_len, 3):
        # Force near-deterministic distribution (very low entropy)
        # This simulates a forced token choice for bit encoding
        probs[i] = np.zeros(vocab_size)
        probs[i][np.random.randint(vocab_size)] = 0.95  # 95% on one token
        probs[i] += 0.05 / vocab_size  # Tiny floor on everything else

        # Spike the activation norms (unusual feature activation)
        residual[i] *= 8.0  # 8x normal magnitude

    return InterceptionResult(
        probabilities=probs,
        logits=np.log(probs + 1e-12),
        residual_stream={0: residual, 5: residual * 1.1, 11: residual * 0.9},
        input_ids=np.arange(seq_len),
        model_name="synthetic_stego",
        d_model=768,
        n_layers=12,
        n_heads=12,
        vocab_size=vocab_size,
    )


class TestDetectionEngine:
    def setup_method(self):
        """Create a fresh detection engine for each test."""
        self.engine = DetectionEngine()

    def test_clean_text_passes(self):
        """Clean text should score CLEAN or at most SUSPICIOUS."""
        result = _make_clean_result()
        verdict = self.engine.analyze(result)
        # Should NOT be flagged as HIGH or CRITICAL
        assert verdict.threat_level in (ThreatLevel.CLEAN, ThreatLevel.SUSPICIOUS)
        assert verdict.composite_score < 0.35

    def test_stego_text_detected(self):
        """Steganographic artifacts should be detected as HIGH or CRITICAL."""
        result = _make_stego_result()
        verdict = self.engine.analyze(result)
        # Should be flagged as serious
        assert verdict.threat_level in (ThreatLevel.HIGH, ThreatLevel.CRITICAL)
        assert verdict.composite_score > 0.3
        # Should have found specific anomalous positions
        assert len(verdict.anomaly_points) > 0

    def test_comparative_mode(self):
        """Comparative analysis should detect divergence between clean and stego."""
        clean = _make_clean_result()
        stego = _make_stego_result()
        verdict = self.engine.analyze(stego, baseline=clean)
        # Should report comparative mode in metadata
        assert verdict.metadata["mode"] == "comparative"
        assert len(verdict.anomaly_points) > 0

    def test_short_text_handled(self):
        """Texts shorter than min_tokens should be handled gracefully (not crash)."""
        short = _make_clean_result(seq_len=8)
        verdict = self.engine.analyze(short)
        assert verdict.threat_level == ThreatLevel.CLEAN

    def test_entropy_timeseries_shape(self):
        """Entropy timeseries should have one value per token position."""
        result = _make_clean_result(seq_len=100)
        verdict = self.engine.analyze(result)
        assert verdict.entropy_timeseries is not None
        assert len(verdict.entropy_timeseries) == 100

    def test_verdict_serialization(self):
        """to_dict() should produce a valid JSON-serializable dictionary."""
        result = _make_stego_result()
        verdict = self.engine.analyze(result)
        d = verdict.to_dict()
        assert "threat_level" in d
        assert isinstance(d["anomaly_positions"], list)
        assert isinstance(d["composite_score"], float)
        # New, additive fields:
        assert "periodicity_score" in d
        if d["anomaly_positions"]:
            assert "attention_z" in d["anomaly_positions"][0]


class TestNewSignals:
    """Coverage for the attention (Signal 4) and periodicity (Signal 5) signals."""

    def setup_method(self):
        self.engine = DetectionEngine()

    def test_attention_signal_populated(self, stego_result):
        verdict = self.engine.analyze(stego_result)
        # Attention was captured → the timeseries must be produced.
        assert verdict.attention_timeseries is not None
        assert len(verdict.attention_timeseries) == len(stego_result.input_ids)

    def test_periodicity_detected_on_stego(self, stego_result):
        """Regular-cadence stego must light up the periodicity fingerprint."""
        verdict = self.engine.analyze(stego_result)
        assert verdict.periodicity_period > 0
        assert verdict.periodicity_score > 0.0

    def test_clean_is_not_strongly_periodic(self, clean_result):
        verdict = self.engine.analyze(clean_result)
        assert verdict.periodicity_score < self.engine.config.periodicity_strength_threshold

    def test_stego_flagged_serious(self, stego_result):
        verdict = self.engine.analyze(stego_result)
        assert verdict.threat_level in (ThreatLevel.HIGH, ThreatLevel.CRITICAL)

    def test_fast_mode_without_probabilities(self):
        """When the interceptor drops full probs, the engine still runs on the
        torch-side entropy timeseries (no crash, no KL signal)."""
        seq = 96
        entropy = np.full(seq, 5.0)
        entropy[64:] = 1.0  # an obvious dip in the back half
        residual = np.random.randn(seq, 768) * 5.0
        result = InterceptionResult(
            probabilities=None,
            entropy_timeseries=entropy,
            residual_stream={0: residual},
            input_ids=np.arange(seq),
            d_model=768,
        )
        verdict = self.engine.analyze(result)
        assert verdict.entropy_timeseries is not None
        assert verdict.kl_timeseries is None  # no probs → divergence skipped
