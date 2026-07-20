# ============================================================================
# tests/test_omni_math.py — Unit tests for the math primitives
# ============================================================================
# These tests validate the mathematical building blocks that the detection
# engine depends on. If these fail, nothing downstream works.
#
# Run with: pytest tests/test_omni_math.py -v
# ============================================================================

import numpy as np

from warden.utils.omni_math import (
    omniActivationNorm,
    omniAttentionDispersion,
    omniCosineDistance,
    omniEntropy,
    omniEntropyMatrix,
    omniGrad,
    omniJSDivergence,
    omniKLDivergence,
    omniPeriodicity,
    omniZScore,
)


class TestOmniEntropy:
    def test_uniform_distribution(self):
        # Uniform over 256 values → exactly log2(256) = 8 bits
        p = np.ones(256) / 256
        assert abs(omniEntropy(p) - 8.0) < 1e-10

    def test_delta_distribution(self):
        # All probability on one token → 0 bits (no uncertainty)
        p = np.zeros(100)
        p[0] = 1.0
        assert omniEntropy(p) == 0.0

    def test_binary_fair(self):
        # Fair coin → exactly 1 bit
        p = np.array([0.5, 0.5])
        assert abs(omniEntropy(p) - 1.0) < 1e-10

    def test_empty(self):
        # Empty distribution → 0 (edge case handling)
        assert omniEntropy(np.array([])) == 0.0

    def test_base_e(self):
        # Same distribution in nats (base e) instead of bits
        p = np.array([0.5, 0.5])
        assert abs(omniEntropy(p, base=np.e) - np.log(2)) < 1e-10


class TestOmniKLDivergence:
    def test_identical(self):
        # KL of a distribution with itself = 0
        p = np.array([0.3, 0.4, 0.3])
        assert abs(omniKLDivergence(p, p)) < 1e-10

    def test_asymmetric(self):
        # KL is NOT symmetric: KL(P||Q) ≠ KL(Q||P)
        p = np.array([0.9, 0.1])
        q = np.array([0.5, 0.5])
        kl_pq = omniKLDivergence(p, q)
        kl_qp = omniKLDivergence(q, p)
        assert kl_pq != kl_qp  # They differ
        assert kl_pq > 0       # Both are positive
        assert kl_qp > 0


class TestOmniJSDivergence:
    def test_identical(self):
        # JSD of identical distributions = 0
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert abs(omniJSDivergence(p, p)) < 1e-10

    def test_symmetric(self):
        # JSD IS symmetric (unlike KL)
        p = np.array([0.9, 0.1])
        q = np.array([0.5, 0.5])
        assert abs(omniJSDivergence(p, q) - omniJSDivergence(q, p)) < 1e-10

    def test_bounded(self):
        # JSD is bounded by [0, ln(2)]
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        jsd = omniJSDivergence(p, q)
        assert 0 <= jsd <= np.log(2) + 1e-10


class TestOmniActivationNorm:
    def test_shape(self):
        # Output should have one norm per token position
        acts = np.random.randn(64, 768)  # 64 tokens, 768-dim
        norms = omniActivationNorm(acts)
        assert norms.shape == (64,)

    def test_zero_vector(self):
        # All-zero activation → zero norm
        acts = np.zeros((1, 768))
        assert omniActivationNorm(acts)[0] == 0.0


class TestOmniZScore:
    def test_constant_signal(self):
        # A perfectly constant signal has zero deviation → all z-scores = 0
        ts = np.ones(100) * 5.0
        z = omniZScore(ts, window=20)
        assert np.allclose(z, 0.0)

    def test_spike_detection(self):
        # Insert a huge spike — z-score should be very high at that position
        ts = np.ones(100) * 5.0
        ts[50] = 50.0  # 10x the normal value
        z = omniZScore(ts, window=20)
        assert z[50] > 3.0  # Well above the typical 2.5 threshold


class TestOmniCosineDistance:
    def test_identical(self):
        # Same vector → distance = 0
        a = np.array([1.0, 2.0, 3.0])
        assert abs(omniCosineDistance(a, a)) < 1e-10

    def test_orthogonal(self):
        # Perpendicular vectors → distance = 1
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert abs(omniCosineDistance(a, b) - 1.0) < 1e-10


class TestOmniEntropyMatrix:
    def test_matches_per_row_entropy(self):
        # Vectorized matrix entropy must equal the per-row scalar entropy.
        rng = np.random.default_rng(0)
        probs = rng.dirichlet(np.ones(50) * 0.3, size=20)
        vec = omniEntropyMatrix(probs)
        ref = np.array([omniEntropy(probs[i]) for i in range(probs.shape[0])])
        assert vec.shape == (20,)
        assert np.allclose(vec, ref, atol=1e-9)

    def test_uniform_row(self):
        probs = np.ones((3, 256)) / 256
        assert np.allclose(omniEntropyMatrix(probs), 8.0, atol=1e-9)


class TestOmniZScoreVectorized:
    def test_matches_reference_loop(self):
        # The vectorized z-score must match a naive rolling-window reference.
        rng = np.random.default_rng(1)
        ts = rng.standard_normal(200) * 2 + 5
        window = 32
        z = omniZScore(ts, window=window)

        ref = np.zeros_like(ts)
        clean = np.where(np.isfinite(ts), ts, 0.0)
        for i in range(window, len(ts)):
            seg = clean[i - window:i]
            mu, sigma = seg.mean(), seg.std()
            if sigma < 1e-10:
                dev = abs(clean[i] - mu)
                ref[i] = 0.0 if dev < 1e-10 else dev * 100.0
            else:
                ref[i] = (clean[i] - mu) / sigma
        assert np.allclose(z, ref, atol=1e-9)

    def test_short_series_returns_zeros(self):
        assert np.allclose(omniZScore(np.arange(5.0), window=32), 0.0)


class TestOmniGrad:
    def test_quadratic_gradient(self):
        # f(x) = sum(x^2) → grad = 2x (central differences are exact for quadratics).
        x = np.array([1.0, -2.0, 3.0])
        grad = omniGrad(lambda a: float(np.sum(a ** 2)), x)
        assert np.allclose(grad, 2 * x, atol=1e-5)

    def test_shape_preserved(self):
        x = np.zeros((2, 3))
        grad = omniGrad(lambda a: float(np.sum(a)), x)
        assert grad.shape == (2, 3)
        assert np.allclose(grad, 1.0, atol=1e-5)


class TestOmniPeriodicity:
    def test_detects_known_period(self):
        # A signal that repeats every 5 samples should yield period 5, high strength.
        n = 200
        signal = np.tile([1.0, 0.0, 0.0, 0.0, 0.0], n // 5)
        period, strength, autocorr = omniPeriodicity(signal, min_period=2)
        assert period == 5
        assert strength > 0.5
        assert autocorr.ndim == 1

    def test_flat_signal_has_no_periodicity(self):
        period, strength, _ = omniPeriodicity(np.ones(100), min_period=2)
        assert period == 0 and strength == 0.0

    def test_white_noise_is_weakly_periodic(self):
        rng = np.random.default_rng(7)
        _, strength, _ = omniPeriodicity(rng.standard_normal(256), min_period=2)
        assert strength < 0.5  # aperiodic → low autocorrelation peak


class TestOmniAttentionDispersion:
    def test_uniform_attention_is_max_entropy(self):
        seq = 8
        attn = np.ones((2, seq, seq)) / seq  # uniform over keys
        disp = omniAttentionDispersion(attn)
        assert disp.shape == (seq,)
        assert np.allclose(disp, np.log2(seq), atol=1e-9)

    def test_concentrated_attention_is_low_entropy(self):
        seq = 8
        attn = np.zeros((1, seq, seq))
        attn[:, :, 0] = 1.0  # every query attends fully to key 0
        disp = omniAttentionDispersion(attn)
        assert np.allclose(disp, 0.0, atol=1e-9)
