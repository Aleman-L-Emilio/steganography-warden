# ============================================================================
# tests/test_neutralizer.py — Activation patcher (no model required)
# ============================================================================
# We exercise the logit-space fallback path, which runs without a real model:
# the FakeInterceptor exposes .model = None, so neutralize() routes to
# _patch_logit_space using the synthetic logits.
# ============================================================================

import numpy as np

from warden.detection.engine import DetectionEngine
from warden.neutralizer.patching import ActivationPatcher, _stable_softmax

from .conftest import FakeInterceptor, make_interception_result


def test_stable_softmax_handles_huge_logits():
    """The old np.exp(logits) overflowed to inf; the stable version must not."""
    logits = np.array([[1000.0, 1000.0, 999.0]])
    probs = _stable_softmax(logits)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=-1), 1.0)


def test_stable_softmax_matches_reference_for_small_logits():
    logits = np.array([[1.0, 2.0, 3.0]])
    ref = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    assert np.allclose(_stable_softmax(logits), ref)


def test_no_anomalies_is_a_clean_skip():
    """With no anomalies, neutralize() returns the text untouched."""
    patcher = ActivationPatcher()
    engine = DetectionEngine()
    clean = make_interception_result(stego=False)
    verdict = engine.analyze(clean)
    verdict.anomaly_points = []  # force the skip path
    result = patcher.neutralize("hello world", verdict, FakeInterceptor())
    assert result.neutralized_text == "hello world"
    assert result.positions_patched == []
    assert result.success is True


def test_logit_space_patch_runs_and_reports_bookkeeping():
    """Stego verdict → logit-space patch with consistent per-position bookkeeping."""
    patcher = ActivationPatcher()
    engine = DetectionEngine()
    stego = make_interception_result(stego=True)
    verdict = engine.analyze(stego)
    assert verdict.anomaly_points, "expected the synthetic stego to flag positions"

    interceptor = FakeInterceptor()
    result = patcher.neutralize("[STEGO] suspicious text", verdict, interceptor)

    # One noise-scale entry per patched position (bookkeeping must line up).
    assert len(result.noise_scales_used) == len(result.positions_patched)
    assert 0.0 <= result.semantic_similarity <= 1.0
    assert all(np.isfinite(result.noise_scales_used))
