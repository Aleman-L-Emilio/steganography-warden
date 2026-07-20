# ============================================================================
# tests/conftest.py — Shared fixtures
# ============================================================================
# The key idea: NONE of the backend tests should download or load GPT-2. We
# fabricate InterceptionResults directly and, for the server tests, swap in a
# FakeInterceptor so the FastAPI pipeline runs end-to-end with zero model load.
# ============================================================================

import numpy as np
import pytest

from warden.interceptor.hooks import InterceptionResult


def make_interception_result(
    seq_len: int = 96,
    vocab_size: int = 512,
    stego: bool = False,
    cadence: int = 3,
    with_attention: bool = True,
    seed: int = 0,
) -> InterceptionResult:
    """
    Build a synthetic InterceptionResult.

    Clean: peaked-but-natural distributions, smooth norms, diffuse attention.
    Stego: at a REGULAR cadence (every `cadence` tokens past position 32) we
    force a near-deterministic distribution, spike the residual norm, and sharpen
    attention — exactly the artifacts the detector hunts for. The regular cadence
    also creates the periodicity fingerprint (Signal 5).
    """
    rng = np.random.default_rng(seed + (100 if stego else 0))
    d_model, n_heads = 768, 4

    probs = rng.dirichlet(np.ones(vocab_size) * 0.05, size=seq_len)
    residual = rng.standard_normal((seq_len, d_model)) * 5.0

    # Attention: rows over key positions, each summing to 1 (diffuse by default).
    attn = rng.random((n_heads, seq_len, seq_len)) + 0.1
    attn = attn / attn.sum(axis=-1, keepdims=True)

    if stego:
        for i in range(32, seq_len, cadence):
            probs[i] = np.full(vocab_size, 0.05 / vocab_size)
            probs[i][rng.integers(vocab_size)] += 0.95
            residual[i] *= 8.0
            # Sharpen attention: nearly all mass on one key position.
            attn[:, i, :] = 0.001
            attn[:, i, max(i - 1, 0)] = 1.0
            attn[:, i, :] = attn[:, i, :] / attn[:, i, :].sum(axis=-1, keepdims=True)

    result = InterceptionResult(
        probabilities=probs,
        logits=np.log(probs + 1e-12),
        residual_stream={0: residual, 5: residual * 1.1, 11: residual * 0.9},
        input_ids=np.arange(seq_len),
        model_name="synthetic_stego" if stego else "synthetic",
        d_model=d_model,
        n_layers=12,
        n_heads=n_heads,
        vocab_size=vocab_size,
    )
    if with_attention:
        result.attention_patterns = {0: attn, 5: attn, 11: attn}
    return result


class FakeInterceptor:
    """
    Drop-in replacement for ActivationInterceptor that loads no model.

    Produces a stego-like result when the input text contains the marker
    "[STEGO]" and a clean result otherwise — enough to exercise the full server
    pipeline (including the logit-space neutralizer fallback) without torch.
    """

    def __init__(self, config=None):
        self.config = config
        self.model = None       # → patcher uses the logit-space fallback
        self.tokenizer = None

    def _result_for(self, text: str) -> InterceptionResult:
        return make_interception_result(stego="[STEGO]" in text)

    def intercept(self, text: str) -> InterceptionResult:
        return self._result_for(text)

    def intercept_with_baseline(self, text: str, baseline_text: str):
        return self._result_for(text), self._result_for(baseline_text)


@pytest.fixture
def clean_result() -> InterceptionResult:
    return make_interception_result(stego=False)


@pytest.fixture
def stego_result() -> InterceptionResult:
    return make_interception_result(stego=True)


@pytest.fixture
def client(monkeypatch):
    """A FastAPI TestClient whose interceptor is stubbed (no model load)."""
    from fastapi.testclient import TestClient

    from warden.middleware import server
    from warden.utils.config import WardenConfig

    monkeypatch.setattr(server, "ActivationInterceptor", FakeInterceptor)
    app = server.create_app(config=WardenConfig())
    with TestClient(app) as c:
        yield c
