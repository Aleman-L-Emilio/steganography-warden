# ============================================================================
# warden/utils/omni_math.py — Low-level math primitives for the detection engine
# ============================================================================
# All custom gradient/math functions use the 'omni' prefix per project convention.
# These are the building blocks for Phase 3 (Detection) and Phase 4 (Neutralization).
#
# PERFORMANCE NOTE: These are NumPy-based (CPU) and vectorized — the rolling
# z-score and per-position entropy used to be Python loops; they are now single
# array ops. For GPU workloads, the equivalent PyTorch operations live in the
# interceptor (torch-side entropy) and neutralizer modules.
# ============================================================================

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.special import rel_entr  # Numerically stable KL components


def omniEntropy(distribution: NDArray[np.float64], base: float = 2.0) -> float:
    """
    Shannon entropy of a discrete probability distribution.

    WHY THIS MATTERS FOR STEGO DETECTION:
    A model's natural next-token distribution has a characteristic entropy
    (typically 4-8 bits for English text). Steganographic encoding FORCES
    specific token choices, which drops entropy at those positions. We detect
    these entropy dips as anomalies.

    Args:
        distribution: 1-D probability vector (must sum to ~1.0).
        base: Logarithm base. 2 = bits (default), e = nats.

    Returns:
        Scalar entropy value.
        - Uniform over V tokens → log2(V) bits (maximum uncertainty)
        - Delta spike on one token → 0 bits (no uncertainty = forced choice)
    """
    p = np.asarray(distribution, dtype=np.float64)
    # Remove zeros: 0 * log(0) = 0 by convention, but log(0) = -inf in practice
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log(p) / np.log(base)))


def omniEntropyMatrix(
    distributions: NDArray[np.float64], base: float = 2.0
) -> NDArray[np.float64]:
    """
    Vectorized per-row Shannon entropy of a (seq_len, vocab) probability matrix.

    This replaces the per-position Python loop the detection engine used to run.
    Computing entropy for all positions in one NumPy op is O(seq·vocab) but with
    no Python-level iteration, which is dramatically faster for long sequences.

    Args:
        distributions: Shape (seq_len, vocab_size) — one prob vector per token.
        base: Logarithm base. 2 = bits (default), e = nats.

    Returns:
        Shape (seq_len,) entropy timeseries.
    """
    p = np.asarray(distributions, dtype=np.float64)
    if p.ndim == 1:
        return np.array([omniEntropy(p, base=base)])
    # plogp = p * log(p) with the 0*log(0)=0 convention handled by masking.
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    return (-np.sum(plogp, axis=-1) / np.log(base)).astype(np.float64)


def omniKLDivergence(p: NDArray[np.float64], q: NDArray[np.float64]) -> float:
    """
    KL(P || Q) — Kullback-Leibler divergence.

    Measures how much the OBSERVED distribution P diverges from a REFERENCE
    distribution Q. In our pipeline:
      P = token distribution from suspect (possibly steganographic) text
      Q = token distribution from clean baseline text

    High KL → the suspect text's token choices are statistically abnormal.
    Uses scipy.special.rel_entr for numerical stability when p_i or q_i = 0.

    Returns:
        KL divergence in nats. Returns inf if q_i=0 where p_i>0.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(np.sum(rel_entr(p, q)))


def omniJSDivergence(p: NDArray[np.float64], q: NDArray[np.float64]) -> float:
    """
    Jensen-Shannon divergence — symmetric, bounded version of KL.

    Unlike KL, JSD is symmetric (JSD(P,Q) = JSD(Q,P)) and bounded [0, ln(2)].
    Better for comparing two distributions where neither is a "ground truth."
    We use this when we don't have a clean baseline and compare against uniform.

    Returns:
        JSD in nats. Range [0, ln(2)]. Higher = more divergent.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return float(0.5 * omniKLDivergence(p, m) + 0.5 * omniKLDivergence(q, m))


def omniActivationNorm(
    activations: NDArray[np.float64], ord: int = 2
) -> NDArray[np.float64]:
    """
    Per-token L_p norm of activation vectors across the hidden dimension.

    Steganographic tokens often activate unusual feature combinations, producing
    norm outliers — either spikes (rare feature activation) or collapses.

    Args:
        activations: Shape (seq_len, d_model) — one forward pass's residual stream.
        ord: Norm order. 2 = Euclidean (default), 1 = Manhattan, np.inf = max.

    Returns:
        Shape (seq_len,) vector of per-token norms.
    """
    return np.linalg.norm(activations, axis=-1, ord=ord)


def omniEntropyTimeseries(
    logits_sequence,
) -> NDArray[np.float64]:
    """
    Compute token-level entropy across an entire generation sequence.

    Accepts either a list of probability vectors (one per token) or a 2-D
    (seq_len, vocab) array. Returns a 1-D entropy timeseries (bits) that is then
    fed to omniZScore for anomaly detection.
    """
    arr = np.asarray(logits_sequence, dtype=np.float64)
    if arr.ndim == 2:
        return omniEntropyMatrix(arr)
    return np.array([omniEntropy(logits) for logits in logits_sequence])


def omniGrad(
    loss_fn: Callable[[NDArray[np.float64]], float],
    activations: NDArray[np.float64],
    epsilon: float = 1e-5,
) -> NDArray[np.float64]:
    """
    Numerical gradient of a scalar loss w.r.t. an activation tensor.

    Used by the gradient-guided activation-patching fallback (Phase 4) — it tells
    us which activation elements most affect a detection metric, so noise can be
    steered along the most disruptive direction.

    METHOD: Central finite difference
        ∂L/∂a_i ≈ (L(a_i + ε) - L(a_i - ε)) / 2ε

    NOTE: This is the CPU fallback. The PyTorch autograd path is preferred on GPU
    because it computes exact gradients via backprop. Because this perturbs every
    element twice, only use it on small tensors (e.g., a single position's vector).

    Args:
        loss_fn: Callable mapping an activation array → scalar loss.
        activations: The activation tensor to differentiate against.
        epsilon: Perturbation magnitude for finite differences.

    Returns:
        Gradient tensor, same shape as activations.
    """
    base = np.asarray(activations, dtype=np.float64)
    grad = np.zeros_like(base)
    flat = base.flatten()
    grad_flat = grad.flatten()

    for i in range(flat.size):
        original = flat[i]
        flat[i] = original + epsilon
        loss_plus = loss_fn(flat.reshape(base.shape))
        flat[i] = original - epsilon
        loss_minus = loss_fn(flat.reshape(base.shape))
        flat[i] = original
        grad_flat[i] = (loss_plus - loss_minus) / (2.0 * epsilon)

    return grad_flat.reshape(base.shape)


def omniZScore(
    timeseries: NDArray[np.float64], window: int = 32
) -> NDArray[np.float64]:
    """
    Rolling z-score anomaly detector for entropy/norm/KL timeseries (vectorized).

    For each position i (i >= window), look at the preceding `window` values to
    compute a local mean and standard deviation, then report how many standard
    deviations position i deviates from that local average.

    |z| > 2.5 → "this token's value is abnormally different from its neighbors"

    WHY ROLLING (not global): different parts of a text naturally have different
    entropy/norms. Rolling z-scores detect LOCAL anomalies rather than flagging
    natural global variation.

    This is a vectorized re-implementation of the original per-position loop and
    preserves its semantics, including the constant-window special case:
      - if the local window is flat (σ≈0) and the current value also matches it,
        z = 0 (truly constant — no anomaly);
      - if the window is flat but the current value differs, we emit a large
        z proportional to the absolute deviation (a spike out of a flat signal).

    Args:
        timeseries: 1-D signal (entropy values, norms, or KL values per token).
        window: Rolling window size (tokens). 32 ≈ 1-2 sentences.

    Returns:
        Z-scores array, same length as input. First `window` positions are 0.0.
    """
    ts = np.asarray(timeseries, dtype=np.float64)
    n = ts.size
    z_scores = np.zeros(n, dtype=np.float64)
    window = max(int(window), 1)

    # Not enough history to compute any rolling statistic.
    if n <= window:
        return z_scores

    # Sanitize: replace inf/NaN with 0 (KL can produce inf in comparative mode).
    clean = np.where(np.isfinite(ts), ts, 0.0)

    # Sliding windows of the PRECEDING `window` values for positions window..n-1.
    # windows[j] covers clean[j : j+window]; for position i we want j = i-window.
    windows = np.lib.stride_tricks.sliding_window_view(clean, window)[: n - window]
    mu = windows.mean(axis=1)
    sigma = windows.std(axis=1)  # population std (ddof=0), matches the old loop
    current = clean[window:]
    deviation = current - mu

    flat_window = sigma < 1e-10
    # Default branch: standard z-score where sigma is well-defined.
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(flat_window, 0.0, deviation / sigma)
    # Constant-window special case: spike out of a flat signal.
    spike = flat_window & (np.abs(deviation) >= 1e-10)
    z = np.where(spike, np.abs(deviation) * 100.0, z)

    z_scores[window:] = z
    return z_scores


def omniCosineDistance(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """
    1 - cosine_similarity(a, b). Directional divergence between two vectors.

    Used in Phase 4 to quantify how much an activation patch shifted the residual
    stream. 0 = same direction (semantics preserved), 1 = orthogonal, 2 = opposite.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dot = np.dot(a.flatten(), b.flatten())
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 1.0
    return float(1.0 - dot / (norm_a * norm_b))


def omniPeriodicity(
    signal: NDArray[np.float64], min_period: int = 2
) -> tuple[int, float, NDArray[np.float64]]:
    """
    Detect REGULAR-INTERVAL structure in a 1-D signal via autocorrelation.

    WHY THIS MATTERS: A steganographic encoder embeds bits at a roughly constant
    cadence (e.g., every k-th token). That periodicity is a fingerprint that does
    not appear in natural text, whose entropy/norm fluctuations are aperiodic.
    A strong autocorrelation peak at some lag τ ≥ min_period means "this signal
    repeats every τ tokens" — exactly what regular bit-encoding produces.

    METHOD:
      1. Mean-center the signal and compute its normalized autocorrelation.
      2. Ignore lag 0 (always 1.0) and lags below min_period.
      3. The dominant lag's autocorrelation magnitude is the "strength" [0, 1].

    Args:
        signal: 1-D timeseries (entropy or norm per token).
        min_period: Smallest lag to consider (avoids trivial lag-1 correlation).

    Returns:
        (dominant_period, strength, autocorrelation)
        - dominant_period: lag of the strongest periodic component (0 if none)
        - strength: |autocorrelation| at that lag, in [0, 1]
        - autocorrelation: full normalized autocorrelation array (for plotting)
    """
    x = np.asarray(signal, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2 * max(min_period, 1):
        return 0, 0.0, np.zeros(max(n, 1))

    x = x - x.mean()
    var = np.dot(x, x)
    if var < 1e-12:
        # Flat signal — no periodic structure.
        return 0, 0.0, np.zeros(n)

    # Full autocorrelation via FFT-friendly np.correlate; normalize by variance.
    full = np.correlate(x, x, mode="full")
    autocorr = full[full.size // 2:] / var  # lags 0, 1, 2, ...

    # Search lags in [min_period, n//2] for the strongest absolute peak.
    hi = max(min_period + 1, n // 2)
    search = np.abs(autocorr[min_period:hi])
    if search.size == 0:
        return 0, 0.0, autocorr
    best = int(np.argmax(search))
    dominant_period = best + min_period
    strength = float(search[best])
    return dominant_period, strength, autocorr


def omniAttentionDispersion(attention: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Per-query-position attention dispersion (entropy of the attention weights).

    Each query token distributes attention over the key positions. Natural text
    has a characteristic spread; forced/steganographic tokens often attend in
    unusually concentrated (low-entropy) or unusually diffuse (high-entropy) ways.
    We average the per-head attention entropy to get one dispersion value per
    query position, which the detector z-scores like any other signal.

    Args:
        attention: Shape (n_heads, seq_len, seq_len) or (seq_len, seq_len).
                   Last axis is the key/value position (rows sum to ~1).

    Returns:
        Shape (seq_len,) per-query-position mean attention entropy (bits).
    """
    a = np.asarray(attention, dtype=np.float64)
    if a.ndim == 2:
        a = a[None, ...]  # (1, seq, seq)
    # Entropy over the key axis for each (head, query) → (n_heads, seq_len)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(a > 0, a * np.log2(a), 0.0)
    per_head = -np.sum(plogp, axis=-1)        # (n_heads, seq_len)
    return per_head.mean(axis=0).astype(np.float64)  # (seq_len,)
