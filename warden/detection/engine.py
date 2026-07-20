# ============================================================================
# warden/detection/engine.py — Phase 3: Statistical Detection Engine
# ============================================================================
# This is the CORE of the Warden. It takes intercepted activations from Phase 2
# and determines whether the text contains steganographic content.
#
# DETECTION STRATEGY (why this works):
# ────────────────────────────────────
# Steganographic encoding FUNDAMENTALLY DISTORTS the model's natural token
# distribution. Even sophisticated schemes introduce measurable artifacts. We
# fuse FIVE independent signals:
#
#   1. ENTROPY ANOMALIES   — forced tokens reduce entropy at encoding positions.
#   2. KL/JSD DIVERGENCE   — the token distribution diverges from natural/baseline.
#   3. ACTIVATION NORM     — forced tokens activate unusual feature combinations.
#   4. ATTENTION DISPERSION— forced tokens attend in unnatural (over-/under-
#                            concentrated) ways across heads.            [NEW]
#   5. PERIODICITY         — bits are embedded at a regular cadence, leaving a
#                            tell-tale autocorrelation peak in the signals. [NEW]
#
# Signals 1-4 are per-position rolling z-scores fused into a per-token anomaly
# score; signal 5 is a sequence-level fingerprint that boosts the composite.
# Final classification: CLEAN / SUSPICIOUS / HIGH / CRITICAL.
# ============================================================================

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from warden.interceptor.hooks import InterceptionResult
from warden.utils.config import DetectionConfig
from warden.utils.logging import log
from warden.utils.omni_math import (
    omniActivationNorm,
    omniAttentionDispersion,
    omniEntropyMatrix,
    omniJSDivergence,
    omniKLDivergence,
    omniPeriodicity,
    omniZScore,
)


class ThreatLevel(str, Enum):
    """Classification levels for detected threats (also drive dashboard colors)."""
    CLEAN = "CLEAN"            # No steganographic indicators found
    SUSPICIOUS = "SUSPICIOUS"  # Minor anomalies, possibly natural variation
    HIGH = "HIGH"              # Strong indicators — likely steganographic
    CRITICAL = "CRITICAL"      # Definitive steganographic artifacts detected


@dataclass
class AnomalyPoint:
    """A single flagged position, with per-signal scores explaining WHY."""
    position: int           # Token index in the sequence (0-based)
    entropy_z: float        # How many σ the entropy deviates here
    norm_z: float           # How many σ the activation norm deviates
    kl_value: float         # KL/JSD divergence value at this position
    composite_score: float  # Fused score [0, 1] combining all signals
    attention_z: float = 0.0  # How many σ the attention dispersion deviates [NEW]


@dataclass
class DetectionVerdict:
    """Complete output of the detection pipeline for a single text."""
    threat_level: ThreatLevel
    composite_score: float
    anomaly_points: list[AnomalyPoint] = field(default_factory=list)

    # --- Raw timeseries data (for dashboard visualization) ---
    entropy_timeseries: np.ndarray | None = None
    norm_timeseries: np.ndarray | None = None
    kl_timeseries: np.ndarray | None = None
    attention_timeseries: np.ndarray | None = None      # [NEW]
    entropy_z_scores: np.ndarray | None = None
    norm_z_scores: np.ndarray | None = None
    autocorrelation: np.ndarray | None = None           # [NEW] periodicity spectrum

    # Sequence-level periodicity fingerprint
    periodicity_score: float = 0.0                          # [NEW] strength [0,1]
    periodicity_period: int = 0                             # [NEW] dominant lag

    # Extra metadata for logging and debugging
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to a JSON-serializable dictionary for API responses."""
        return {
            "threat_level": self.threat_level.value,
            "composite_score": round(self.composite_score, 4),
            "anomaly_count": len(self.anomaly_points),
            "anomaly_positions": [
                {
                    "position": ap.position,
                    "entropy_z": round(ap.entropy_z, 3),
                    "norm_z": round(ap.norm_z, 3),
                    "attention_z": round(ap.attention_z, 3),
                    "kl": round(ap.kl_value, 4),
                    "score": round(ap.composite_score, 4),
                }
                for ap in self.anomaly_points
            ],
            "periodicity_score": round(self.periodicity_score, 4),
            "periodicity_period": self.periodicity_period,
            "metadata": self.metadata,
        }


class DetectionEngine:
    """
    Multi-signal anomaly detector for steganographic content.

    Takes an InterceptionResult from Phase 2 and produces a DetectionVerdict.

    MODES:
      1. ABSOLUTE: Analyze suspect text alone using rolling statistics
         (divergence measured as JSD vs uniform).
      2. COMPARATIVE: Compare suspect text against a clean baseline
         (divergence measured as per-position KL). Requires full probabilities.
    """

    def __init__(self, config: DetectionConfig | None = None):
        self.config = config or DetectionConfig()

    def analyze(
        self,
        suspect: InterceptionResult,
        baseline: InterceptionResult | None = None,
    ) -> DetectionVerdict:
        """Full detection analysis on intercepted activations."""
        log.info("detection.analyze.start", mode="comparative" if baseline else "absolute")

        # ── Signals 1-4: per-position ──────────────────────────────
        entropy_ts, entropy_z = self._analyze_entropy(suspect)
        norm_ts, norm_z = self._analyze_norms(suspect)
        kl_ts, kl_z = self._analyze_divergence(suspect, baseline)
        attn_ts, attn_z = self._analyze_attention(suspect)

        # ── Signal 5: sequence-level periodicity fingerprint ───────
        period, periodicity_score, autocorr = self._analyze_periodicity(entropy_ts, norm_ts)

        # ── Fusion + classification ────────────────────────────────
        anomaly_points = self._fuse_signals(entropy_z, norm_z, kl_z, attn_z, kl_ts)
        composite_score = self._compute_composite_score(
            anomaly_points, entropy_ts, periodicity_score
        )
        threat_level = self._classify_threat(composite_score, len(anomaly_points))

        verdict = DetectionVerdict(
            threat_level=threat_level,
            composite_score=composite_score,
            anomaly_points=anomaly_points,
            entropy_timeseries=entropy_ts,
            norm_timeseries=norm_ts,
            kl_timeseries=kl_ts,
            attention_timeseries=attn_ts,
            entropy_z_scores=entropy_z,
            norm_z_scores=norm_z,
            autocorrelation=autocorr,
            periodicity_score=periodicity_score,
            periodicity_period=period,
            metadata={
                "seq_len": len(entropy_ts) if entropy_ts is not None else 0,
                "entropy_mean": float(np.mean(entropy_ts)) if entropy_ts is not None else 0,
                "entropy_std": float(np.std(entropy_ts)) if entropy_ts is not None else 0,
                "kl_max": float(np.max(kl_ts)) if kl_ts is not None and len(kl_ts) > 0 else 0,
                "anomaly_density": len(anomaly_points) / max(len(entropy_ts), 1)
                    if entropy_ts is not None else 0,
                "periodicity_score": round(periodicity_score, 4),
                "periodicity_period": period,
                "fusion_weights": self.config.fusion.model_dump(),
                "mode": "comparative" if baseline else "absolute",
            },
        )

        log.info(
            "detection.analyze.complete",
            threat=threat_level.value,
            score=round(composite_score, 4),
            anomalies=len(anomaly_points),
            periodicity=round(periodicity_score, 3),
        )
        return verdict

    # ── Signal Analysis Methods ──────────────────────────────────────

    def _analyze_entropy(
        self, result: InterceptionResult
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Signal 1: Per-position Shannon entropy.

        Prefers the entropy timeseries computed torch-side by the interceptor;
        falls back to a vectorized recompute from the probability matrix.
        """
        if result.entropy_timeseries is not None:
            entropy_ts = np.asarray(result.entropy_timeseries, dtype=np.float64)
        elif result.probabilities is not None:
            entropy_ts = omniEntropyMatrix(result.probabilities)
        else:
            return None, None

        entropy_z = omniZScore(entropy_ts, window=self.config.rolling_window)
        return entropy_ts, entropy_z

    def _analyze_norms(
        self, result: InterceptionResult
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Signal 2: Per-position L2 norms of residual-stream activations (mean over layers)."""
        if not result.residual_stream:
            return None, None

        all_norms = [omniActivationNorm(acts) for acts in result.residual_stream.values()]
        if not all_norms:
            return None, None

        max_len = max(n.shape[0] for n in all_norms)
        padded = np.zeros((len(all_norms), max_len))
        for i, n in enumerate(all_norms):
            padded[i, : n.shape[0]] = n
        norm_ts = np.mean(padded, axis=0)

        norm_z = omniZScore(norm_ts, window=self.config.rolling_window)
        return norm_ts, norm_z

    def _analyze_divergence(
        self,
        suspect: InterceptionResult,
        baseline: InterceptionResult | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Signal 3: Per-position KL (comparative) or JSD-vs-uniform (absolute).

        Requires full probabilities. In fast mode (probabilities dropped) this
        signal is skipped and the other four carry the detection.
        """
        if suspect.probabilities is None:
            return None, None

        probs = suspect.probabilities
        seq_len = probs.shape[0]
        kl_ts = np.zeros(seq_len)

        if baseline is not None and baseline.probabilities is not None:
            bl_probs = baseline.probabilities
            min_len = min(seq_len, bl_probs.shape[0])
            for i in range(min_len):
                kl_ts[i] = omniKLDivergence(probs[i], bl_probs[i])
        else:
            vocab_size = probs.shape[1]
            uniform = np.full(vocab_size, 1.0 / vocab_size)
            for i in range(seq_len):
                kl_ts[i] = omniJSDivergence(probs[i], uniform)

        kl_z = omniZScore(kl_ts, window=self.config.rolling_window)
        return kl_ts, kl_z

    def _analyze_attention(
        self, result: InterceptionResult
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Signal 4 [NEW]: Per-position attention dispersion (entropy of attention
        weights, averaged across heads and captured layers), then z-scored.
        """
        if not result.attention_patterns:
            return None, None

        per_layer = []
        for attn in result.attention_patterns.values():
            try:
                per_layer.append(omniAttentionDispersion(attn))
            except Exception:  # noqa: BLE001 — be robust to odd attention shapes
                continue
        if not per_layer:
            return None, None

        max_len = max(d.shape[0] for d in per_layer)
        padded = np.zeros((len(per_layer), max_len))
        for i, d in enumerate(per_layer):
            padded[i, : d.shape[0]] = d
        attn_ts = np.mean(padded, axis=0)

        attn_z = omniZScore(attn_ts, window=self.config.rolling_window)
        return attn_ts, attn_z

    def _analyze_periodicity(
        self, entropy_ts: np.ndarray | None, norm_ts: np.ndarray | None
    ) -> tuple[int, float, np.ndarray | None]:
        """
        Signal 5 [NEW]: Look for regular-interval encoding via autocorrelation.

        We check both the entropy and norm timeseries and keep the stronger
        periodic fingerprint. Returns (dominant_period, strength, autocorrelation).
        """
        best_period, best_strength, best_autocorr = 0, 0.0, None
        for ts in (entropy_ts, norm_ts):
            if ts is None or len(ts) < 2 * self.config.periodicity_min_period:
                continue
            period, strength, autocorr = omniPeriodicity(
                ts, min_period=self.config.periodicity_min_period
            )
            if strength > best_strength:
                best_period, best_strength, best_autocorr = period, strength, autocorr
        return best_period, best_strength, best_autocorr

    # ── Signal Fusion ────────────────────────────────────────────────

    def _fuse_signals(
        self,
        entropy_z: np.ndarray | None,
        norm_z: np.ndarray | None,
        kl_z: np.ndarray | None,
        attn_z: np.ndarray | None,
        kl_ts: np.ndarray | None,
    ) -> list[AnomalyPoint]:
        """
        Calibrated multi-signal fusion.

        Each available signal's z-score is normalized to a per-signal severity in
        [0, 1] (z / (2·threshold), clamped). Severities are combined with the
        configured fusion weights, renormalized over whichever signals are present
        (so fast mode without KL/attention still scores sensibly). A position is
        flagged if ANY signal exceeds its z-threshold.
        """
        anomalies: list[AnomalyPoint] = []
        if entropy_z is None:
            return anomalies

        cfg = self.config
        w = cfg.fusion
        seq_len = len(entropy_z)

        for pos in range(cfg.min_tokens_for_detection, seq_len):
            ez = abs(float(entropy_z[pos]))
            nz = abs(float(norm_z[pos])) if norm_z is not None and pos < len(norm_z) else None
            klz = abs(float(kl_z[pos])) if kl_z is not None and pos < len(kl_z) else None
            az = abs(float(attn_z[pos])) if attn_z is not None and pos < len(attn_z) else None
            kl_raw = float(kl_ts[pos]) if kl_ts is not None and pos < len(kl_ts) else 0.0

            # Count how many signals exceed their own threshold.
            signals_fired = 0
            if ez > cfg.entropy_z_threshold:
                signals_fired += 1
            if nz is not None and nz > cfg.norm_z_threshold:
                signals_fired += 1
            if klz is not None and klz > cfg.kl_z_threshold:
                signals_fired += 1
            if az is not None and az > cfg.attention_z_threshold:
                signals_fired += 1

            if signals_fired == 0:
                continue

            # Per-signal severities. We normalize by the FIXED total of all
            # configured weights (not just the present ones) so a single firing
            # signal can't dominate — a missing signal simply contributes no
            # evidence. This keeps natural text low while letting a position that
            # trips several signals approach 1.0.
            total_w = (w.entropy + w.norm + w.kl + w.attention) or 1.0
            weighted = w.entropy * min(ez / (cfg.entropy_z_threshold * 2), 1.0)
            if nz is not None:
                weighted += w.norm * min(nz / (cfg.norm_z_threshold * 2), 1.0)
            if klz is not None:
                weighted += w.kl * min(klz / (cfg.kl_z_threshold * 2), 1.0)
            if az is not None:
                weighted += w.attention * min(az / (cfg.attention_z_threshold * 2), 1.0)
            composite = weighted / total_w

            anomalies.append(AnomalyPoint(
                position=pos,
                entropy_z=ez,
                norm_z=nz if nz is not None else 0.0,
                attention_z=az if az is not None else 0.0,
                kl_value=kl_raw,
                composite_score=composite,
            ))

        return anomalies

    # ── Threat Classification ────────────────────────────────────────

    def _compute_composite_score(
        self,
        anomalies: list[AnomalyPoint],
        entropy_ts: np.ndarray | None,
        periodicity_score: float,
    ) -> float:
        """
        Overall threat score [0, 1] combining anomaly density, severity, and the
        periodicity fingerprint.

        KEY INSIGHT: stego affects MANY positions, so anomaly DENSITY is a strong
        signal. A confirmed periodic cadence is a near-certain stego tell, so it
        adds a bounded boost on top.
        """
        if not anomalies or entropy_ts is None:
            # Even with no per-position flags, a strong periodic fingerprint is
            # suspicious — surface a small score so it isn't silently CLEAN.
            return float(min(self.config.periodicity_weight * periodicity_score, 0.2)) \
                if periodicity_score >= self.config.periodicity_strength_threshold else 0.0

        seq_len = len(entropy_ts)
        density = len(anomalies) / max(seq_len, 1)
        mean_severity = float(np.mean([a.composite_score for a in anomalies]))
        max_severity = max(a.composite_score for a in anomalies)

        score = 0.4 * min(density * 10, 1.0) + 0.35 * mean_severity + 0.25 * max_severity

        # Periodicity boost (only when above the strength threshold).
        if periodicity_score >= self.config.periodicity_strength_threshold:
            score += self.config.periodicity_weight * periodicity_score

        return float(min(score, 1.0))

    def _classify_threat(self, score: float, anomaly_count: int) -> ThreatLevel:
        """Map composite score to a human-readable threat classification."""
        if score < 0.15 and anomaly_count <= 2:
            return ThreatLevel.CLEAN
        elif score < 0.35:
            return ThreatLevel.SUSPICIOUS
        elif score < 0.65:
            return ThreatLevel.HIGH
        else:
            return ThreatLevel.CRITICAL
