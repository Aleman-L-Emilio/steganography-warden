// ============================================================================
// demo.ts — Synthetic AnalyzeResponse for Demo Mode (no backend required)
// ============================================================================
// Produces signals shaped like the real pipeline output, with periodic stego
// artifacts so every chart (entropy / norm / KL / attention / periodicity)
// has something interesting to show.
// ============================================================================

import type { AnalyzeResponse, AnomalyPosition, ThreatLevel } from "../types";

const CADENCE = 7; // stego "encodes" a bit every 7th token after position 15

function autocorrelate(signal: number[]): number[] {
  const n = signal.length;
  const mean = signal.reduce((a, b) => a + b, 0) / n;
  const centered = signal.map((v) => v - mean);
  const variance = centered.reduce((a, b) => a + b * b, 0) || 1;
  const out: number[] = [];
  for (let lag = 0; lag < Math.floor(n / 2); lag++) {
    let s = 0;
    for (let i = 0; i + lag < n; i++) s += centered[i] * centered[i + lag];
    out.push(s / variance);
  }
  return out;
}

export function generateDemoResponse(strong = true): AnalyzeResponse {
  const len = 64;
  const isStego = (i: number) => strong && i % CADENCE === 3 && i > 15;

  const entropy = Array.from({ length: len }, (_, i) => {
    const base = 5.5 + Math.sin(i * 0.15) * 0.7 + (Math.random() - 0.5) * 0.35;
    return isStego(i) ? base - 2.6 + Math.random() * 0.4 : base;
  });
  const norm = Array.from({ length: len }, (_, i) => {
    const base = 12 + Math.sin(i * 0.1) * 2 + (Math.random() - 0.5) * 1.4;
    return isStego(i) ? base * 2.8 : base;
  });
  const kl = Array.from({ length: len }, (_, i) => {
    const base = 0.02 + Math.random() * 0.04;
    return isStego(i) ? 0.18 + Math.random() * 0.12 : base;
  });
  const attention = Array.from({ length: len }, (_, i) => {
    const base = 4.2 + Math.sin(i * 0.2) * 0.5 + (Math.random() - 0.5) * 0.3;
    return isStego(i) ? base - 2.8 + Math.random() * 0.4 : base; // sharper focus
  });

  const anomaly_positions: AnomalyPosition[] = [];
  for (let i = 0; i < len; i++) {
    if (isStego(i)) {
      anomaly_positions.push({
        position: i,
        entropy_z: 2.4 + Math.random() * 1.6,
        norm_z: 3.0 + Math.random() * 2.0,
        attention_z: 2.2 + Math.random() * 1.4,
        kl: kl[i],
        score: 0.55 + Math.random() * 0.4,
      });
    }
  }

  const autocorr = autocorrelate(entropy);
  const periodicity_score = strong ? 0.45 + Math.random() * 0.25 : 0.08 + Math.random() * 0.08;

  const composite = anomaly_positions.length > 3 ? 0.6 + Math.random() * 0.3 : 0.08 + Math.random() * 0.12;
  const threat_level: ThreatLevel =
    composite > 0.65 ? "CRITICAL" : composite > 0.35 ? "HIGH" : composite > 0.15 ? "SUSPICIOUS" : "CLEAN";

  const serious = threat_level === "HIGH" || threat_level === "CRITICAL";

  return {
    threat_level,
    composite_score: composite,
    anomaly_count: anomaly_positions.length,
    anomaly_positions,
    neutralized_text: serious ? "[neutralized — covert channel jammed, semantics preserved]" : null,
    neutralization_success: serious ? true : null,
    semantic_similarity: serious ? 0.86 + Math.random() * 0.1 : null,
    pipeline_latency_ms: 70 + Math.random() * 90,
    stage_timings_ms: {
      intercept: 42 + Math.random() * 25,
      detect: 14 + Math.random() * 18,
      neutralize: serious ? 12 + Math.random() * 16 : 0,
    },
    metadata: {
      seq_len: len,
      entropy_mean: entropy.reduce((a, b) => a + b, 0) / len,
      kl_max: Math.max(...kl),
      anomaly_density: anomaly_positions.length / len,
      periodicity_score,
      periodicity_period: CADENCE,
      mode: "absolute",
    },
    periodicity_score,
    periodicity_period: CADENCE,
    entropy_timeseries: entropy,
    norm_timeseries: norm,
    kl_timeseries: kl,
    attention_timeseries: attention,
    autocorrelation: autocorr,
  };
}
