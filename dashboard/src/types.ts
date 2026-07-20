// ============================================================================
// types.ts — TypeScript mirror of the Warden API schema (warden/middleware)
// ============================================================================

export type ThreatLevel = "CLEAN" | "SUSPICIOUS" | "HIGH" | "CRITICAL";

export type InputMode = "text" | "proxy" | "batch" | "sandbox";

export interface AnomalyPosition {
  position: number;
  entropy_z: number;
  norm_z: number;
  attention_z: number;
  kl: number;
  score: number;
}

export interface AnalyzeMetadata {
  seq_len?: number;
  entropy_mean?: number;
  entropy_std?: number;
  kl_max?: number;
  anomaly_density?: number;
  periodicity_score?: number;
  periodicity_period?: number;
  mode?: "absolute" | "comparative";
  [key: string]: unknown;
}

export interface AnalyzeResponse {
  threat_level: ThreatLevel;
  composite_score: number;
  anomaly_count: number;
  anomaly_positions: AnomalyPosition[];
  neutralized_text: string | null;
  neutralization_success: boolean | null;
  semantic_similarity: number | null;
  pipeline_latency_ms: number;
  stage_timings_ms: Record<string, number>;
  metadata: AnalyzeMetadata;
  periodicity_score: number;
  periodicity_period: number;
  entropy_timeseries: number[] | null;
  norm_timeseries: number[] | null;
  kl_timeseries: number[] | null;
  attention_timeseries: number[] | null;
  autocorrelation: number[] | null;
  // Client-only: present in demo mode, absent on live responses.
  error?: string;
}

export interface MetricsResponse {
  requests_total: number;
  threat_counts: Record<ThreatLevel, number>;
  active_ws_clients: number;
  uptime_s: number;
}

export interface BatchSummary {
  count: number;
  threat_counts: Record<ThreatLevel, number>;
  mean_score: number;
  mean_latency_ms: number;
}

export interface BatchResponse {
  results: AnalyzeResponse[];
  summary: BatchSummary;
}

export interface ProxyResponse {
  model: string;
  response: string;
  warden_analysis: AnalyzeResponse;
}

export interface SandboxResponse {
  model: string;
  hidden_text: string;
  cover_text: string;
  encoding_metadata: {
    bits_embedded: number;
    bits_requested: number;
    encoding_rate: number;
  };
  analysis?: AnalyzeResponse;
}

export interface WardenConfigResponse {
  interceptor: {
    analysis_model: string;
    hook_layers: number[];
    capture_attention: boolean;
    keep_full_probabilities: boolean;
  };
  detection: {
    entropy_z_threshold: number;
    kl_threshold: number;
    kl_z_threshold: number;
    norm_z_threshold: number;
    attention_z_threshold: number;
    rolling_window: number;
    periodicity_strength_threshold: number;
    [key: string]: unknown;
  };
  neutralizer: Record<string, unknown>;
  middleware: Record<string, unknown>;
}

// WebSocket event pushed on each completed analysis.
export interface VerdictEvent {
  type: "verdict";
  time: number;
  threat_level: ThreatLevel;
  composite_score: number;
  anomaly_count: number;
  pipeline_latency_ms: number;
  periodicity_score: number;
  mode: string;
  preview: string;
}

export interface HelloEvent {
  type: "hello";
  model: string;
  thresholds: Record<string, unknown>;
  metrics: { requests_total: number; threat_counts: Record<ThreatLevel, number> };
}

export type WardenSocketEvent = VerdictEvent | HelloEvent;

export const THREAT_COLORS: Record<ThreatLevel, string> = {
  CLEAN: "#00ff88",
  SUSPICIOUS: "#ffcc00",
  HIGH: "#ff6b35",
  CRITICAL: "#ff003c",
};

export const THREAT_ORDER: ThreatLevel[] = ["CLEAN", "SUSPICIOUS", "HIGH", "CRITICAL"];
