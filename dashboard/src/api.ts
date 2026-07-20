// ============================================================================
// api.ts — Thin client for the Warden FastAPI backend
// ============================================================================
// The base URL is configurable from the UI. In dev, the default "/api" is
// proxied to http://localhost:8400 by vite.config.ts (so no CORS needed).
// ============================================================================

import type {
  AnalyzeResponse,
  BatchResponse,
  MetricsResponse,
  ProxyResponse,
  SandboxResponse,
  WardenConfigResponse,
} from "./types";

export interface AnalyzeBody {
  text: string;
  baseline_text?: string;
  neutralize?: boolean;
}

export interface ProxyBody {
  model: string;
  prompt: string;
  temperature?: number;
  max_tokens?: number;
}

export interface SandboxBody {
  hidden_text: string;
  cover_prompt: string;
  model?: string;
  max_tokens?: number;
  analyze?: boolean;
}

async function postJSON<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!resp.ok) {
    throw new Error(`${resp.status} ${resp.statusText}`);
  }
  return resp.json() as Promise<T>;
}

async function getJSON<T>(url: string, signal?: AbortSignal): Promise<T> {
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
  return resp.json() as Promise<T>;
}

/** Normalize a base URL ("", "http://host:8400", "/api") into a clean prefix. */
export function normalizeBase(base: string): string {
  return base.replace(/\/+$/, "");
}

/** Derive the WebSocket URL for /ws/stream from an HTTP base URL. */
export function socketUrl(base: string): string {
  const b = normalizeBase(base);
  if (b.startsWith("http")) return b.replace(/^http/, "ws") + "/ws/stream";
  // Relative base (e.g. "/api" or "") → resolve against the current origin.
  const origin = window.location.origin.replace(/^http/, "ws");
  const path = b === "/api" ? "/ws/stream" : `${b}/ws/stream`;
  return origin + path;
}

export const wardenApi = {
  analyze: (base: string, body: AnalyzeBody, signal?: AbortSignal) =>
    postJSON<AnalyzeResponse>(`${normalizeBase(base)}/v1/analyze`, { neutralize: true, ...body }, signal),
  analyzeBatch: (base: string, texts: string[], neutralize = false, signal?: AbortSignal) =>
    postJSON<BatchResponse>(`${normalizeBase(base)}/v1/analyze_batch`, { texts, neutralize }, signal),
  proxy: (base: string, body: ProxyBody, signal?: AbortSignal) =>
    postJSON<ProxyResponse>(`${normalizeBase(base)}/v1/proxy`, body, signal),
  sandboxGenerate: (base: string, body: SandboxBody, signal?: AbortSignal) =>
    postJSON<SandboxResponse>(`${normalizeBase(base)}/v1/sandbox/generate`, { analyze: true, ...body }, signal),
  metrics: (base: string, signal?: AbortSignal) =>
    getJSON<MetricsResponse>(`${normalizeBase(base)}/metrics`, signal),
  config: (base: string, signal?: AbortSignal) =>
    getJSON<WardenConfigResponse>(`${normalizeBase(base)}/v1/config`, signal),
  health: (base: string, signal?: AbortSignal) =>
    getJSON<{ status: string; model_loaded: boolean; uptime_s: number }>(
      `${normalizeBase(base)}/health`,
      signal,
    ),
};
