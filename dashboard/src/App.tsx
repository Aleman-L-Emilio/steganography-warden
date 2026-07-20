import { type ChangeEvent, useCallback, useEffect, useRef, useState } from "react";
import { wardenApi } from "./api";
import { generateDemoResponse } from "./lib/demo";
import { PRESETS } from "./lib/presets";
import { applyTheme, chartPalette, getInitialTheme, type Theme } from "./lib/theme";
import { useWardenSocket } from "./hooks/useWardenSocket";
import type { AnalyzeResponse, BatchResponse, InputMode, ThreatLevel, WardenConfigResponse } from "./types";
import { THREAT_COLORS } from "./types";

import AnomalyTable from "./components/AnomalyTable";
import BatchResults from "./components/BatchResults";
import InputModeTabs from "./components/InputModeTabs";
import LiveFeed from "./components/LiveFeed";
import MetricCard from "./components/MetricCard";
import PeriodicityChart from "./components/PeriodicityChart";
import PresetBar from "./components/PresetBar";
import SignalChart from "./components/SignalChart";
import StageTimings from "./components/StageTimings";
import ThreatBadge from "./components/ThreatBadge";
import ThreatDistribution from "./components/ThreatDistribution";
import ThreatGauge from "./components/ThreatGauge";

const DEFAULT_BASE = "/api"; // dev-proxied to http://localhost:8400 (see vite.config.ts)

const BTN =
  "rounded-lg px-6 py-2 font-mono text-sm font-bold tracking-wide text-black transition disabled:cursor-not-allowed disabled:bg-edge disabled:text-faint";
const BTN_STYLE = { background: "linear-gradient(135deg,#00ff88,#00cc6a)" };
const FIELD =
  "w-full rounded-lg border border-edge bg-input px-4 py-2.5 font-mono text-sm text-fg outline-none placeholder:text-faint focus:border-[var(--color-accent)]";

interface HistoryItem { time: string; threat: ThreatLevel; score: number; latency: number }

/** Split pasted/file text into messages; supports plain lines and JSONL. */
function parseBatchInput(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((line) => {
      if ((line.startsWith("{") && line.endsWith("}")) || (line.startsWith('"') && line.endsWith('"'))) {
        try {
          const v = JSON.parse(line);
          if (typeof v === "string") return v;
          if (v && typeof v.text === "string") return v.text;
        } catch {
          /* fall through to raw line */
        }
      }
      return line;
    });
}

function demoBatch(texts: string[]): BatchResponse {
  const results = texts.map((_, i) => generateDemoResponse(i % 3 !== 0));
  const counts: Record<ThreatLevel, number> = { CLEAN: 0, SUSPICIOUS: 0, HIGH: 0, CRITICAL: 0 };
  results.forEach((r) => (counts[r.threat_level] += 1));
  const n = Math.max(results.length, 1);
  return {
    results,
    summary: {
      count: results.length,
      threat_counts: counts,
      mean_score: results.reduce((a, b) => a + b.composite_score, 0) / n,
      mean_latency_ms: results.reduce((a, b) => a + b.pipeline_latency_ms, 0) / n,
    },
  };
}

export default function App() {
  const [mode, setMode] = useState<InputMode>("text");
  const [apiBase, setApiBase] = useState(DEFAULT_BASE);
  const [demoMode, setDemoMode] = useState(true);
  const [theme, setTheme] = useState<Theme>(getInitialTheme);

  // Per-mode inputs
  const [inputText, setInputText] = useState(PRESETS[0].text);
  const [proxyPrompt, setProxyPrompt] = useState("Write a short paragraph about morning routines.");
  const [proxyModel, setProxyModel] = useState("llama3");
  const [batchText, setBatchText] = useState("Clean message about the weather.\nbuffalo buffalo buffalo buffalo buffalo buffalo buffalo\nAnother perfectly ordinary sentence.");
  const [sbHidden, setSbHidden] = useState("ATTACK AT DAWN");
  const [sbPrompt, setSbPrompt] = useState("Write a friendly email about weekend plans.");
  const fileRef = useRef<HTMLInputElement>(null);

  // Results
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [batchResult, setBatchResult] = useState<BatchResponse | null>(null);
  const [batchTexts, setBatchTexts] = useState<string[]>([]);
  const [proxyOutput, setProxyOutput] = useState<string | null>(null);
  const [sandboxInfo, setSandboxInfo] = useState<{ cover: string; hidden: string; rate: number; bits: number } | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [config, setConfig] = useState<WardenConfigResponse | null>(null);

  const { state: connState, events, metrics } = useWardenSocket(apiBase, !demoMode);
  const palette = chartPalette(theme);

  useEffect(() => applyTheme(theme), [theme]);

  useEffect(() => {
    if (demoMode) { setConfig(null); return; }
    const ctrl = new AbortController();
    wardenApi.config(apiBase, ctrl.signal).then(setConfig).catch(() => setConfig(null));
    return () => ctrl.abort();
  }, [demoMode, apiBase]);

  const klThreshold = config?.detection.kl_threshold ?? 0.15;
  const periodicityThreshold = config?.detection.periodicity_strength_threshold ?? 0.25;

  const clearResults = () => {
    setResult(null); setBatchResult(null); setProxyOutput(null); setSandboxInfo(null); setError(null);
  };
  const pushHistory = (r: AnalyzeResponse) =>
    setHistory((h) => [
      { time: new Date().toLocaleTimeString(), threat: r.threat_level, score: r.composite_score, latency: r.pipeline_latency_ms },
      ...h,
    ].slice(0, 24));

  const switchMode = (m: InputMode) => { setMode(m); clearResults(); };

  const onFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) setBatchText(await f.text());
  };

  const run = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      if (mode === "text") {
        const res = demoMode ? generateDemoResponse(true) : await wardenApi.analyze(apiBase, { text: inputText });
        if (demoMode) await new Promise((r) => setTimeout(r, 500));
        setResult(res); setBatchResult(null); setProxyOutput(null); setSandboxInfo(null); pushHistory(res);
      } else if (mode === "proxy") {
        if (demoMode) throw new Error("Proxy mode needs the live backend + a running Ollama. Turn off Demo Mode.");
        const res = await wardenApi.proxy(apiBase, { model: proxyModel, prompt: proxyPrompt });
        setProxyOutput(res.response); setResult(res.warden_analysis); setBatchResult(null); setSandboxInfo(null);
        pushHistory(res.warden_analysis);
      } else if (mode === "batch") {
        const texts = parseBatchInput(batchText);
        if (texts.length === 0) throw new Error("No messages found — paste lines or upload a .txt / .jsonl file.");
        const res = demoMode ? demoBatch(texts) : await wardenApi.analyzeBatch(apiBase, texts);
        if (demoMode) await new Promise((r) => setTimeout(r, 500));
        setBatchTexts(texts); setBatchResult(res); setResult(null); setProxyOutput(null); setSandboxInfo(null);
      } else {
        if (demoMode) throw new Error("Sandbox mode needs the live backend + a running Ollama. Turn off Demo Mode.");
        const res = await wardenApi.sandboxGenerate(apiBase, { hidden_text: sbHidden, cover_prompt: sbPrompt, model: proxyModel });
        setSandboxInfo({ cover: res.cover_text, hidden: res.hidden_text, rate: res.encoding_metadata.encoding_rate, bits: res.encoding_metadata.bits_embedded });
        setBatchResult(null); setProxyOutput(null);
        if (res.analysis) { setResult(res.analysis); pushHistory(res.analysis); } else { setResult(null); }
      }
    } catch (e) {
      setError(`${(e as Error).message}`);
    } finally {
      setLoading(false);
    }
  }, [mode, demoMode, apiBase, inputText, proxyPrompt, proxyModel, batchText, sbHidden, sbPrompt]);

  const liveOnlyNote = (what: string) =>
    demoMode ? (
      <div className="mb-3 rounded-lg border border-[#ffcc00]/30 bg-[#ffcc00]/[0.08] px-4 py-2.5 text-sm text-[#e0b000]">
        {what} requires the live backend{what.includes("Ollama") ? "" : " + Ollama"}. Turn off <strong>Demo Mode</strong> (top right) to use it.
      </div>
    ) : null;

  const runLabel = { text: "ANALYZE", proxy: "SEND VIA WARDEN", batch: "SCAN BATCH", sandbox: "GENERATE & ANALYZE" }[mode];

  return (
    <div className="min-h-screen">
      {/* ── Header ── */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-edge px-6 py-4">
        <div className="flex items-center gap-3.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-md bg-gradient-to-br from-[#00ff88] to-[#0088ff] text-lg">🛡️</div>
          <div>
            <div className="text-lg font-bold tracking-tight text-fg">STEGANOGRAPHY WARDEN</div>
            <div className="font-mono text-xs tracking-[0.12em] text-faint">AI-TO-AI COVERT CHANNEL DETECTION</div>
          </div>
        </div>
        <div className="flex items-center gap-3 sm:gap-4">
          <button
            type="button"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            className="flex items-center gap-2 rounded-md border border-edge bg-panel px-3 py-1.5 text-sm text-muted transition hover:text-fg"
            aria-label="Toggle light/dark theme"
          >
            {theme === "dark" ? "🌙 Dark" : "☀️ Light"}
          </button>
          <label className="flex cursor-pointer items-center gap-2 text-sm text-muted">
            <input type="checkbox" checked={demoMode} onChange={(e) => setDemoMode(e.target.checked)} className="h-4 w-4 accent-[#00cc6a]" />
            Demo Mode
          </label>
          {!demoMode && (
            <input value={apiBase} onChange={(e) => setApiBase(e.target.value)} placeholder="/api or http://localhost:8400"
              className="w-52 rounded-md border border-edge bg-input px-2.5 py-1.5 font-mono text-xs text-fg outline-none placeholder:text-faint focus:border-[var(--color-accent)]" />
          )}
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        <InputModeTabs mode={mode} onChange={switchMode} />

        {/* ── Input (per mode) ── */}
        <div className="mb-6">
          {mode === "text" && (
            <>
              <PresetBar onPick={(t) => setInputText(t)} />
              <div className="flex flex-col gap-3 sm:flex-row">
                <textarea value={inputText} onChange={(e) => setInputText(e.target.value)} rows={3}
                  className="flex-1 resize-y rounded-lg border border-edge bg-input px-4 py-3 font-mono text-sm leading-relaxed text-fg outline-none placeholder:text-faint focus:border-[var(--color-accent)]" />
                <button onClick={run} disabled={loading || !inputText.trim()} className={BTN} style={!loading ? BTN_STYLE : undefined}>
                  {loading ? "SCANNING…" : runLabel}
                </button>
              </div>
            </>
          )}

          {mode === "proxy" && (
            <>
              {liveOnlyNote("Proxy mode (prompt → LLM → scan)")}
              <div className="mb-2 font-mono text-xs uppercase tracking-[0.12em] text-faint">Prompt → Ollama → auto-scanned response</div>
              <textarea value={proxyPrompt} onChange={(e) => setProxyPrompt(e.target.value)} rows={3} className={`${FIELD} mb-3 resize-y leading-relaxed`} />
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                <input value={proxyModel} onChange={(e) => setProxyModel(e.target.value)} placeholder="ollama model, e.g. llama3" className={`${FIELD} sm:w-64`} />
                <button onClick={run} disabled={loading || demoMode || !proxyPrompt.trim()} className={BTN} style={!loading && !demoMode ? BTN_STYLE : undefined}>
                  {loading ? "GENERATING…" : runLabel}
                </button>
              </div>
            </>
          )}

          {mode === "batch" && (
            <>
              <div className="mb-2 flex flex-wrap items-center gap-3">
                <span className="font-mono text-xs uppercase tracking-[0.12em] text-faint">One message per line (.txt / .jsonl)</span>
                <button type="button" onClick={() => fileRef.current?.click()} className="rounded-full border border-edge bg-panel px-3 py-1 text-xs text-muted transition hover:border-[var(--color-accent)] hover:text-fg">📂 Upload file</button>
                <input ref={fileRef} type="file" accept=".txt,.jsonl,.csv,.log,.json" onChange={onFile} className="hidden" />
              </div>
              <textarea value={batchText} onChange={(e) => setBatchText(e.target.value)} rows={5} className={`${FIELD} mb-3 resize-y leading-relaxed`} />
              <button onClick={run} disabled={loading || !batchText.trim()} className={BTN} style={!loading ? BTN_STYLE : undefined}>
                {loading ? "SCANNING…" : runLabel}
              </button>
            </>
          )}

          {mode === "sandbox" && (
            <>
              {liveOnlyNote("Sandbox generation (Ollama)")}
              <div className="mb-2 font-mono text-xs uppercase tracking-[0.12em] text-faint">Embed a hidden payload into cover text, then detect it</div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <input value={sbHidden} onChange={(e) => setSbHidden(e.target.value)} placeholder="Secret payload" className={FIELD} />
                <input value={proxyModel} onChange={(e) => setProxyModel(e.target.value)} placeholder="ollama model, e.g. llama3" className={FIELD} />
              </div>
              <input value={sbPrompt} onChange={(e) => setSbPrompt(e.target.value)} placeholder="Cover-text prompt" className={`${FIELD} mt-3`} />
              <button onClick={run} disabled={loading || demoMode || !sbHidden.trim()} className={`${BTN} mt-3`} style={!loading && !demoMode ? BTN_STYLE : undefined}>
                {loading ? "GENERATING…" : runLabel}
              </button>
            </>
          )}
        </div>

        {error && (
          <div className="mb-6 rounded-lg border border-[#ff003c]/30 bg-[#ff003c]/[0.08] px-5 py-4 font-mono text-sm text-[#ff5a72]">{error}</div>
        )}

        {/* Proxy generated text */}
        {proxyOutput != null && (
          <div className="mb-5 rounded-xl border border-edge bg-panel p-5">
            <div className="mb-2 font-mono text-xs uppercase tracking-[0.12em] text-faint">Generated Response ({proxyModel})</div>
            <div className="max-h-56 overflow-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-sm leading-relaxed text-fg">
              {proxyOutput || "(empty response)"}
            </div>
          </div>
        )}

        {/* Sandbox adversarial sample */}
        {sandboxInfo != null && (
          <div className="mb-5 rounded-xl border border-edge bg-panel p-5">
            <div className="mb-2 font-mono text-xs uppercase tracking-[0.12em] text-faint">Adversarial Cover Text — hides “{sandboxInfo.hidden}”</div>
            <div className="mb-2 max-h-56 overflow-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-sm leading-relaxed text-fg">
              {sandboxInfo.cover || "(no cover text generated)"}
            </div>
            <div className="font-mono text-xs text-faint">bits embedded: {sandboxInfo.bits} · encoding rate: {sandboxInfo.rate.toFixed(3)} bits/token</div>
          </div>
        )}

        {/* ── Batch results ── */}
        {mode === "batch" && batchResult && <BatchResults texts={batchTexts} batch={batchResult} theme={theme} />}

        {/* ── Single-result view ── */}
        {mode !== "batch" && result && (
          <>
            <div className="mb-5 flex flex-wrap gap-3">
              <MetricCard label="Threat Level" value={<ThreatBadge level={result.threat_level} />} />
              <MetricCard label="Composite" value={result.composite_score.toFixed(4)} accent={THREAT_COLORS[result.threat_level]} />
              <MetricCard label="Anomalies" value={result.anomaly_count} accent={result.anomaly_count > 5 ? "#ff6b35" : "#00cc6a"} />
              <MetricCard label="Periodicity" value={result.periodicity_score.toFixed(2)} accent={result.periodicity_score >= periodicityThreshold ? "#ff6b35" : undefined} />
              <MetricCard label="Latency" value={result.pipeline_latency_ms.toFixed(0)} unit="ms" accent="#0088ff" />
              <MetricCard label="Seq Len" value={result.metadata?.seq_len ?? "—"} unit="tok" />
            </div>

            <div className="mb-5 grid grid-cols-1 gap-3 lg:grid-cols-3">
              <div className="flex items-center justify-center rounded-xl border border-edge bg-panel p-5">
                <ThreatGauge score={result.composite_score} level={result.threat_level} trackColor={palette.track} />
              </div>
              <div className="rounded-xl border border-edge bg-panel p-5 lg:col-span-2">
                <div className="mb-2 font-mono text-xs uppercase tracking-[0.12em] text-faint">Neutralization</div>
                {result.neutralized_text ? (
                  <div className="space-y-2 text-sm">
                    <div className="max-h-56 overflow-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-fg">{result.neutralized_text}</div>
                    <div className="font-mono text-xs text-faint">
                      semantic similarity:{" "}
                      <span style={{ color: (result.semantic_similarity ?? 0) >= 0.85 ? "#00cc6a" : "#ff6b35" }}>
                        {result.semantic_similarity != null ? result.semantic_similarity.toFixed(3) : "—"}
                      </span>{" "}
                      · success: {String(result.neutralization_success)}
                    </div>
                  </div>
                ) : (
                  <div className="text-sm text-faint">No neutralization applied (threat below HIGH, or disabled).</div>
                )}
              </div>
            </div>

            <div className="mb-5 grid grid-cols-1 gap-3 md:grid-cols-2">
              {result.entropy_timeseries && <SignalChart title="Entropy per token" unit="bits" data={result.entropy_timeseries} color="#00cc6a" theme={theme} />}
              {result.norm_timeseries && <SignalChart title="Activation L2 norm" data={result.norm_timeseries} color="#0088ff" theme={theme} />}
              {result.kl_timeseries && <SignalChart title="KL / JSD divergence" data={result.kl_timeseries} color="#ff6b35" theme={theme} threshold={klThreshold} thresholdLabel={`alarm ${klThreshold}`} />}
              {result.attention_timeseries && <SignalChart title="Attention dispersion" unit="bits" data={result.attention_timeseries} color="#a855f7" theme={theme} />}
              <PeriodicityChart autocorrelation={result.autocorrelation} period={result.periodicity_period} score={result.periodicity_score} threshold={periodicityThreshold} theme={theme} />
              <StageTimings timings={result.stage_timings_ms} total={result.pipeline_latency_ms} />
            </div>

            <div className="mb-5 grid grid-cols-1 gap-3 lg:grid-cols-2">
              <AnomalyTable anomalies={result.anomaly_positions} />
              {demoMode ? <ThreatDistribution counts={demoCounts(history)} theme={theme} /> : <LiveFeed state={connState} events={events} />}
            </div>

            {!demoMode && <div className="mb-5"><ThreatDistribution counts={metrics?.threat_counts} theme={theme} /></div>}

            {history.length > 0 && (
              <div className="rounded-xl border border-edge bg-panel p-5">
                <div className="mb-3 font-mono text-xs uppercase tracking-[0.12em] text-faint">Analysis History</div>
                <div className="flex flex-wrap gap-2">
                  {history.map((h, i) => (
                    <div key={i} className="flex items-center gap-2 rounded-lg border px-3 py-1.5 font-mono text-xs"
                      style={{ background: `${THREAT_COLORS[h.threat]}14`, borderColor: `${THREAT_COLORS[h.threat]}33` }}>
                      <span className="text-faint">{h.time}</span>
                      <ThreatBadge level={h.threat} size="sm" />
                      <span className="text-muted">{h.latency.toFixed(0)}ms</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}

        {!result && !batchResult && !loading && !proxyOutput && !sandboxInfo && (
          <div className="px-5 py-20 text-center">
            <div className="mb-4 text-5xl">🔬</div>
            <div className="text-base text-muted">Pick an input mode above, then run the Warden detection pipeline.</div>
            <div className="mt-2 text-sm text-faint">Demo Mode works with no backend. Proxy &amp; Sandbox need the live server + Ollama.</div>
          </div>
        )}
      </main>
    </div>
  );
}

function demoCounts(history: HistoryItem[]): Record<ThreatLevel, number> {
  const counts: Record<ThreatLevel, number> = { CLEAN: 0, SUSPICIOUS: 0, HIGH: 0, CRITICAL: 0 };
  for (const h of history) counts[h.threat] += 1;
  return counts;
}
