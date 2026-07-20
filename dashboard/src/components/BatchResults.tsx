import type { Theme } from "../lib/theme";
import type { BatchResponse } from "../types";
import { THREAT_COLORS } from "../types";
import MetricCard from "./MetricCard";
import Panel from "./Panel";
import ThreatBadge from "./ThreatBadge";
import ThreatDistribution from "./ThreatDistribution";

interface BatchResultsProps {
  texts: string[];
  batch: BatchResponse;
  theme: Theme;
}

export default function BatchResults({ texts, batch, theme }: BatchResultsProps) {
  const s = batch.summary;
  const serious = (s.threat_counts.HIGH ?? 0) + (s.threat_counts.CRITICAL ?? 0);

  return (
    <>
      <div className="mb-5 flex flex-wrap gap-3">
        <MetricCard label="Messages" value={s.count} />
        <MetricCard label="Mean Score" value={s.mean_score.toFixed(3)} />
        <MetricCard label="Serious" value={serious} accent={serious > 0 ? "#ff6b35" : undefined} />
        <MetricCard label="Mean Latency" value={s.mean_latency_ms.toFixed(0)} unit="ms" />
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <ThreatDistribution counts={s.threat_counts} theme={theme} />
        <Panel title={`Batch Results (${s.count})`}>
          <div className="max-h-[320px] overflow-auto">
            <table className="w-full border-collapse text-[13px]">
              <thead className="sticky top-0 bg-panel">
                <tr className="border-b border-edge text-left font-mono text-xs uppercase tracking-wider text-faint">
                  <th className="px-2 py-2">#</th>
                  <th className="px-2 py-2">Threat</th>
                  <th className="px-2 py-2">Score</th>
                  <th className="px-2 py-2">Msg</th>
                </tr>
              </thead>
              <tbody>
                {batch.results.map((r, i) => (
                  <tr key={i} className="border-b border-edge/60">
                    <td className="px-2 py-1.5 font-mono text-muted">{i + 1}</td>
                    <td className="px-2 py-1.5"><ThreatBadge level={r.threat_level} size="sm" /></td>
                    <td className="px-2 py-1.5 font-mono" style={{ color: THREAT_COLORS[r.threat_level] }}>
                      {r.composite_score.toFixed(3)}
                    </td>
                    <td className="max-w-[280px] truncate px-2 py-1.5 text-muted" title={texts[i]}>
                      {texts[i] ?? "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </>
  );
}
