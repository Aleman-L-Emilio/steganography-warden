import type { AnomalyPosition } from "../types";
import Panel from "./Panel";

interface AnomalyTableProps {
  anomalies: AnomalyPosition[];
}

function scoreColor(score: number): string {
  if (score > 0.5) return "#ff003c";
  if (score > 0.3) return "#ff6b35";
  return "#ffcc00";
}

export default function AnomalyTable({ anomalies }: AnomalyTableProps) {
  return (
    <Panel title={`Flagged Positions (${anomalies.length})`}>
      {anomalies.length === 0 ? (
        <div className="p-5 text-sm text-faint">No anomalies detected.</div>
      ) : (
        <div className="max-h-[280px] overflow-auto">
          <table className="w-full border-collapse font-mono text-[13px]">
            <thead className="sticky top-0 bg-panel">
              <tr className="border-b border-edge text-left text-xs uppercase tracking-wider text-faint">
                {["POS", "ENTROPY Z", "NORM Z", "ATTN Z", "KL", "SCORE"].map((h) => (
                  <th key={h} className="px-3 py-2 font-semibold">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {anomalies.slice(0, 30).map((a, i) => (
                <tr key={i} className="border-b border-edge/60">
                  <td className="px-3 py-1.5 text-fg">{a.position}</td>
                  <td className="px-3 py-1.5" style={{ color: a.entropy_z > 3 ? "#ff6b35" : "var(--color-muted)" }}>{a.entropy_z.toFixed(2)}</td>
                  <td className="px-3 py-1.5" style={{ color: a.norm_z > 3 ? "#ff6b35" : "var(--color-muted)" }}>{a.norm_z.toFixed(2)}</td>
                  <td className="px-3 py-1.5" style={{ color: a.attention_z > 3 ? "#ff6b35" : "var(--color-muted)" }}>{a.attention_z.toFixed(2)}</td>
                  <td className="px-3 py-1.5" style={{ color: a.kl > 0.15 ? "#ff003c" : "var(--color-muted)" }}>{a.kl.toFixed(4)}</td>
                  <td className="px-3 py-1.5">
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-16 overflow-hidden rounded bg-edge">
                        <div className="h-full rounded" style={{ width: `${a.score * 100}%`, background: scoreColor(a.score) }} />
                      </div>
                      <span className="text-muted">{a.score.toFixed(3)}</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
