import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { chartPalette, type Theme } from "../lib/theme";
import Panel from "./Panel";

interface PeriodicityChartProps {
  autocorrelation: number[] | null;
  period: number;
  score: number;
  threshold: number;
  theme: Theme;
}

/**
 * Autocorrelation bar chart. A tall bar at lag τ (≥2) means the signal repeats
 * every τ tokens — the steganographic cadence fingerprint.
 */
export default function PeriodicityChart({
  autocorrelation,
  period,
  score,
  threshold,
  theme,
}: PeriodicityChartProps) {
  const p = chartPalette(theme);
  const data = (autocorrelation ?? []).map((value, lag) => ({ lag, value: Math.abs(value) }));
  const flagged = score >= threshold;

  return (
    <Panel
      title="Periodicity — Autocorrelation"
      right={
        <span className="font-mono text-xs" style={{ color: flagged ? "#ff6b35" : "var(--color-faint)" }}>
          {flagged ? `PERIODIC · τ=${period} · ${score.toFixed(2)}` : `aperiodic · ${score.toFixed(2)}`}
        </span>
      }
    >
      <ResponsiveContainer width="100%" height={160}>
        <BarChart data={data} margin={{ top: 5, right: 8, left: -14, bottom: 0 }}>
          <XAxis dataKey="lag" tick={{ fontSize: 11, fill: p.axis }} tickLine={false} axisLine={{ stroke: p.grid }} />
          <YAxis tick={{ fontSize: 11, fill: p.axis }} tickLine={false} axisLine={{ stroke: p.grid }} width={44} domain={[0, 1]} />
          <Tooltip
            contentStyle={{ background: p.tooltipBg, border: `1px solid ${p.tooltipBorder}`, borderRadius: 8, fontSize: 13, fontFamily: "JetBrains Mono, monospace" }}
            labelStyle={{ color: p.tooltipText }}
            formatter={(v) => [Number(v).toFixed(3), "|autocorr|"]}
            labelFormatter={(l) => `lag ${l}`}
            cursor={{ fill: p.grid, opacity: 0.4 }}
          />
          <ReferenceLine y={threshold} stroke="#ff6b35" strokeDasharray="4 4" />
          <Bar dataKey="value" isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.lag} fill={d.lag === period && flagged ? "#ff6b35" : "#3b82c4"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Panel>
  );
}
