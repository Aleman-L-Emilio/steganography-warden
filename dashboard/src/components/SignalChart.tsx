import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { chartPalette, type Theme } from "../lib/theme";
import Panel from "./Panel";

interface SignalChartProps {
  title: string;
  data: number[];
  color: string;
  theme: Theme;
  /** Optional horizontal reference line (e.g. an alarm threshold). */
  threshold?: number;
  thresholdLabel?: string;
  unit?: string;
}

export default function SignalChart({
  title,
  data,
  color,
  theme,
  threshold,
  thresholdLabel,
  unit,
}: SignalChartProps) {
  const id = title.replace(/[^a-z0-9]/gi, "");
  const p = chartPalette(theme);
  const chartData = data.map((value, pos) => ({ pos, value }));

  return (
    <Panel title={`${title}${unit ? ` (${unit})` : ""}`}>
      <ResponsiveContainer width="100%" height={160}>
        <AreaChart data={chartData} margin={{ top: 5, right: 8, left: -14, bottom: 0 }}>
          <defs>
            <linearGradient id={`grad-${id}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={color} stopOpacity={0.35} />
              <stop offset="100%" stopColor={color} stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke={p.grid} vertical={false} />
          <XAxis dataKey="pos" tick={{ fontSize: 11, fill: p.axis }} tickLine={false} axisLine={{ stroke: p.grid }} />
          <YAxis tick={{ fontSize: 11, fill: p.axis }} tickLine={false} axisLine={{ stroke: p.grid }} width={44} />
          <Tooltip
            contentStyle={{
              background: p.tooltipBg,
              border: `1px solid ${p.tooltipBorder}`,
              borderRadius: 8,
              fontSize: 13,
              fontFamily: "JetBrains Mono, monospace",
            }}
            labelStyle={{ color: p.tooltipText }}
            itemStyle={{ color }}
            formatter={(v) => [Number(v).toFixed(4), title]}
            labelFormatter={(l) => `token ${l}`}
          />
          {threshold != null && (
            <ReferenceLine
              y={threshold}
              stroke="#ff003c"
              strokeDasharray="4 4"
              label={{ value: thresholdLabel ?? "threshold", fill: "#ff003c", fontSize: 11, position: "insideTopRight" }}
            />
          )}
          <Area
            type="monotone"
            dataKey="value"
            stroke={color}
            strokeWidth={1.8}
            fill={`url(#grad-${id})`}
            dot={false}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </Panel>
  );
}
