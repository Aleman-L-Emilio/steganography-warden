import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { chartPalette, type Theme } from "../lib/theme";
import { THREAT_COLORS, THREAT_ORDER, type ThreatLevel } from "../types";
import Panel from "./Panel";

interface ThreatDistributionProps {
  counts: Record<ThreatLevel, number> | null | undefined;
  theme: Theme;
}

export default function ThreatDistribution({ counts, theme }: ThreatDistributionProps) {
  const p = chartPalette(theme);
  const data = THREAT_ORDER.map((level) => ({ name: level, value: counts?.[level] ?? 0 }));
  const total = data.reduce((a, b) => a + b.value, 0);

  return (
    <Panel title="Threat Distribution">
      {total === 0 ? (
        <div className="p-6 text-center text-sm text-faint">No analyses recorded yet.</div>
      ) : (
        <div className="flex items-center gap-4">
          <ResponsiveContainer width="55%" height={160}>
            <PieChart>
              <Pie data={data} dataKey="value" innerRadius={44} outerRadius={66} paddingAngle={2} stroke="none">
                {data.map((d) => (
                  <Cell key={d.name} fill={THREAT_COLORS[d.name as ThreatLevel]} />
                ))}
              </Pie>
              <Tooltip
                contentStyle={{ background: p.tooltipBg, border: `1px solid ${p.tooltipBorder}`, borderRadius: 8, fontSize: 13 }}
                labelStyle={{ color: p.tooltipText }}
              />
            </PieChart>
          </ResponsiveContainer>
          <div className="flex flex-1 flex-col gap-2">
            {data.map((d) => (
              <div key={d.name} className="flex items-center justify-between font-mono text-xs">
                <span className="flex items-center gap-2 text-muted">
                  <span className="h-2.5 w-2.5 rounded-sm" style={{ background: THREAT_COLORS[d.name as ThreatLevel] }} />
                  {d.name}
                </span>
                <span className="text-fg">{d.value}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </Panel>
  );
}
