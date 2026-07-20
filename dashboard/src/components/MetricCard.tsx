import type { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: ReactNode;
  unit?: string;
  accent?: string;
}

export default function MetricCard({ label, value, unit, accent }: MetricCardProps) {
  return (
    <div className="min-w-[150px] flex-1 rounded-xl border border-edge bg-panel px-5 py-4">
      <div className="mb-2 font-mono text-xs uppercase tracking-[0.12em] text-faint">{label}</div>
      <div className="text-3xl font-bold text-fg" style={accent ? { color: accent } : undefined}>
        {value}
        {unit && <span className="ml-1 text-sm text-faint">{unit}</span>}
      </div>
    </div>
  );
}
