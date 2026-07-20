import Panel from "./Panel";

interface StageTimingsProps {
  timings: Record<string, number>;
  total: number;
}

const STAGE_COLORS: Record<string, string> = {
  intercept: "#0088ff",
  detect: "#ffcc00",
  neutralize: "#ff6b35",
};

export default function StageTimings({ timings, total }: StageTimingsProps) {
  const entries = Object.entries(timings).filter(([, v]) => v > 0);
  return (
    <Panel title="Pipeline Stage Timings">
      <div className="flex flex-col gap-3">
        {entries.length === 0 && <div className="text-sm text-faint">No timing data.</div>}
        {entries.map(([stage, ms]) => (
          <div key={stage} className="flex items-center gap-3">
            <span className="w-20 font-mono text-xs text-muted">{stage}</span>
            <div className="h-2 flex-1 overflow-hidden rounded bg-edge">
              <div
                className="h-full rounded"
                style={{
                  width: `${Math.min((ms / (total || 1)) * 100, 100)}%`,
                  background: STAGE_COLORS[stage] ?? "#888",
                }}
              />
            </div>
            <span className="w-16 text-right font-mono text-xs text-muted">{ms.toFixed(1)}ms</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}
