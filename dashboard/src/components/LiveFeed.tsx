import type { ConnState } from "../hooks/useWardenSocket";
import { THREAT_COLORS, type VerdictEvent } from "../types";
import Panel from "./Panel";
import ThreatBadge from "./ThreatBadge";

interface LiveFeedProps {
  state: ConnState;
  events: VerdictEvent[];
}

const STATE_META: Record<ConnState, { label: string; color: string }> = {
  live: { label: "● LIVE (WebSocket)", color: "#00cc6a" },
  polling: { label: "● POLLING (fallback)", color: "#d9a400" },
  connecting: { label: "● CONNECTING…", color: "#0088ff" },
  offline: { label: "○ OFFLINE", color: "var(--color-faint)" },
};

export default function LiveFeed({ state, events }: LiveFeedProps) {
  const meta = STATE_META[state];
  return (
    <Panel
      title="Live Interception Feed"
      right={<span className="font-mono text-xs" style={{ color: meta.color }}>{meta.label}</span>}
    >
      {events.length === 0 ? (
        <div className="p-5 text-sm text-faint">
          Waiting for analyses… every request the server handles streams here in real time.
        </div>
      ) : (
        <div className="flex max-h-[280px] flex-col gap-2 overflow-auto">
          {events.map((ev, i) => (
            <div
              key={`${ev.time}-${i}`}
              className="flex items-center gap-3 rounded-lg border px-3 py-2 font-mono text-xs"
              style={{ background: `${THREAT_COLORS[ev.threat_level]}14`, borderColor: `${THREAT_COLORS[ev.threat_level]}33` }}
            >
              <span className="text-faint">{new Date(ev.time * 1000).toLocaleTimeString()}</span>
              <ThreatBadge level={ev.threat_level} size="sm" />
              <span className="text-muted">{ev.composite_score.toFixed(3)}</span>
              <span className="text-faint">·</span>
              <span className="text-faint">{ev.pipeline_latency_ms.toFixed(0)}ms</span>
              <span className="truncate text-faint" title={ev.preview}>“{ev.preview}”</span>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
