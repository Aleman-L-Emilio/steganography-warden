import { THREAT_COLORS, type ThreatLevel } from "../types";

interface ThreatBadgeProps {
  level: ThreatLevel;
  size?: "sm" | "md";
}

export default function ThreatBadge({ level, size = "md" }: ThreatBadgeProps) {
  const color = THREAT_COLORS[level];
  const pad = size === "sm" ? "px-2.5 py-1 text-xs" : "px-3.5 py-1.5 text-sm";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md font-mono font-bold tracking-[0.1em] ${pad}`}
      style={{ color, background: `${color}1f`, border: `1px solid ${color}55` }}
    >
      <span
        className={`h-2 w-2 rounded-full ${level === "CRITICAL" ? "animate-threat-pulse" : ""}`}
        style={{ background: color, boxShadow: `0 0 8px ${color}80` }}
      />
      {level}
    </span>
  );
}
