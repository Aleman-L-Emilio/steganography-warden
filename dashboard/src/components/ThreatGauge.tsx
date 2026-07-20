import { THREAT_COLORS, type ThreatLevel } from "../types";

interface ThreatGaugeProps {
  score: number; // 0..1
  level: ThreatLevel;
  trackColor: string;
}

/**
 * Semicircular gauge for the composite threat score. The numeric value and
 * label live BELOW the arc as HTML, so the needle (which only ever points
 * upward) never overlaps the text.
 */
export default function ThreatGauge({ score, level, trackColor }: ThreatGaugeProps) {
  const clamped = Math.max(0, Math.min(1, score));
  const color = THREAT_COLORS[level];
  const r = 80;
  const cx = 100;
  const cy = 100;
  const angle = Math.PI * (1 - clamped); // 180° (left) → 0° (right)
  const x = cx + r * Math.cos(angle);
  const y = cy - r * Math.sin(angle);
  const arcEnd = (frac: number) => {
    const a = Math.PI * (1 - frac);
    return `${cx + r * Math.cos(a)} ${cy - r * Math.sin(a)}`;
  };

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 200 108" className="w-full max-w-[280px]">
        {/* Track */}
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke={trackColor}
          strokeWidth="14"
          strokeLinecap="round"
        />
        {/* Value arc */}
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${arcEnd(clamped)}`}
          fill="none"
          stroke={color}
          strokeWidth="14"
          strokeLinecap="round"
          style={{ filter: `drop-shadow(0 0 6px ${color}80)` }}
        />
        {/* Needle + hub */}
        <line x1={cx} y1={cy} x2={x} y2={y} stroke={color} strokeWidth="3" strokeLinecap="round" />
        <circle cx={cx} cy={cy} r="6" fill={color} />
      </svg>
      <div className="-mt-1 text-center">
        <div className="text-4xl font-bold leading-none" style={{ color }}>
          {clamped.toFixed(2)}
        </div>
        <div className="mt-1.5 font-mono text-xs tracking-[0.25em] text-faint">COMPOSITE</div>
      </div>
    </div>
  );
}
