import { PRESETS } from "../lib/presets";

interface PresetBarProps {
  onPick: (text: string) => void;
}

export default function PresetBar({ onPick }: PresetBarProps) {
  return (
    <div className="mb-3 flex flex-wrap items-center gap-2">
      <span className="font-mono text-xs uppercase tracking-wider text-faint">Examples:</span>
      {PRESETS.map((p) => (
        <button
          key={p.label}
          type="button"
          onClick={() => onPick(p.text)}
          title={p.hint}
          className="rounded-full border border-edge bg-panel px-3 py-1 text-xs text-muted transition hover:border-[var(--color-accent)] hover:text-fg"
        >
          {p.label}
        </button>
      ))}
    </div>
  );
}
