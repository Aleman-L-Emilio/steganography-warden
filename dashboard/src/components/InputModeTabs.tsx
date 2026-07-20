import type { InputMode } from "../types";

const TABS: { id: InputMode; label: string; icon: string; blurb: string }[] = [
  { id: "text", label: "Text", icon: "📝", blurb: "Paste text or pick a sample" },
  { id: "proxy", label: "Proxy", icon: "🔀", blurb: "Prompt → LLM → auto-scan the response" },
  { id: "batch", label: "Batch", icon: "📂", blurb: "Upload / paste many messages at once" },
  { id: "sandbox", label: "Sandbox", icon: "🧪", blurb: "Generate an adversarial stego sample" },
];

interface InputModeTabsProps {
  mode: InputMode;
  onChange: (mode: InputMode) => void;
}

export default function InputModeTabs({ mode, onChange }: InputModeTabsProps) {
  return (
    <div className="mb-4 flex flex-wrap gap-2">
      {TABS.map((t) => {
        const active = t.id === mode;
        return (
          <button
            key={t.id}
            type="button"
            onClick={() => onChange(t.id)}
            title={t.blurb}
            aria-pressed={active}
            className={`flex items-center gap-2 rounded-lg border px-3.5 py-2 text-sm transition ${
              active
                ? "border-[var(--color-accent)] bg-panel text-fg"
                : "border-edge bg-panel text-muted hover:text-fg"
            }`}
          >
            <span aria-hidden>{t.icon}</span>
            {t.label}
          </button>
        );
      })}
    </div>
  );
}
