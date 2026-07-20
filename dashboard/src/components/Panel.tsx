import type { ReactNode } from "react";

interface PanelProps {
  title?: string;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}

/** Consistent themed card wrapper used across the dashboard. */
export default function Panel({ title, right, children, className = "" }: PanelProps) {
  return (
    <div className={`rounded-xl border border-edge bg-panel p-4 sm:p-5 ${className}`}>
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && (
            <h2 className="font-mono text-xs uppercase tracking-[0.12em] text-faint">{title}</h2>
          )}
          {right}
        </div>
      )}
      {children}
    </div>
  );
}
