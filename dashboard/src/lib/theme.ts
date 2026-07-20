// ============================================================================
// theme.ts — light/dark helpers
// ============================================================================

export type Theme = "dark" | "light";

const STORAGE_KEY = "warden-theme";

export function getInitialTheme(): Theme {
  // localStorage can be missing/blocked (privacy mode, SSR, test env) — fail soft.
  try {
    const saved = globalThis.localStorage?.getItem(STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    /* ignore */
  }
  return "dark";
}

/** Apply the theme to <html> (adds/removes the `light` class) and persist it. */
export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle("light", theme === "light");
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, theme);
  } catch {
    /* ignore */
  }
}

/** Recharts needs JS color values, so derive a small palette per theme. */
export function chartPalette(theme: Theme) {
  const dark = theme === "dark";
  return {
    axis: dark ? "#6b7686" : "#64748b",
    grid: dark ? "#23232b" : "#e5e7eb",
    tooltipBg: dark ? "#15151a" : "#ffffff",
    tooltipBorder: dark ? "#333" : "#d8dee9",
    tooltipText: dark ? "#9aa6b2" : "#45556b",
    track: dark ? "#23232b" : "#e6eaf0",
  };
}
