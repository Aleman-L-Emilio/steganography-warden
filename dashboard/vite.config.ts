/// <reference types="vitest/config" />
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Respect an assigned PORT (tooling / CI); default to 5173 for local dev.
    port: Number(process.env.PORT) || 5173,
    // During local dev, proxy /api and /ws to the Warden backend so the
    // dashboard can use same-origin relative URLs (no CORS in dev).
    proxy: {
      "/api": { target: "http://localhost:8400", changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
      "/ws": { target: "ws://localhost:8400", ws: true },
    },
  },
  test: {
    globals: true,
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: true,
  },
});
