import "@testing-library/jest-dom/vitest";

// jsdom doesn't implement these — Recharts' ResponsiveContainer and the
// WebSocket hook touch them, so provide minimal stubs for the test env.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

const g = globalThis as unknown as Record<string, unknown>;
g.ResizeObserver = ResizeObserverStub;

if (!("WebSocket" in globalThis)) {
  g.WebSocket = class {
    close() {}
    send() {}
    addEventListener() {}
  };
}
