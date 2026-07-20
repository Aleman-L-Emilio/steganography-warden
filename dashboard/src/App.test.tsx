import { describe, expect, it } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import App from "./App";
import { generateDemoResponse } from "./lib/demo";
import { normalizeBase, socketUrl } from "./api";

describe("App (demo mode)", () => {
  it("renders the header and starts in Demo Mode", () => {
    render(<App />);
    expect(screen.getByText(/STEGANOGRAPHY WARDEN/i)).toBeInTheDocument();
    const demoToggle = screen.getByLabelText(/Demo Mode/i) as HTMLInputElement;
    expect(demoToggle.checked).toBe(true);
  });

  it("produces a verdict with charts after clicking ANALYZE", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /ANALYZE/i }));
    await waitFor(
      () => expect(screen.getByText(/Entropy per token/i)).toBeInTheDocument(),
      { timeout: 3000 },
    );
    expect(screen.getByText(/Activation L2 norm/i)).toBeInTheDocument();
    expect(screen.getByText(/Periodicity — Autocorrelation/i)).toBeInTheDocument();
    expect(screen.getByText(/Flagged Positions/i)).toBeInTheDocument();
  });
});

describe("demo data generator", () => {
  it("returns a fully-shaped AnalyzeResponse", () => {
    const r = generateDemoResponse(true);
    expect(r.entropy_timeseries).toHaveLength(64);
    expect(r.attention_timeseries).toHaveLength(64);
    expect(r.autocorrelation && r.autocorrelation.length).toBeGreaterThan(0);
    expect(["CLEAN", "SUSPICIOUS", "HIGH", "CRITICAL"]).toContain(r.threat_level);
  });
});

describe("api url helpers", () => {
  it("derives the websocket url from an http base", () => {
    expect(socketUrl("http://localhost:8400")).toBe("ws://localhost:8400/ws/stream");
  });
  it("normalizes trailing slashes", () => {
    expect(normalizeBase("http://x:8400/")).toBe("http://x:8400");
  });
});
