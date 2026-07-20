// ============================================================================
// useWardenSocket.ts — Live event stream with auto-reconnect + polling fallback
// ============================================================================
// Tries to open a WebSocket to /ws/stream. If it can't connect (or keeps
// failing), it transparently falls back to polling /metrics on an interval so
// the live feed still updates. Returns connection status, the latest verdict
// events, and the most recent metrics snapshot.
// ============================================================================

import { useEffect, useRef, useState } from "react";
import { socketUrl, wardenApi } from "../api";
import type { MetricsResponse, VerdictEvent, WardenSocketEvent } from "../types";

export type ConnState = "connecting" | "live" | "polling" | "offline";

interface UseWardenSocket {
  state: ConnState;
  events: VerdictEvent[];
  metrics: MetricsResponse | null;
}

const MAX_EVENTS = 40;

export function useWardenSocket(baseUrl: string, enabled: boolean): UseWardenSocket {
  const [state, setState] = useState<ConnState>("offline");
  const [events, setEvents] = useState<VerdictEvent[]>([]);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const retryRef = useRef(0);

  useEffect(() => {
    if (!enabled) {
      setState("offline");
      return;
    }

    let cancelled = false;

    const pushEvent = (ev: VerdictEvent) =>
      setEvents((prev) => [ev, ...prev].slice(0, MAX_EVENTS));

    const stopPolling = () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };

    const startPolling = () => {
      if (pollRef.current) return;
      setState("polling");
      const tick = async () => {
        try {
          const m = await wardenApi.metrics(baseUrl);
          if (!cancelled) setMetrics(m);
        } catch {
          if (!cancelled) setState("offline");
        }
      };
      void tick();
      pollRef.current = setInterval(tick, 3000);
    };

    const connect = () => {
      stopPolling();
      setState("connecting");
      let ws: WebSocket;
      try {
        ws = new WebSocket(socketUrl(baseUrl));
      } catch {
        startPolling();
        return;
      }
      wsRef.current = ws;

      ws.onopen = () => {
        if (cancelled) return;
        retryRef.current = 0;
        setState("live");
      };
      ws.onmessage = (msg) => {
        if (cancelled) return;
        try {
          const data = JSON.parse(msg.data as string) as WardenSocketEvent;
          if (data.type === "verdict") pushEvent(data);
          else if (data.type === "hello") {
            setMetrics((prev) => prev ?? {
              requests_total: data.metrics.requests_total,
              threat_counts: data.metrics.threat_counts,
              active_ws_clients: 1,
              uptime_s: 0,
            });
          }
        } catch {
          /* ignore malformed frames */
        }
      };
      ws.onerror = () => ws.close();
      ws.onclose = () => {
        if (cancelled) return;
        wsRef.current = null;
        retryRef.current += 1;
        // After a few failed attempts, fall back to polling for a while,
        // then try the socket again.
        if (retryRef.current <= 3) {
          setTimeout(connect, 1000 * retryRef.current);
        } else {
          startPolling();
          setTimeout(() => {
            retryRef.current = 0;
            connect();
          }, 15000);
        }
      };
    };

    connect();

    return () => {
      cancelled = true;
      stopPolling();
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [baseUrl, enabled]);

  return { state, events, metrics };
}
