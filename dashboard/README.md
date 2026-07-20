# Warden Dashboard

Real-time telemetry UI for the Steganography Warden, built with **React 19 +
TypeScript + Vite + Tailwind CSS v4** and **Recharts**.

## Run

```bash
cd dashboard
npm install
npm run dev        # http://localhost:5173
```

- **Demo Mode** (default) generates synthetic steganographic signals — no backend
  needed. Great for a quick visual tour.
- Toggle Demo Mode **off** to go live. The API base defaults to `/api`, which the
  Vite dev server proxies to the Warden backend at `http://localhost:8400`
  (see `vite.config.ts`). You can also type a full URL like
  `http://localhost:8400`.

## What it shows

| Panel | Source |
|---|---|
| Threat gauge + composite score | `/v1/analyze` |
| Entropy / norm / KL / **attention dispersion** timeseries | `/v1/analyze` timeseries |
| **Periodicity** autocorrelation (stego cadence fingerprint) | `/v1/analyze` |
| Pipeline stage timings | `/v1/analyze` |
| Flagged-position table (per-signal z-scores) | `/v1/analyze` |
| **Live interception feed** | `/ws/stream` WebSocket (falls back to polling `/metrics`) |
| Threat distribution donut | `/metrics` |

Chart threshold lines and the periodicity flag are pulled from `GET /v1/config`,
so they always reflect the active backend profile (default / strict / lenient / fast).

## Scripts

```bash
npm run dev      # dev server
npm run build    # type-check + production build
npm run preview  # preview the production build
npm test         # Vitest unit tests
npm run lint     # tsc --noEmit type check
```
