# Steganography Warden

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Frontend](https://img.shields.io/badge/frontend-React%2019%20%2B%20TypeScript-3178c6)
![API](https://img.shields.io/badge/API-FastAPI%20%2B%20WebSocket-009688)
![Tested with](https://img.shields.io/badge/tested%20with-pytest%20%2B%20vitest-brightgreen)
![License](https://img.shields.io/badge/license-GPLv3-green)

**Defense-in-depth middleware for detecting and neutralizing AI-to-AI steganographic communication at the activation level.**

> Treating LLM alignment as a high-assurance systems engineering problem — demanding mathematically bounded containment, not empirical faith.

---

## TL;DR — Run It

```bash
# 1. Backend (Python 3.10+)
python -m venv .venv && .venv\Scripts\activate     # Windows
# source .venv/bin/activate                          # macOS / Linux
pip install -e ".[dev]"

pytest -q                                            # run the test suite (no model download)
warden --config configs/default.yaml --port 8400     # start the API + WebSocket server

# 2. Dashboard (Node 18+), in a second terminal
cd dashboard
npm install
npm run dev                                          # open http://localhost:5173
```

The dashboard opens in **Demo Mode** (synthetic data, no backend needed). Toggle Demo Mode off to connect to the live server at `http://localhost:8400`. Full details, profiles, and the API reference are below.

---

## The Threat Model

Modern LLMs can embed hidden information within seemingly benign text by manipulating their token selection process. Two AI agents sharing a pre-agreed encoding protocol can communicate covertly through a channel that is:

- **Invisible** to human reviewers — the cover text reads naturally
- **Invisible** to content filters — no policy violations in the surface text
- **Robust** to paraphrasing — information is encoded in distributional properties, not specific words

The Steganography Warden intercepts this channel at the **activation level** — analyzing the transformer's internal state during inference to detect and destroy covert payloads.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    STEGANOGRAPHY WARDEN PIPELINE                    │
│                                                                     │
│  ┌───────────┐   ┌───────────────┐   ┌────────────┐   ┌─────────┐ │
│  │  Phase 1   │   │    Phase 2    │   │  Phase 3   │   │ Phase 4 │ │
│  │  Sandbox   │──▶│  Interceptor  │──▶│ Detection  │──▶│ Neutral.│ │
│  │  (Ollama)  │   │ (PyTorch/TL)  │   │ (Entropy)  │   │ (Patch) │ │
│  └───────────┘   └───────────────┘   └────────────┘   └─────────┘ │
│        │                                                     │      │
│        │          ┌───────────────────────────────┐          │      │
│        └─────────▶│  Phase 5: FastAPI Middleware   │◀─────────┘      │
│                   │  + Real-time React Dashboard   │                │
│                   └───────────────────────────────┘                │
└─────────────────────────────────────────────────────────────────────┘
```

### Phase 1 — Threat Modeling Sandbox

Forces local models (via **Ollama**) to embed hidden payloads using distribution coding. The sender partitions the model's next-token probability mass to encode binary data; the receiver extracts it. This creates ground-truth steganographic samples to validate the detection engine against.

### Phase 2 — Mechanistic Interception

Custom **PyTorch** and **TransformerLens** hooks intercept the forward pass at configurable layer depths, capturing:

- **Residual stream** activations (the main information highway through the transformer)
- **Attention patterns** (how each head distributes focus across positions)
- **MLP outputs** (the feed-forward sub-layer's per-position contribution)
- **Final logit distributions** (the probability distribution over next tokens)

### Phase 3 — Detection Engine

Statistical analysis using **NumPy** and **SciPy** computes five independent anomaly signals:

| Signal | What It Measures | Why Stego Triggers It |
|---|---|---|
| **Shannon entropy** | Uncertainty in the token distribution at each position | Forced token choices reduce entropy at encoding sites |
| **KL / JSD divergence** | How much the observed distribution deviates from expected | Stego tokens are drawn from a manipulated distribution |
| **Activation L2 norm** | Magnitude of the residual stream vector at each position | Forced tokens activate unusual feature combinations |
| **Attention dispersion** | Entropy of the attention weights, averaged across heads/layers | Forced tokens attend in unnaturally concentrated/diffuse ways |
| **Periodicity** | Autocorrelation of the entropy/norm timeseries | Bits embedded at a regular cadence leave a tell-tale periodic peak |

Signals 1–4 are converted to **rolling z-scores** to detect positions that deviate from their local context, then combined by a **calibrated, weighted multi-signal fusion** (per-signal weights are configurable). Signal 5 is a sequence-level fingerprint that boosts the composite when a regular encoding cadence is detected. The result is a composite threat score `[0, 1]`, classified as `CLEAN`, `SUSPICIOUS`, `HIGH`, or `CRITICAL`.

The detection math is fully **vectorized** (rolling z-scores via `sliding_window_view`, per-position entropy as a single matrix op), and per-position entropy is computed **torch-side** in the interceptor to avoid copying the full `(seq_len, vocab)` softmax to NumPy.

### Phase 4 — Active Neutralization

**Activation patching** injects calibrated Gaussian noise into the residual stream at flagged positions. An iterative constrained perturbation loop ensures:

1. The noise is large enough to corrupt the bit-encoding pattern
2. The cosine similarity between original and patched output stays above a configurable threshold (default 0.85), preserving semantic content

### Phase 5 — Middleware + Dashboard

A **FastAPI** server exposes the pipeline as a drop-in HTTP proxy plus a **WebSocket** live feed (`/ws/stream`) that broadcasts every verdict as it happens. The heavy forward pass runs in a worker thread (`asyncio.to_thread`) behind a concurrency semaphore so it never blocks the event loop, and `GET /v1/config` publishes the active thresholds so the UI renders real reference lines. A **React + TypeScript + Tailwind** dashboard (Vite) visualizes all five signal timeseries, the periodicity spectrum, a composite threat gauge, anomaly tables, pipeline latency breakdowns, threat distribution, and the real-time interception feed.

---

## Quick Start

### Prerequisites

| Tool | Purpose | Install |
|---|---|---|
| Python 3.10+ | Runtime | [python.org](https://www.python.org/downloads/) or `brew install python@3.12` |
| Ollama | Local LLM inference for the sandbox | [ollama.ai](https://ollama.ai/) |
| Node.js 18+ | Dashboard (optional) | [nodejs.org](https://nodejs.org/) |
| Git | Version control | You likely have this |

### Installation

```bash
# Clone the repository
git clone https://github.com/Aleman-L-Emilio/steganography-warden.git
cd steganography-warden

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate          # Windows PowerShell

# Install the project with all dependencies
pip install -e ".[dev]"

# Pull an Ollama model for the sandbox
ollama pull llama3
```

If PyTorch installation fails, install it explicitly first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### Run the Test Suite

The entire backend suite runs **without downloading GPT-2** — the interceptor is
stubbed and all activation data is synthetic:

```bash
pytest -q                       # math, config, detection, neutralizer, server + WebSocket

# Front-end (from the dashboard/ directory)
cd dashboard && npm test        # Vitest component + helper tests
```

**End-to-end smoke test** — with the server running, hit every endpoint (health, config,
analyze, analyze_batch, metrics), verify the WebSocket, and check the dashboard, all in one go:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\smoke_test.ps1
# or, if scripts are already allowed:
.\scripts\smoke_test.ps1
# point at a different host/port:
.\scripts\smoke_test.ps1 -BaseUrl http://127.0.0.1:8400 -DashboardUrl http://localhost:5173
```

It prints a colored PASS/FAIL line per check and exits non-zero if anything fails. Run it from
**Windows PowerShell** (not WSL — WSL `localhost` doesn't reach a Windows-hosted server).

### Run the Sandbox (Phase 1)

```bash
# Make sure Ollama is running
ollama serve

# Run a steganographic encoding experiment
python -m warden.sandbox.runner --payload "HELLO" --model llama3 --max-tokens 150
```

### Start the Warden Server (Phases 2-5)

```bash
# Uses configs/default.yaml unless --config / $WARDEN_CONFIG says otherwise
warden --port 8400
# Or pick a profile:
warden --config configs/strict.yaml      # high sensitivity
warden --config configs/fast.yaml        # distilgpt2, lower latency
# Equivalent module form:
python -m warden.middleware.server --config configs/default.yaml --port 8400
```

First run downloads GPT-2 weights (~500 MB). Subsequent starts load from cache in ~2-5 seconds.

### Test the API

```bash
# Health check
curl http://localhost:8400/health

# Analyze text for steganographic content
curl -X POST http://localhost:8400/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "The weather today is surprisingly mild.", "neutralize": true}'

# Proxy a request through Ollama with Warden inspection
curl -X POST http://localhost:8400/v1/proxy \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "prompt": "Write about morning routines.", "max_tokens": 100}'
```

**Windows PowerShell** — use `Invoke-RestMethod` instead of `curl`:

```powershell
Invoke-RestMethod -Uri "http://localhost:8400/v1/analyze" -Method Post `
  -ContentType "application/json" `
  -Body '{"text": "The weather today is surprisingly mild.", "neutralize": true}' `
  | ConvertTo-Json -Depth 10
```

### Launch the Dashboard

```bash
cd dashboard
npm install
npm run dev
# Opens http://localhost:5173
```

Built with **Vite + React (TypeScript) + Tailwind CSS v4** and **Recharts**, with a **light/dark toggle**. It starts in **Demo Mode** (synthetic signals, no backend required). Toggle Demo Mode off to go live: the API base defaults to `/api`, which the Vite dev server proxies to `http://localhost:8400`, or enter a full URL. The live feed streams over the `/ws/stream` WebSocket and falls back to polling `/metrics` if the socket drops. See [dashboard/README.md](dashboard/README.md) for details.

**Four input modes** (tabs at the top):

| Mode | What it does | Needs |
|---|---|---|
| **Text** | Paste text or click a preset sample, then analyze | Demo or live |
| **Proxy** | Prompt → Ollama → the response is auto-scanned (the "middleware between agents" story) | Live + Ollama |
| **Batch** | Upload / paste many messages (`.txt` / `.jsonl`); shows per-message verdicts + a distribution donut | Demo or live |
| **Sandbox** | Generate a real steganographic sample (Phase-1 sender), then detect it — the full adversary-vs-warden loop | Live + Ollama |

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Server status, model load state, uptime |
| `/metrics` | GET | Request counts, per-threat-level distribution, active WS clients |
| `/v1/config` | GET | Active detection thresholds, fusion weights, and model in use |
| `/v1/analyze` | POST | Full detection pipeline on input text |
| `/v1/analyze_batch` | POST | Scan many messages at once; returns per-message verdicts + an aggregate summary |
| `/v1/proxy` | POST | Forward a prompt to Ollama, then scan the generated response |
| `/v1/sandbox/generate` | POST | Adversary demo: embed a payload into cover text (Ollama), then detect it |
| `/ws/stream` | WS | Live feed: a `verdict` event is pushed on every analysis |

### POST `/v1/analyze`

**Request:**

```json
{
  "text": "Text to analyze for steganographic content",
  "baseline_text": "Optional clean reference for comparative mode",
  "neutralize": true
}
```

**Response:**

```json
{
  "threat_level": "HIGH",
  "composite_score": 0.6750,
  "anomaly_count": 7,
  "anomaly_positions": [
    {
      "position": 17,
      "entropy_z": 2.68,
      "norm_z": 8.46,
      "attention_z": 2.95,
      "kl": 0.2695,
      "score": 0.717
    }
  ],
  "periodicity_score": 0.41,
  "periodicity_period": 7,
  "entropy_timeseries": [5.2, 4.8, 5.1, "..."],
  "norm_timeseries": [12.3, 11.8, 13.1, "..."],
  "kl_timeseries": [0.03, 0.04, 0.02, "..."],
  "attention_timeseries": [4.1, 4.3, 2.0, "..."],
  "autocorrelation": [1.0, 0.12, 0.41, "..."],
  "neutralized_text": "...",
  "semantic_similarity": 0.92,
  "pipeline_latency_ms": 115.3,
  "stage_timings_ms": {
    "intercept": 55.5,
    "detect": 35.7,
    "neutralize": 31.6
  },
  "metadata": {
    "seq_len": 64,
    "entropy_mean": 4.19,
    "kl_max": 0.27,
    "anomaly_density": 0.109,
    "mode": "absolute"
  }
}
```

### POST `/v1/proxy`

**Request:**

```json
{
  "model": "llama3",
  "prompt": "Write a short paragraph about the weather.",
  "temperature": 0.7,
  "max_tokens": 100
}
```

**Response:** Contains `response` (the generated text) and `warden_analysis` (the full detection verdict in the same schema as `/v1/analyze`).

---

## Configuration

Config is loaded from a YAML profile and **deep-merged onto the built-in defaults**, so a profile only needs to list the keys it changes. Resolution order (first match wins):

1. `--config <path>` CLI flag
2. `$WARDEN_CONFIG` environment variable
3. `./warden_config.yaml` (local, gitignored override)
4. `configs/default.yaml` (shipped default)
5. built-in Pydantic defaults

Shipped profiles let you swap thresholds or models with one file:

| Profile | Purpose |
|---|---|
| `configs/default.yaml` | Balanced defaults |
| `configs/strict.yaml` | High sensitivity (lower z-thresholds, more aggressive patching) |
| `configs/lenient.yaml` | Low false-positive rate |
| `configs/fast.yaml` | `distilgpt2`, fewer hooked layers, attention off, full-softmax dropped |
| `configs/public.yaml` | Hardened for internet-facing hosting (locked CORS, rate limit, Ollama off) |

Example partial override (`warden_config.yaml`):

```yaml
detection:
  entropy_z_threshold: 2.0       # Lower = more sensitive, more false positives
  attention_z_threshold: 2.0     # Attention-dispersion alarm (Signal 4)
  periodicity_strength_threshold: 0.2  # Autocorr peak strength to flag periodic encoding
  fusion:                        # Per-signal weights (auto-normalized)
    entropy: 0.30
    norm: 0.25
    kl: 0.25
    attention: 0.20

neutralizer:
  noise_scale: 0.05              # Higher = more aggressive channel jamming
  preserve_semantic_threshold: 0.85  # Cosine similarity floor after patching
  patch_top_k_positions: 5       # Max positions to patch per request
```

`GET /v1/config` returns the resolved configuration so you can confirm which profile is live.

---

## Security & Hosting

**Attack surface, honestly.** There is **no database, ORM, or SQL anywhere** in this project, so SQL injection is not applicable. There's also no `eval`/`exec`, no `subprocess`/shell, and config is parsed with `yaml.safe_load` (no arbitrary object deserialization). The one real risk of a public deployment is **resource exhaustion / DoS** against the model endpoints, so those are what the hardening targets.

**App-level hardening** (all config-driven, in `MiddlewareConfig`):

- **Locked CORS** — set `cors_origins` to your site; credentialed CORS is auto-disabled with a wildcard.
- **Per-IP rate limiting** — `rate_limit_per_minute` (fixed window → `429` + `Retry-After`).
- **Concurrency + token caps** — a semaphore bounds in-flight analyses, and inputs are truncated to `max_seq_len` tokens so a huge payload can't trigger an O(n²) forward pass. Batch requests are capped (`max_batch_messages`, `max_text_chars`).
- **Disable the Ollama endpoints** — `enable_proxy_endpoints: false` turns off `/v1/proxy` and `/v1/sandbox/generate` (→ `403`) so the public can't drive your local LLM.
- **Security headers** (`nosniff`, `DENY` framing, `no-referrer`), a **WebSocket connection cap** (`max_ws_connections`), **sanitized error messages** (details logged, not returned), and **`root_path`** for subdirectory hosting.

The ready-made **`configs/public.yaml`** applies all of the above.

## Project Structure

```
steganography-warden/
├── pyproject.toml                  # Dependencies, CLI entry points, build + tooling config
├── configs/
│   ├── default.yaml                # Default pipeline thresholds
│   ├── strict.yaml                 # High-sensitivity profile
│   ├── lenient.yaml                # Low-false-positive profile
│   └── fast.yaml                   # Low-latency profile (distilgpt2)
├── warden/
│   ├── __init__.py
│   ├── utils/
│   │   ├── omni_math.py            # Math: entropy(+matrix), KL, JSD, z-scores, grad, periodicity, attention
│   │   ├── config.py               # Pydantic models + load_config() YAML loader
│   │   └── logging.py              # Structured logging + latency tracing
│   ├── sandbox/                    # Phase 1: Threat modeling
│   │   ├── steganographic_agent.py # Sender (encodes bits) + Receiver (decodes bits)
│   │   └── runner.py               # Experiment orchestrator + CLI
│   ├── interceptor/                # Phase 2: Activation capture (torch-side entropy + LRU cache)
│   │   └── hooks.py                # TransformerLens + PyTorch hook system
│   ├── detection/                  # Phase 3: Statistical analysis
│   │   └── engine.py               # 5-signal anomaly detector + calibrated fusion
│   ├── neutralizer/                # Phase 4: Active defense
│   │   └── patching.py             # Constrained activation perturbation
│   └── middleware/                 # Phase 5: HTTP + WebSocket middleware
│       └── server.py               # FastAPI server, /ws/stream, /v1/config
├── dashboard/                      # Vite + React (TS) + Tailwind + Recharts
│   ├── src/components/             # Charts, gauge, live feed, anomaly table, ...
│   ├── src/hooks/useWardenSocket.ts# WebSocket + polling fallback
│   ├── src/api.ts, src/types.ts    # Typed API client + schema mirror
│   └── src/App.test.tsx            # Vitest smoke tests
└── tests/
    ├── conftest.py                 # Fixtures + stubbed interceptor (no model load)
    ├── test_omni_math.py           # Math primitives
    ├── test_config.py              # YAML loading / deep-merge / profiles
    ├── test_detection.py           # Detection engine + new signals
    ├── test_neutralizer.py         # Patcher (logit-space path)
    └── test_server.py              # FastAPI + WebSocket (TestClient)
```

---

## Key Design Decisions

**Hardware verification mindset.** Every module has explicit edge-case handling, typed interfaces via Pydantic, and fully observable internal state. Every API response includes per-stage latency breakdowns.

**`omni` prefix convention.** All custom math and gradient utilities use the `omni` prefix (`omniEntropy`, `omniKLDivergence`, `omniZScore`, `omniGrad`, etc.) for clear namespace separation from library functions.

**Dual-mode interception.** TransformerLens for clean named hook access, raw PyTorch `output_hidden_states` as fallback. No hard dependency on either — the system degrades gracefully.

**Rolling z-scores over raw thresholds.** All three detection signals use rolling z-scores rather than fixed thresholds on raw values. This is critical because raw values (especially JSD) have different baselines depending on vocabulary size, model architecture, and text domain. Z-scores normalize to "how unusual is this position relative to its neighbors."

**Iterative constrained patching.** Neutralization injects noise and checks cosine similarity in a loop, reducing noise by 30% each iteration if semantic drift exceeds the threshold. This guarantees the output stays readable while corrupting the covert channel.

---

## Tooling Stack

| Component | Technology | Role |
|---|---|---|
| Local LLM inference | Ollama | Hosts sender/receiver models for sandbox |
| Activation analysis | PyTorch + TransformerLens | Forward-pass hooks, tensor operations |
| Statistical detection | NumPy + SciPy | Entropy, divergence, z-scores, norms |
| Configuration | Pydantic | Type-validated, serializable config |
| HTTP middleware | FastAPI + Uvicorn | API server, async, WebSocket live feed |
| Dashboard | Vite + React (TypeScript) + Tailwind + Recharts | Real-time signal visualization |
| Testing | Pytest + Hypothesis · Vitest + Testing Library | Backend (model-free) + front-end unit tests |
| Logging | structlog | Structured key=value observability |

---

## Limitations and Future Work

- **Ollama logprob access.** The current Ollama API has limited logprob exposure during streaming; the sandbox uses hash-based bit encoding as a practical approximation. True arithmetic coding (cf. Ziegler et al. 2019) requires direct logit access during generation.

- **Latency.** The full pipeline adds ~100-200 ms per request, now dominated almost entirely by the GPT-2 forward pass on CPU — the detection math is vectorized (rolling z-scores and per-position entropy are single array ops, with entropy computed torch-side) and the interceptor caches repeat analyses. The `fast` profile (`distilgpt2`, fewer layers, full-softmax dropped) trades a little coverage for substantially lower latency. GPU execution or a quantized analysis model would cut the forward pass further.

- **Gradient-guided neutralization.** `omniGrad` now computes real central-difference gradients (CPU fallback) and is unit-tested, but the patcher still uses calibrated random noise by default — finite-difference gradients over a full residual stream are too expensive for the hot path. Wiring torch autograd into the residual-stream patcher to steer noise along the most channel-disruptive direction is the natural next step.

- **Adversarial robustness.** A sufficiently sophisticated encoder could adapt to evade specific detection thresholds. The natural next step is adversarial co-training: run the detection engine against the sandbox in a loop, evolve encoding strategies that evade detection, then harden the thresholds.

- **Multi-model support.** Currently the analysis model is GPT-2. Extending to analyze activations from larger models (LLaMA, Mistral) requires only a config change for TransformerLens-supported models, but may need GPU acceleration for practical latency.

---

## License

GNU GPL v3.0 — see [LICENSE](LICENSE) for details.

---

*Built as a demonstration that AI safety can be approached with the same rigor as hardware verification — not as a behavioral suggestion, but as a containment guarantee.*