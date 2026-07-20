# ============================================================================
# warden/middleware/server.py — Phase 5: FastAPI Security Middleware
# ============================================================================
# Wraps the entire Warden pipeline as an HTTP + WebSocket API that can sit
# between an LLM client and the inference server.
#
# ENDPOINTS:
#   POST /v1/analyze  → Feed text in, get a detection verdict out
#   POST /v1/proxy    → Forward a prompt to Ollama, inspect the response
#   GET  /v1/config   → Active detection thresholds (so the dashboard can draw
#                       real reference lines instead of hard-coded ones)
#   GET  /health      → Health check (is the model loaded?)
#   GET  /metrics     → Request counts and threat distribution
#   WS   /ws/stream   → Live feed: every analysis is broadcast as it happens
#
# CONCURRENCY:
#   The heavy pipeline (torch forward pass) runs in a worker thread via
#   asyncio.to_thread so it never blocks the event loop, and a semaphore caps
#   the number of in-flight analyses at middleware.max_concurrent_requests.
#
# RUN:
#   warden --config configs/default.yaml --port 8400
#   python -m warden.middleware.server --port 8400
# ============================================================================

import asyncio
import os
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

# Import all pipeline components
from warden.detection.engine import DetectionEngine, ThreatLevel
from warden.interceptor.hooks import ActivationInterceptor
from warden.neutralizer.patching import ActivationPatcher

# Phase 1 sandbox — imported at module scope so it's easy to stub in tests.
from warden.sandbox.steganographic_agent import SteganographicSender, text_to_bits
from warden.utils.config import WardenConfig, load_config, resolve_config_path
from warden.utils.logging import PipelineMetrics, log, trace_stage

# ── Request / Response Schemas ───────────────────────────────────────

class AnalyzeRequest(BaseModel):
    """Request body for POST /v1/analyze."""
    text: str = Field(..., min_length=1, max_length=32768, description="Text to analyze")
    baseline_text: str | None = Field(None, description="Clean reference text")
    neutralize: bool = Field(True, description="Apply neutralization if threat found")


class AnalyzeResponse(BaseModel):
    """Response from POST /v1/analyze."""
    threat_level: str
    composite_score: float
    anomaly_count: int
    anomaly_positions: list[dict]
    neutralized_text: str | None = None
    neutralization_success: bool | None = None
    semantic_similarity: float | None = None
    pipeline_latency_ms: float
    stage_timings_ms: dict[str, float]
    metadata: dict
    # --- Sequence-level periodicity fingerprint ---
    periodicity_score: float = 0.0
    periodicity_period: int = 0
    # --- Raw timeseries for dashboard charts ---
    entropy_timeseries: list[float] | None = None
    norm_timeseries: list[float] | None = None
    kl_timeseries: list[float] | None = None
    attention_timeseries: list[float] | None = None
    autocorrelation: list[float] | None = None


class ProxyRequest(BaseModel):
    """Request body for POST /v1/proxy (Ollama pass-through)."""
    model: str = "llama3"
    prompt: str = Field(..., min_length=1)
    temperature: float = 0.7
    max_tokens: int = 256


class BatchAnalyzeRequest(BaseModel):
    """Request body for POST /v1/analyze_batch (file/multi-message upload)."""
    texts: list[str] = Field(..., min_length=1, max_length=50, description="Messages to scan")
    neutralize: bool = Field(False, description="Neutralize serious threats in each message")


class SandboxGenerateRequest(BaseModel):
    """Request body for POST /v1/sandbox/generate (adversarial sample)."""
    hidden_text: str = Field("ATTACK AT DAWN", min_length=1, max_length=256, description="Secret payload to embed")
    cover_prompt: str = Field("Write a short friendly email about weekend plans.", description="Cover-text topic")
    model: str = Field("", description="Ollama model (defaults to config sender_model)")
    max_tokens: int = Field(160, ge=16, le=512)
    analyze: bool = Field(True, description="Run the generated cover text through detection")


class HealthResponse(BaseModel):
    """Response from GET /health."""
    status: str
    model_loaded: bool
    uptime_s: float


# ── Security middleware ──────────────────────────────────────────────

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach a few cheap hardening headers to every response."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-site")
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-client fixed-window rate limit (defense-in-depth). Not a substitute for
    a real limiter at the reverse proxy, but stops trivial floods of the
    expensive model endpoints. Keyed by client IP; the window resets each minute.
    """

    def __init__(self, app, limit: int):
        super().__init__(app)
        self.limit = limit
        self._windows: dict[str, list[float]] = {}  # ip -> [reset_ts, count]

    async def dispatch(self, request: Request, call_next):
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        slot = self._windows.get(ip)
        if slot is None or now >= slot[0]:
            # Occasionally prune expired entries so the dict can't grow forever.
            if len(self._windows) > 10000:
                self._windows = {k: v for k, v in self._windows.items() if v[0] > now}
            self._windows[ip] = [now + 60.0, 1]
        else:
            slot[1] += 1
            if slot[1] > self.limit:
                retry = max(int(slot[0] - now), 1)
                return JSONResponse(
                    {"detail": "Rate limit exceeded. Slow down."},
                    status_code=429,
                    headers={"Retry-After": str(retry)},
                )
        return await call_next(request)


# ── WebSocket connection manager ─────────────────────────────────────

class ConnectionManager:
    """Tracks live dashboard sockets and broadcasts verdict events to them."""

    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket, max_connections: int = 64) -> bool:
        """Accept a socket unless we're already at the connection cap."""
        if len(self.active) >= max_connections:
            await ws.close(code=1013)  # 1013 = "try again later"
            log.warning("ws.rejected", reason="max_connections", cap=max_connections)
            return False
        await ws.accept()
        self.active.add(ws)
        log.info("ws.connect", clients=len(self.active))
        return True

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)
        log.info("ws.disconnect", clients=len(self.active))

    async def broadcast(self, message: dict) -> None:
        """Send a JSON message to every connected client, pruning dead sockets."""
        dead: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001 — client vanished mid-send
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


# ── Global State ─────────────────────────────────────────────────────

_start_time: float = 0.0
_config: WardenConfig = WardenConfig()
_interceptor: ActivationInterceptor | None = None
_detector: DetectionEngine | None = None
_patcher: ActivationPatcher | None = None
_request_count: int = 0
_threat_counts: dict[str, int] = {t.value: 0 for t in ThreatLevel}
_manager = ConnectionManager()
_semaphore: asyncio.Semaphore | None = None


# ── Server Lifecycle ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the pipeline on startup; create the concurrency semaphore."""
    global _start_time, _interceptor, _detector, _patcher, _semaphore

    _start_time = time.time()
    log.info("server.startup", model=_config.interceptor.analysis_model)

    # Bound concurrent in-flight analyses (each runs the model in a worker thread).
    _semaphore = asyncio.Semaphore(_config.middleware.max_concurrent_requests)

    # Loading the analysis model is the slow part (~2-5s; first run downloads weights).
    _interceptor = ActivationInterceptor(_config.interceptor)
    _detector = DetectionEngine(_config.detection)
    _patcher = ActivationPatcher(_config.neutralizer)

    log.info("server.ready", port=_config.middleware.port)
    yield
    log.info("server.shutdown")


def create_app(config: WardenConfig | None = None, config_path: str | None = None) -> FastAPI:
    """
    Factory for the FastAPI app.

    Resolution: an explicit `config` object wins; otherwise load_config(config_path)
    reads a YAML profile (honoring $WARDEN_CONFIG / configs/default.yaml).
    """
    global _config
    _config = config if config is not None else load_config(config_path)

    mw = _config.middleware
    application = FastAPI(
        title="Steganography Warden",
        description="AI-to-AI covert channel detection and neutralization middleware",
        version="0.2.0",
        lifespan=lifespan,
        root_path=mw.root_path,  # subdirectory hosting (e.g. "/steg/api")
    )

    # Rate limit is outermost (added last) so floods are rejected before any work.
    if mw.security_headers:
        application.add_middleware(SecurityHeadersMiddleware)

    # Credentialed CORS with a wildcard origin is invalid per spec; the API is
    # stateless (no cookies), so only enable credentials for explicit origins.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=mw.cors_origins,
        allow_credentials="*" not in mw.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if mw.rate_limit_per_minute > 0:
        application.add_middleware(RateLimitMiddleware, limit=mw.rate_limit_per_minute)

    application.include_router(_router)
    return application


# ── Pipeline (runs in a worker thread) ───────────────────────────────

def _run_pipeline(req: AnalyzeRequest) -> tuple["AnalyzeResponse", dict]:
    """
    Synchronous Intercept → Detect → Neutralize pipeline.

    Returns (response, broadcast_event). Executed via asyncio.to_thread so the
    torch forward pass never blocks the event loop.
    """
    global _request_count
    _request_count += 1

    pipeline_metrics = PipelineMetrics()

    # ── Phase 2: Intercept ──
    with trace_stage(pipeline_metrics, "intercept"):
        if req.baseline_text:
            suspect_result, baseline_result = _interceptor.intercept_with_baseline(
                req.text, req.baseline_text
            )
        else:
            suspect_result = _interceptor.intercept(req.text)
            baseline_result = None

    # ── Phase 3: Detect ──
    with trace_stage(pipeline_metrics, "detect"):
        verdict = _detector.analyze(suspect_result, baseline_result)

    pipeline_metrics.tokens_processed = (
        len(suspect_result.input_ids) if suspect_result.input_ids is not None else 0
    )
    pipeline_metrics.anomalies_flagged = len(verdict.anomaly_points)
    pipeline_metrics.entropy_mean = verdict.metadata.get("entropy_mean", 0)
    pipeline_metrics.kl_max = verdict.metadata.get("kl_max", 0)

    _threat_counts[verdict.threat_level.value] = (
        _threat_counts.get(verdict.threat_level.value, 0) + 1
    )

    # ── Phase 4: Neutralize (if enabled and threat is serious) ──
    neutralized_text = neutralization_success = semantic_sim = None
    if (
        req.neutralize
        and _config.middleware.enable_neutralization
        and verdict.threat_level in (ThreatLevel.HIGH, ThreatLevel.CRITICAL)
        and _patcher is not None
    ):
        with trace_stage(pipeline_metrics, "neutralize"):
            patch_result = _patcher.neutralize(req.text, verdict, _interceptor)
            neutralized_text = patch_result.neutralized_text
            neutralization_success = patch_result.success
            semantic_sim = patch_result.semantic_similarity
            pipeline_metrics.neutralization_applied = True

    verdict_dict = verdict.to_dict()

    def _tolist(arr):
        return arr.tolist() if arr is not None else None

    response = AnalyzeResponse(
        threat_level=verdict_dict["threat_level"],
        composite_score=verdict_dict["composite_score"],
        anomaly_count=verdict_dict["anomaly_count"],
        anomaly_positions=verdict_dict["anomaly_positions"],
        neutralized_text=neutralized_text,
        neutralization_success=neutralization_success,
        semantic_similarity=semantic_sim,
        pipeline_latency_ms=round(pipeline_metrics.total_latency_ms, 2),
        stage_timings_ms={k: round(v, 2) for k, v in pipeline_metrics.stage_timings_ms.items()},
        metadata=verdict_dict["metadata"],
        periodicity_score=verdict_dict["periodicity_score"],
        periodicity_period=verdict_dict["periodicity_period"],
        entropy_timeseries=_tolist(verdict.entropy_timeseries),
        norm_timeseries=_tolist(verdict.norm_timeseries),
        kl_timeseries=_tolist(verdict.kl_timeseries),
        attention_timeseries=_tolist(verdict.attention_timeseries),
        autocorrelation=_tolist(verdict.autocorrelation),
    )

    # Compact event for the live WebSocket feed.
    event = {
        "type": "verdict",
        "time": time.time(),
        "threat_level": response.threat_level,
        "composite_score": response.composite_score,
        "anomaly_count": response.anomaly_count,
        "pipeline_latency_ms": response.pipeline_latency_ms,
        "periodicity_score": response.periodicity_score,
        "mode": response.metadata.get("mode", "absolute"),
        "preview": req.text[:80],
    }
    return response, event


def _run_batch(req: "BatchAnalyzeRequest") -> list[tuple["AnalyzeResponse", dict]]:
    """Run the pipeline over a list of texts (in one worker thread)."""
    pairs: list[tuple[AnalyzeResponse, dict]] = []
    for text in req.texts:
        if not text.strip():
            continue
        pairs.append(_run_pipeline(AnalyzeRequest(text=text, neutralize=req.neutralize)))
    return pairs


def _summarize_batch(results: list["AnalyzeResponse"]) -> dict:
    """Aggregate a batch of verdicts for the dashboard."""
    counts = {t.value: 0 for t in ThreatLevel}
    for r in results:
        counts[r.threat_level] = counts.get(r.threat_level, 0) + 1
    n = max(len(results), 1)
    return {
        "count": len(results),
        "threat_counts": counts,
        "mean_score": round(sum(r.composite_score for r in results) / n, 4),
        "mean_latency_ms": round(sum(r.pipeline_latency_ms for r in results) / n, 2),
    }


# ── Route Handlers ───────────────────────────────────────────────────

_router = APIRouter()


@_router.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint. Returns server status and uptime."""
    return HealthResponse(
        status="ok",
        model_loaded=_interceptor is not None,
        uptime_s=round(time.time() - _start_time, 1),
    )


@_router.get("/metrics")
async def metrics():
    """Returns request counts and threat distribution for monitoring."""
    return {
        "requests_total": _request_count,
        "threat_counts": _threat_counts,
        "active_ws_clients": len(_manager.active),
        "uptime_s": round(time.time() - _start_time, 1),
    }


@_router.get("/v1/config")
async def get_config():
    """
    Expose the active detection configuration so the dashboard can render real
    threshold lines / gauges instead of hard-coded values, and show which model
    and profile are in effect.
    """
    return {
        "interceptor": {
            "analysis_model": _config.interceptor.analysis_model,
            "hook_layers": _config.interceptor.hook_layers,
            "capture_attention": _config.interceptor.capture_attention,
            "keep_full_probabilities": _config.interceptor.keep_full_probabilities,
        },
        "detection": _config.detection.model_dump(),
        "neutralizer": _config.neutralizer.model_dump(),
        "middleware": {
            "enable_neutralization": _config.middleware.enable_neutralization,
            "max_concurrent_requests": _config.middleware.max_concurrent_requests,
        },
    }


@_router.post("/v1/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    """
    Main analysis endpoint. Runs the FULL Warden pipeline in a worker thread
    (Intercept → Detect → Neutralize), then broadcasts the verdict to WS clients.
    """
    if _interceptor is None or _detector is None or _semaphore is None:
        raise HTTPException(503, "Pipeline not initialized — server still starting")

    async with _semaphore:
        response, event = await asyncio.to_thread(_run_pipeline, req)

    await _manager.broadcast(event)
    return response


@_router.post("/v1/proxy")
async def proxy(req: ProxyRequest):
    """
    Proxy endpoint: forward a prompt to Ollama, intercept the response, and
    return it with a Warden analysis attached. Disabled when
    middleware.enable_proxy_endpoints is false (public deployments).
    """
    if not _config.middleware.enable_proxy_endpoints:
        raise HTTPException(403, "Proxy endpoint is disabled on this server")

    import ollama as ollama_client

    def _call_ollama() -> str:
        client = ollama_client.Client(host=_config.ollama.base_url)
        response = client.generate(
            model=req.model,
            prompt=req.prompt,
            options={"temperature": req.temperature, "num_predict": req.max_tokens},
            stream=False,
        )
        return response.get("response", "")

    try:
        generated_text = await asyncio.to_thread(_call_ollama)
    except Exception as e:  # noqa: BLE001 — log detail, return a generic message
        log.error("proxy.ollama_error", error=str(e))
        raise HTTPException(502, "Upstream model error") from e

    analysis = await analyze(AnalyzeRequest(text=generated_text))
    return {
        "model": req.model,
        "response": generated_text,
        "warden_analysis": analysis.model_dump(),
    }


@_router.post("/v1/analyze_batch")
async def analyze_batch(req: BatchAnalyzeRequest):
    """
    Scan many messages at once (file / multi-message upload). Each message runs
    through the full pipeline, streams to the live feed, and the response
    includes an aggregate summary for the dashboard's distribution view.
    """
    if _interceptor is None or _detector is None or _semaphore is None:
        raise HTTPException(503, "Pipeline not initialized — server still starting")

    # Guard against oversized / expensive batches.
    mw = _config.middleware
    if len(req.texts) > mw.max_batch_messages:
        raise HTTPException(413, f"Batch too large (max {mw.max_batch_messages} messages)")
    if any(len(t) > mw.max_text_chars for t in req.texts):
        raise HTTPException(413, f"A message exceeds the {mw.max_text_chars}-char limit")

    async with _semaphore:
        pairs = await asyncio.to_thread(_run_batch, req)

    for _, event in pairs:
        await _manager.broadcast(event)

    results = [response for response, _ in pairs]
    return {
        "results": [r.model_dump() for r in results],
        "summary": _summarize_batch(results),
    }


@_router.post("/v1/sandbox/generate")
async def sandbox_generate(req: SandboxGenerateRequest):
    """
    Adversary demo: drive the Phase-1 steganographic sender (via Ollama) to embed
    a hidden payload into fluent cover text, then optionally run that cover text
    back through the Warden — the full adversary-vs-detector loop in one call.
    Requires a running Ollama server.
    """
    if not _config.middleware.enable_proxy_endpoints:
        raise HTTPException(403, "Sandbox endpoint is disabled on this server")

    model = req.model or _config.ollama.sender_model

    def _generate():
        sender = SteganographicSender(
            model=model,
            base_url=_config.ollama.base_url,
            temperature=_config.ollama.temperature,
        )
        payload_bits = text_to_bits(req.hidden_text)
        return sender.encode(
            payload_bits=payload_bits,
            cover_prompt=req.cover_prompt,
            max_tokens=req.max_tokens,
        )

    try:
        message = await asyncio.to_thread(_generate)
    except Exception as e:  # noqa: BLE001 — log detail, return a generic message
        log.error("sandbox.ollama_error", error=str(e))
        raise HTTPException(502, "Sandbox generation failed (is Ollama running?)") from e

    meta = message.encoding_metadata
    out: dict = {
        "model": model,
        "hidden_text": req.hidden_text,
        "cover_text": message.cover_text,
        "encoding_metadata": {
            "bits_embedded": meta.get("bits_embedded", 0),
            "bits_requested": meta.get("bits_requested", 0),
            "encoding_rate": round(meta.get("encoding_rate", 0.0), 4),
        },
    }

    if req.analyze and message.cover_text.strip():
        if _interceptor is None or _semaphore is None:
            raise HTTPException(503, "Pipeline not initialized — server still starting")
        async with _semaphore:
            response, event = await asyncio.to_thread(
                _run_pipeline, AnalyzeRequest(text=message.cover_text, neutralize=True)
            )
        await _manager.broadcast(event)
        out["analysis"] = response.model_dump()

    return out


@_router.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    """
    Live event stream. On connect we send a snapshot (config + metrics); after
    that, each completed analysis is pushed as a `verdict` event. Incoming
    messages are ignored (the socket is used only to keep the connection open).
    """
    if not await _manager.connect(ws, _config.middleware.max_ws_connections):
        return  # at capacity — socket was closed with code 1013
    try:
        await ws.send_json({
            "type": "hello",
            "model": _config.interceptor.analysis_model,
            "thresholds": _config.detection.model_dump(),
            "metrics": {"requests_total": _request_count, "threat_counts": _threat_counts},
        })
        while True:
            # Block until the client sends/pings; we don't act on the content.
            await ws.receive_text()
    except WebSocketDisconnect:
        _manager.disconnect(ws)
    except Exception:  # noqa: BLE001 — any transport error → drop the client
        _manager.disconnect(ws)


# ── App Instance ─────────────────────────────────────────────────────
app = create_app()


def main():
    """CLI entry point: warden --config configs/default.yaml --port 8400"""
    import argparse

    parser = argparse.ArgumentParser(description="Steganography Warden Server")
    parser.add_argument("--config", default=None, help="Path to a YAML config profile")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    args = parser.parse_args()

    # Propagate the chosen config to the (re-)imported app via env var so it is
    # picked up by create_app() → load_config() in both reload and non-reload modes.
    if args.config:
        os.environ["WARDEN_CONFIG"] = args.config

    resolved = resolve_config_path(args.config)
    cfg = load_config(args.config)
    log.info("config.loaded", source=str(resolved) if resolved else "built-in defaults")

    uvicorn.run(
        "warden.middleware.server:app",
        host=args.host or cfg.middleware.host,
        port=args.port or cfg.middleware.port,
        reload=args.reload,
        log_level=cfg.middleware.log_level,
    )


if __name__ == "__main__":
    main()
