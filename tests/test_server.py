# ============================================================================
# tests/test_server.py — FastAPI middleware (interceptor stubbed, no model load)
# ============================================================================
# The `client` fixture (see conftest.py) swaps ActivationInterceptor for a
# FakeInterceptor, so the whole HTTP + WebSocket surface runs without torch.
# ============================================================================

from fastapi.testclient import TestClient

from warden.middleware import server
from warden.utils.config import MiddlewareConfig, WardenConfig

from .conftest import FakeInterceptor


def _client_with(monkeypatch, config: WardenConfig) -> TestClient:
    """A TestClient over an app built with a custom (hardened) config."""
    monkeypatch.setattr(server, "ActivationInterceptor", FakeInterceptor)
    return TestClient(server.create_app(config=config))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_config_endpoint_exposes_thresholds(client):
    r = client.get("/v1/config")
    assert r.status_code == 200
    cfg = r.json()
    assert "detection" in cfg and "fusion" in cfg["detection"]
    assert cfg["detection"]["entropy_z_threshold"] == 2.5
    assert cfg["interceptor"]["analysis_model"] == "gpt2"


def test_analyze_clean_text(client):
    r = client.post("/v1/analyze", json={
        "text": "The weather today is mild with a gentle breeze and clear skies.",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["threat_level"] in ("CLEAN", "SUSPICIOUS", "HIGH", "CRITICAL")
    assert "entropy_timeseries" in body
    assert isinstance(body["stage_timings_ms"], dict)
    assert "periodicity_score" in body


def test_analyze_stego_triggers_neutralization(client):
    r = client.post("/v1/analyze", json={"text": "[STEGO] covert payload here"})
    assert r.status_code == 200
    body = r.json()
    assert body["threat_level"] in ("HIGH", "CRITICAL")
    # Neutralization is enabled by default for serious threats.
    assert body["neutralized_text"] is not None
    assert body["anomaly_count"] > 0


def test_metrics_counts_requests(client):
    client.post("/v1/analyze", json={"text": "hello there, general analysis."})
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["requests_total"] >= 1
    assert set(body["threat_counts"]) == {"CLEAN", "SUSPICIOUS", "HIGH", "CRITICAL"}


def test_analyze_batch(client):
    r = client.post("/v1/analyze_batch", json={
        "texts": ["A clean sentence about coffee.", "[STEGO] hidden payload", "Another ordinary line."],
        "neutralize": False,
    })
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 3
    assert body["summary"]["count"] == 3
    assert sum(body["summary"]["threat_counts"].values()) == 3
    # The [STEGO] message must be flagged serious.
    assert any(x["threat_level"] in ("HIGH", "CRITICAL") for x in body["results"])


class _FakeStegoMessage:
    def __init__(self, cover_text: str):
        self.cover_text = cover_text
        self.encoding_metadata = {"bits_embedded": 40, "bits_requested": 40, "encoding_rate": 0.5}


class _FakeSender:
    """Stand-in for SteganographicSender — no Ollama needed."""
    def __init__(self, model="", base_url="", temperature=0.7):
        self.model = model

    def encode(self, payload_bits, cover_prompt, max_tokens):
        return _FakeStegoMessage("[STEGO] a fabricated covert cover paragraph for the demo.")


def test_sandbox_generate(client, monkeypatch):
    from warden.middleware import server
    monkeypatch.setattr(server, "SteganographicSender", _FakeSender)

    r = client.post("/v1/sandbox/generate", json={"hidden_text": "HI", "analyze": True})
    assert r.status_code == 200
    body = r.json()
    assert body["cover_text"].startswith("[STEGO]")
    assert body["encoding_metadata"]["bits_embedded"] == 40
    # The generated cover text runs back through detection.
    assert body["analysis"]["threat_level"] in ("HIGH", "CRITICAL")


class _FakeOllamaClient:
    def __init__(self, host=None):
        self.host = host

    def generate(self, model, prompt, options, stream):
        return {"response": "[STEGO] proxied covert text from the model."}


def test_proxy_scans_generated_text(client, monkeypatch):
    import ollama
    monkeypatch.setattr(ollama, "Client", _FakeOllamaClient)

    r = client.post("/v1/proxy", json={"model": "llama3", "prompt": "Write about mornings."})
    assert r.status_code == 200
    body = r.json()
    assert "[STEGO]" in body["response"]
    assert body["warden_analysis"]["threat_level"] in ("HIGH", "CRITICAL")


def test_security_headers_present(client):
    r = client.get("/health")
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert r.headers.get("Referrer-Policy") == "no-referrer"


def test_batch_rejects_oversized(client):
    # Default cap is 25 messages → 26 must be refused with 413.
    r = client.post("/v1/analyze_batch", json={"texts": ["x"] * 26})
    assert r.status_code == 413


def test_proxy_disabled_returns_403(monkeypatch):
    cfg = WardenConfig(middleware=MiddlewareConfig(enable_proxy_endpoints=False))
    with _client_with(monkeypatch, cfg) as c:
        assert c.post("/v1/proxy", json={"model": "llama3", "prompt": "hi"}).status_code == 403
        assert c.post("/v1/sandbox/generate", json={"hidden_text": "HI"}).status_code == 403


def test_rate_limit_returns_429(monkeypatch):
    cfg = WardenConfig(middleware=MiddlewareConfig(rate_limit_per_minute=2))
    with _client_with(monkeypatch, cfg) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/health").status_code == 200
        blocked = c.get("/health")
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


def test_websocket_broadcasts_verdict(client):
    """Connecting clients get a hello snapshot, then a verdict per analysis."""
    with client.websocket_connect("/ws/stream") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert "thresholds" in hello

        r = client.post("/v1/analyze", json={"text": "[STEGO] broadcast me to the live feed"})
        assert r.status_code == 200

        event = ws.receive_json()
        assert event["type"] == "verdict"
        assert event["threat_level"] in ("HIGH", "CRITICAL")
        assert "composite_score" in event
