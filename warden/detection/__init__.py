# ============================================================================
# warden/detection/__init__.py — Phase 3: Detection Engine
# ============================================================================
# Re-exports the engine and verdict types.
# Usage: from warden.detection import DetectionEngine, DetectionVerdict
# ============================================================================

from .engine import AnomalyPoint, DetectionEngine, DetectionVerdict, ThreatLevel
