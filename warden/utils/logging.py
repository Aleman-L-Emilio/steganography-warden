# ============================================================================
# warden/utils/logging.py — Structured logging and pipeline latency tracing
# ============================================================================
# Uses structlog for machine-parseable key=value log output.
# PipelineMetrics accumulates timing data across all pipeline stages.
# trace_stage() is a context manager that times any pipeline stage.
#
# Example log output:
#   2024-01-15T10:30:45Z [info] stage.enter  stage=intercept
#   2024-01-15T10:30:45Z [info] stage.exit   stage=intercept elapsed_ms=89.2
# ============================================================================

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field

import structlog

# --- Configure structlog for human-readable colored console output ---
structlog.configure(
    processors=[
        # Add ISO timestamp to every log line
        structlog.processors.TimeStamper(fmt="iso"),
        # Add log level (info, warning, error)
        structlog.processors.add_log_level,
        # Include stack traces on errors
        structlog.processors.StackInfoRenderer(),
        # Render as colored text for terminal (switch to JSONRenderer for prod)
        structlog.dev.ConsoleRenderer(colors=True),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(0),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

# Global logger instance — import this in other modules:
#   from warden.utils.logging import log
#   log.info("something.happened", key="value")
log = structlog.get_logger("warden")


@dataclass
class PipelineMetrics:
    """
    Accumulates per-request latency and detection metrics.

    Created at the start of each API request. Each pipeline stage writes its
    timing into stage_timings_ms. At the end, the API response includes the
    full breakdown so you can see exactly where time is spent.

    Example:
        metrics = PipelineMetrics()
        with trace_stage(metrics, "intercept"):
            # ... do interception ...
        with trace_stage(metrics, "detect"):
            # ... do detection ...
        print(metrics.summary())
        # {'total_latency_ms': 123.4, 'stage_timings_ms': {'intercept': 89.2, 'detect': 34.2}, ...}
    """
    # Maps stage name → milliseconds taken
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    # Total tokens analyzed in this request
    tokens_processed: int = 0
    # Number of anomalous positions flagged
    anomalies_flagged: int = 0
    # Mean entropy across all token positions
    entropy_mean: float = 0.0
    # Maximum KL divergence observed
    kl_max: float = 0.0
    # Whether neutralization was applied
    neutralization_applied: bool = False

    @property
    def total_latency_ms(self) -> float:
        """Sum of all stage timings."""
        return sum(self.stage_timings_ms.values())

    def summary(self) -> dict:
        """Serializable summary for API responses and logging."""
        return {
            "total_latency_ms": round(self.total_latency_ms, 2),
            "stage_timings_ms": {k: round(v, 2) for k, v in self.stage_timings_ms.items()},
            "tokens_processed": self.tokens_processed,
            "anomalies_flagged": self.anomalies_flagged,
            "entropy_mean": round(self.entropy_mean, 4),
            "kl_max": round(self.kl_max, 4),
            "neutralization_applied": self.neutralization_applied,
        }


@contextmanager
def trace_stage(metrics: PipelineMetrics, stage_name: str) -> Generator[None, None, None]:
    """
    Context manager that times a pipeline stage.

    Usage:
        with trace_stage(metrics, "detect"):
            verdict = engine.analyze(data)
        # metrics.stage_timings_ms["detect"] is now set

    Logs entry and exit with elapsed time for observability.
    """
    log.info("stage.enter", stage=stage_name)
    t0 = time.perf_counter()  # High-resolution timer
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000  # Convert to milliseconds
        metrics.stage_timings_ms[stage_name] = elapsed_ms
        log.info("stage.exit", stage=stage_name, elapsed_ms=round(elapsed_ms, 2))
