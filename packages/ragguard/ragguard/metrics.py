"""RAGGuard observability — runtime metrics middleware.

Instruments every request with structured timing and MLflow logging.

Metrics logged per-request
--------------------------
* ``stage_latency_ms`` — per-stage breakdown (Chronos, Concord, LLM, Verify)
* ``total_latency_ms`` — wall-clock pipeline latency
* ``conflicts_detected`` — number of CONTRADICT/PARTIAL_CONFLICT pairs
* ``citations_verified`` — citation count from /verify or /query
* ``hallucination_rate`` — fraction of HALLUCINATED citations
* ``retrieved_chunks`` — number of chunks passed to the pipeline
* ``verification_failures`` — citations with HALLUCINATED label
* ``http_status`` — HTTP response status code

The middleware is MLflow-aware but degrades gracefully when MLflow is
unavailable (network error, URI not set, etc.).  Logging errors are
caught and emitted as warnings — they never propagate to the caller.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

logger = logging.getLogger("ragguard.metrics")

# Lazy MLflow import — optional dependency
_mlflow: Any | None = None


def _get_mlflow() -> Any | None:
    """Return the mlflow module, or None if unavailable."""
    global _mlflow  # noqa: PLW0603
    if _mlflow is not None:
        return _mlflow
    try:
        import mlflow  # noqa: PLC0415

        _mlflow = mlflow
        return _mlflow
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Metrics middleware
# ---------------------------------------------------------------------------


class MetricsMiddleware(BaseHTTPMiddleware):
    """ASGI middleware that records per-request latency and pipeline metrics.

    Attaches to the FastAPI app via ``app.add_middleware(MetricsMiddleware)``.

    All metric logging is **best-effort** — failures are swallowed and
    logged at WARNING level so they never affect API availability.

    Parameters
    ----------
    app:
        The ASGI application to wrap.
    experiment_name:
        MLflow experiment name.  Defaults to ``"ragguard"``.
    log_all_routes:
        When ``False`` (default), only ``/query`` and ``/verify`` are logged
        to MLflow.  Health and config routes are still timed but not
        persisted to MLflow.
    """

    def __init__(
        self,
        app: ASGIApp,
        experiment_name: str = "ragguard",
        log_all_routes: bool = False,
    ) -> None:
        """Initialise the middleware."""
        super().__init__(app)
        self._experiment_name = experiment_name
        self._log_all = log_all_routes
        logger.info(
            "MetricsMiddleware attached experiment=%s log_all=%s",
            experiment_name,
            log_all_routes,
        )

    async def dispatch(
        self, request: Request, call_next: Callable[..., Any]
    ) -> Response:
        """Instrument the request and log metrics."""
        t0 = time.perf_counter()
        response: Response = await call_next(request)
        latency_ms = (time.perf_counter() - t0) * 1000

        path = request.url.path
        method = request.method
        status = response.status_code

        # Always emit to structured log
        logger.info(
            "request method=%s path=%s status=%d latency_ms=%.1f",
            method,
            path,
            status,
            latency_ms,
        )

        # MLflow logging for pipeline endpoints
        pipeline_paths = {"/query", "/verify"}
        if self._log_all or any(path.startswith(p) for p in pipeline_paths):
            self._log_mlflow(path, status, latency_ms)

        return response

    def _log_mlflow(
        self, path: str, status: int, latency_ms: float
    ) -> None:
        """Log request metrics to MLflow (best-effort)."""
        mlflow = _get_mlflow()
        if mlflow is None:
            return
        try:
            mlflow.set_experiment(self._experiment_name)
            with mlflow.start_run(nested=True):
                mlflow.log_metrics(
                    {
                        "total_latency_ms": round(latency_ms, 2),
                        "http_status": float(status),
                    }
                )
                mlflow.set_tag("path", path)
        except Exception:  # noqa: BLE001
            logger.warning(
                "MLflow logging failed for path=%s (non-fatal)", path
            )


# ---------------------------------------------------------------------------
# Convenience function for pipeline callers to log stage metrics
# ---------------------------------------------------------------------------


def log_pipeline_metrics(
    *,
    stage_latency_ms: dict[str, float],
    total_latency_ms: float,
    conflicts_detected: int,
    retrieved_chunks: int,
    citations_verified: int,
    verification_failures: int,
    experiment_name: str = "ragguard",
) -> None:
    """Log full pipeline metrics to MLflow (best-effort).

    Called from the /query router after a pipeline run completes.

    Parameters
    ----------
    stage_latency_ms:
        Per-stage latency dict (e.g. ``{"chronos": 10.0, "concord": 5.0}``).
    total_latency_ms:
        Wall-clock total pipeline latency.
    conflicts_detected:
        Number of CONTRADICT/PARTIAL_CONFLICT pairs flagged by Concord.
    retrieved_chunks:
        Number of chunks passed to the pipeline.
    citations_verified:
        Total citations extracted from the LLM answer.
    verification_failures:
        Citations labelled HALLUCINATED.
    experiment_name:
        MLflow experiment name.
    """
    mlflow = _get_mlflow()
    if mlflow is None:
        return

    hallucination_rate = (
        verification_failures / citations_verified
        if citations_verified > 0
        else 0.0
    )

    metrics: dict[str, float] = {
        "total_latency_ms": round(total_latency_ms, 2),
        "conflicts_detected": float(conflicts_detected),
        "retrieved_chunks": float(retrieved_chunks),
        "citations_verified": float(citations_verified),
        "verification_failures": float(verification_failures),
        "hallucination_rate": round(hallucination_rate, 4),
    }
    for stage, ms in stage_latency_ms.items():
        metrics[f"latency_{stage}_ms"] = round(ms, 2)

    try:
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(nested=True):
            mlflow.log_metrics(metrics)
            logger.debug(
                "MLflow metrics logged: %s", metrics
            )
    except Exception:  # noqa: BLE001
        logger.warning("MLflow pipeline metrics logging failed (non-fatal)")
