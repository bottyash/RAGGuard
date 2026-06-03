"""RAGGuard FastAPI application entry-point.

Run with:
    uvicorn ragguard.main:app --reload
"""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ragguard_chronos.router import router as chronos_router
from ragguard_concord.router import router as concord_router
from ragguard_core.config import Settings
from ragguard_verify.router import router as verify_router

from ragguard.metrics import MetricsMiddleware
from ragguard.routers import health
from ragguard.routers.config import router as config_router
from ragguard.routers.query import router as query_router

# ---------------------------------------------------------------------------
# Structured logging — emit JSON-friendly key=value pairs to stdout
# ---------------------------------------------------------------------------
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
)
logger = logging.getLogger("ragguard")

settings = Settings()

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup → yield → shutdown."""
    logger.info(
        "starting app=%s version=%s log_level=%s",
        settings.app_name,
        settings.app_version,
        settings.log_level,
    )
    logging.getLogger().setLevel(settings.log_level.upper())
    yield
    logger.info("shutting down app=%s", settings.app_name)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAGGuard",
    description=(
        "Production-grade RAG safety platform — Chronos · Concord · Verify"
    ),
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(MetricsMiddleware, experiment_name=settings.app_name)

app.include_router(health.router)
app.include_router(chronos_router)
app.include_router(concord_router)
app.include_router(verify_router)
app.include_router(query_router)
app.include_router(config_router)

logger.info("app=%s routes registered", settings.app_name)
