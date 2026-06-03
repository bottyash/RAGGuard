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
from ragguard_core.config import Settings

from ragguard.routers import health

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

app.include_router(health.router)

logger.info("app=%s routes registered", settings.app_name)
