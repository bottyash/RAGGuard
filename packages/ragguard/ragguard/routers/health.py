"""Health router — /health endpoint.

Returns a standard envelope:
    {"data": {...}, "meta": {...}, "warnings": []}
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter
from ragguard_core.config import Settings

logger = logging.getLogger("ragguard.health")

router = APIRouter(tags=["health"])

_settings = Settings()


@router.get(
    "/health",
    summary="Service health check",
    response_description="Health status envelope",
)
async def health() -> dict[str, Any]:
    """Return the current health status of the RAGGuard service.

    Returns
    -------
    dict[str, Any]
        Standard response envelope with ``data``, ``meta``, and ``warnings``.

    Example response::

        {
            "data": {"status": "ok"},
            "meta": {"service": "ragguard", "version": "0.1.0"},
            "warnings": []
        }
    """
    logger.info("health check requested")
    return {
        "data": {"status": "ok"},
        "meta": {
            "service": _settings.app_name,
            "version": _settings.app_version,
        },
        "warnings": [],
    }
