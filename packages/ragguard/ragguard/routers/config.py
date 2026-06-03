"""GET /config — return the current RAGGuard pipeline configuration.

Returns the live pipeline defaults and available runtime overrides in the
standard RAGGuard envelope::

    {
        "data": {
            "pipeline_defaults": {...},
            "engines": {
                "chronos": {...},
                "concord": {...},
                "verify": {...},
                "llm": {...}
            },
            "settings": {
                "app_name": str,
                "app_version": str,
                "chroma_host": str,
                "chroma_port": int,
                "chroma_collection": str
            }
        },
        "meta": {
            "overridable_fields": [...]
        },
        "warnings": []
    }

This endpoint intentionally **never** exposes secrets (API keys, passwords).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, status
from ragguard_core.config import Settings

from ragguard.pipeline import PipelineConfig

logger = logging.getLogger("ragguard.routers.config")

router = APIRouter(prefix="/config", tags=["pipeline"])

_settings = Settings()
_default_cfg = PipelineConfig()

# Fields that are safe to expose (no secrets)
_SAFE_SETTINGS_FIELDS = {
    "app_name",
    "app_version",
    "log_level",
    "chroma_host",
    "chroma_port",
    "chroma_collection",
    "mlflow_tracking_uri",
}


@router.get(
    "",
    summary="Return current RAGGuard pipeline configuration",
    response_description="Standard envelope with pipeline defaults",
    status_code=status.HTTP_200_OK,
)
async def get_config() -> dict[str, Any]:
    """Return the current pipeline configuration.

    Exposes pipeline defaults and safe settings fields.
    API keys and credentials are **never** included.

    Returns
    -------
    dict[str, Any]
        Standard ``{data, meta, warnings}`` envelope.
    """
    # Pipeline defaults
    pipeline_defaults = _default_cfg.model_dump()

    # Safe settings (no secrets)
    safe_settings = {
        k: v
        for k, v in _settings.model_dump().items()
        if k in _SAFE_SETTINGS_FIELDS
    }

    # Per-engine capability summary
    engines: dict[str, Any] = {
        "chronos": {
            "description": "Temporal decay re-ranking engine",
            "default_alpha": _default_cfg.alpha,
            "default_beta": _default_cfg.beta,
            "default_halflife_days": _default_cfg.halflife_days,
        },
        "concord": {
            "description": "Contradiction detection engine",
            "default_sim_threshold": _default_cfg.sim_threshold,
            "default_contradict_threshold": _default_cfg.contradict_threshold,
            "labels": ["ENTAIL", "NEUTRAL", "CONTRADICT", "PARTIAL_CONFLICT"],
        },
        "verify": {
            "description": "Citation verification engine",
            "default_max_web_fetches": _default_cfg.max_web_fetches,
            "default_partial_threshold": _default_cfg.partial_threshold,
            "labels": ["VERIFIED", "HALLUCINATED", "UNVERIFIED", "PARTIAL"],
            "citation_styles": [
                "numeric", "author_year", "footnote", "url", "llm"
            ],
        },
        "llm": {
            "description": "LLM generation stage",
            "default_model": _default_cfg.llm_model,
            "default_temperature": _default_cfg.llm_temperature,
            "default_max_tokens": _default_cfg.max_tokens,
        },
    }

    overridable = list(pipeline_defaults.keys())

    logger.debug("config requested")

    return {
        "data": {
            "pipeline_defaults": pipeline_defaults,
            "engines": engines,
            "settings": safe_settings,
        },
        "meta": {
            "overridable_fields": overridable,
        },
        "warnings": [],
    }
