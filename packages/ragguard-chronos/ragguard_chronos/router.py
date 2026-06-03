"""/retrieve router — Chronos temporal decay re-ranking endpoint.

POST /retrieve
--------------
Accepts a query string, retrieves candidate chunks from ChromaDB, applies
the :class:`~ragguard_chronos.scorer.DecayScorer`, and returns results in
the standard RAGGuard envelope::

    {
        "data": {
            "query": str,
            "chunks": [
                {
                    "id": str,
                    "document": str,
                    "metadata": {...},
                    "semantic_score": float,
                    "recency_score": float,
                    "final_score": float,
                    "days_old": float | null,
                    "evergreen": bool
                },
                ...
            ]
        },
        "meta": {
            "collection": str,
            "n_results": int,
            "alpha": float,
            "beta": float,
            "halflife_days": float
        },
        "warnings": []
    }
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from ragguard_core.config import Settings

from ragguard_chronos.chroma import ChromaAdapter
from ragguard_chronos.scorer import DecayConfig, DecayScorer

logger = logging.getLogger("ragguard.chronos.router")

router = APIRouter(prefix="/retrieve", tags=["chronos"])

_settings = Settings()


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class RetrieveRequest(BaseModel):
    """Body for POST /retrieve.

    Attributes
    ----------
    query:
        Natural-language query string.
    collection:
        ChromaDB collection to query.  Defaults to the configured default.
    n_results:
        Maximum number of chunks to retrieve before re-ranking.
    alpha:
        Semantic similarity weight (overrides default config).
    beta:
        Temporal recency weight (overrides default config).
    halflife_days:
        Half-life in days for the recency formula.
    where:
        Optional ChromaDB metadata filter dict.
    """

    query: str = Field(..., min_length=1, description="Natural-language query")
    collection: str = Field(
        default="",
        description="ChromaDB collection (defaults to settings value)",
    )
    n_results: int = Field(default=5, ge=1, le=100)
    alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    beta: float = Field(default=0.3, ge=0.0, le=1.0)
    halflife_days: float = Field(default=365.0, gt=0.0)
    where: dict[str, Any] | None = Field(default=None)


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post(
    "",
    summary="Retrieve and re-rank chunks with temporal decay",
    response_description="Standard envelope with ranked chunks",
    status_code=status.HTTP_200_OK,
)
async def retrieve(body: RetrieveRequest) -> dict[str, Any]:
    """Retrieve chunks from ChromaDB and re-rank using Chronos temporal decay.

    Parameters
    ----------
    body:
        :class:`RetrieveRequest` JSON body.

    Returns
    -------
    dict[str, Any]
        Standard ``{data, meta, warnings}`` envelope.

    Raises
    ------
    HTTPException
        ``503`` when the vector store is unreachable.
        ``422`` when the request body is invalid (handled by FastAPI).
    """
    t0 = time.perf_counter()
    warnings: list[str] = []

    collection = body.collection or _settings.chroma_collection

    # Instantiate scorer
    cfg = DecayConfig(
        alpha=body.alpha,
        beta=body.beta,
        halflife_days=body.halflife_days,
    )
    scorer = DecayScorer(cfg)
    adapter = ChromaAdapter(_settings)

    # Health guard
    if not await adapter.health():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB is unreachable",
        )

    # Query vector store
    results = await adapter.query(
        collection=collection,
        query_texts=[body.query],
        n_results=body.n_results,
        where=body.where,
    )
    result = results[0]

    ids: list[str] = result.get("ids", [])
    documents: list[str] = result.get("documents", [])
    metadatas: list[dict[str, Any]] = result.get("metadatas", [])
    distances: list[float] = result.get("distances", [])

    if not ids:
        warnings.append("No chunks found for the given query and collection.")

    # Re-rank
    ranked = scorer.rank(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        distances=distances,
    )

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "retrieve query=%r collection=%s chunks=%d latency_ms=%.1f",
        body.query,
        collection,
        len(ranked),
        latency_ms,
    )

    chunks_out = [
        {
            "id": c.id,
            "document": c.document,
            "metadata": c.metadata,
            "semantic_score": round(c.semantic_score, 6),
            "recency_score": round(c.recency_score, 6),
            "final_score": round(c.final_score, 6),
            "days_old": round(c.days_old, 2) if c.days_old is not None else None,
            "evergreen": c.evergreen,
        }
        for c in ranked
    ]

    return {
        "data": {
            "query": body.query,
            "chunks": chunks_out,
        },
        "meta": {
            "collection": collection,
            "n_results": body.n_results,
            "alpha": body.alpha,
            "beta": body.beta,
            "halflife_days": body.halflife_days,
            "latency_ms": round(latency_ms, 2),
        },
        "warnings": warnings,
    }
