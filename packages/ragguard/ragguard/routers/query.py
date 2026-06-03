"""POST /query — full RAGGuard pipeline endpoint.

Accepts a query + pre-retrieved chunks, runs the full pipeline
(Chronos → Concord → LLM → Verify), and returns the answer with
safety metadata in the standard RAGGuard envelope::

    {
        "data": {
            "query": str,
            "answer": str,
            "conflicts_injected": int,
            "ranked_chunks": [...],
            "conflict_pairs": [...],
            "verify_results": [...]
        },
        "meta": {
            "latency_ms": float,
            "stage_latency_ms": {...},
            "top_k": int,
            "model": str
        },
        "warnings": []
    }
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, status
from pydantic import BaseModel, Field
from ragguard_verify.flagger import VerifyLabel

from ragguard.metrics import log_pipeline_metrics
from ragguard.pipeline import PipelineConfig, RAGGuardPipeline

logger = logging.getLogger("ragguard.routers.query")

router = APIRouter(prefix="/query", tags=["pipeline"])

# ---------------------------------------------------------------------------
# Singleton pipeline (stub backends; real backends injected in production)
# ---------------------------------------------------------------------------
_pipeline = RAGGuardPipeline()


# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------


class ChunkInput(BaseModel):
    """A single pre-retrieved chunk.

    Attributes
    ----------
    id:
        Unique chunk identifier.
    document:
        Raw text of the chunk.
    metadata:
        Arbitrary metadata dict (should include ``published_at``
        for Chronos temporal scoring).
    distance:
        Semantic distance from the query (lower = more similar).
        Converted to ``similarity = 1 - distance`` inside Chronos.
    """

    id: str = Field(..., description="Unique chunk ID")
    document: str = Field(..., description="Chunk text")
    metadata: dict[str, Any] = Field(default_factory=dict)
    distance: float = Field(default=0.5, ge=0.0, le=2.0)


class QueryRequest(BaseModel):
    """Body for POST /query.

    Attributes
    ----------
    query:
        The user's natural-language question.
    chunks:
        Pre-retrieved chunks to pass through the pipeline.
    config:
        Optional per-request pipeline config overrides.
    """

    query: str = Field(..., min_length=1, description="User query")
    chunks: list[ChunkInput] = Field(
        ..., description="Pre-retrieved chunks (≥ 0)"
    )
    config: PipelineConfig | None = Field(
        default=None, description="Pipeline config overrides"
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post(
    "",
    summary="Run the full RAGGuard pipeline",
    response_description="Standard envelope with answer and safety metadata",
    status_code=status.HTTP_200_OK,
)
async def query(body: QueryRequest) -> dict[str, Any]:
    """Run the full RAGGuard pipeline on pre-retrieved chunks.

    Pipeline stages: Chronos → Concord → LLM → Verify.

    Parameters
    ----------
    body:
        :class:`QueryRequest` JSON body.

    Returns
    -------
    dict[str, Any]
        Standard ``{data, meta, warnings}`` envelope.
    """
    # Convert ChunkInput list to plain dicts
    raw_chunks = [
        {
            "id": c.id,
            "document": c.document,
            "metadata": c.metadata,
            "distance": c.distance,
        }
        for c in body.chunks
    ]

    result = await _pipeline.run(
        query=body.query,
        chunks=raw_chunks,
        config=body.config,
    )

    # Serialise ranked chunks
    ranked_out = [
        {
            "id": rc.id,
            "document": rc.document,
            "final_score": round(rc.final_score, 6),
            "semantic_score": round(rc.semantic_score, 6),
            "recency_score": round(rc.recency_score, 6),
            "days_old": rc.days_old,
            "evergreen": rc.evergreen,
        }
        for rc in result.ranked_chunks
    ]

    # Serialise conflict pairs
    conflicts_out = [
        {
            "chunk_i_index": cr.pair.i,
            "chunk_j_index": cr.pair.j,
            "chunk_i_preview": cr.chunk_i[:120],
            "chunk_j_preview": cr.chunk_j[:120],
            "label": cr.label.value,
            "nli_label": cr.nli_label.value,
            "score": round(cr.score, 6),
        }
        for cr in result.conflict_pairs
        if cr.label.value in {"CONTRADICT", "PARTIAL_CONFLICT"}
    ]

    # Serialise verify results
    verify_out = [
        {
            "raw": vr.citation.raw,
            "style": vr.citation.style.value,
            "label": vr.label.value,
            "confidence": round(vr.confidence, 6),
            "suggestion": vr.suggestion,
        }
        for vr in result.verify_results
    ]

    # Compute verify stats for MLflow
    verification_failures = sum(
        1 for vr in result.verify_results
        if vr.label == VerifyLabel.HALLUCINATED
    )
    log_pipeline_metrics(
        stage_latency_ms=result.stage_latency_ms,
        total_latency_ms=result.latency_ms,
        conflicts_detected=result.conflicts_injected,
        retrieved_chunks=len(body.chunks),
        citations_verified=len(result.verify_results),
        verification_failures=verification_failures,
    )

    return {
        "data": {
            "query": result.query,
            "answer": result.answer,
            "conflicts_injected": result.conflicts_injected,
            "ranked_chunks": ranked_out,
            "conflict_pairs": conflicts_out,
            "verify_results": verify_out,
        },
        "meta": {
            "latency_ms": round(result.latency_ms, 2),
            "stage_latency_ms": result.stage_latency_ms,
            "top_k": result.config.top_k,
            "model": result.config.llm_model,
        },
        "warnings": result.warnings,
    }
