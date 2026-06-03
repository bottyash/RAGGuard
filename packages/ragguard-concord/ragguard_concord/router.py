"""/contradict router — Concord contradiction detection endpoint.

POST /contradict[?mode=sync|async]
------------------------------------
Accepts a list of text chunks, runs the full Concord pipeline, and
returns flagged pairs in the standard RAGGuard envelope::

    {
        "data": {
            "total_pairs": int,
            "flagged_pairs": [
                {
                    "chunk_i_index": int,
                    "chunk_j_index": int,
                    "chunk_i": str,
                    "chunk_j": str,
                    "label": "CONTRADICT" | "PARTIAL_CONFLICT" | ...,
                    "nli_label": str,
                    "score": float,
                    "similarity": float | null
                },
                ...
            ]
        },
        "meta": {
            "mode": "sync" | "async",
            "sim_threshold": float,
            "contradict_threshold": float,
            "partial_conflict_ceiling": float,
            "latency_ms": float
        },
        "warnings": []
    }

``?mode=async`` schedules the job and returns ``202 Accepted`` with a
job token.  ``?mode=sync`` (default) blocks until results are ready.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Query
from pydantic import BaseModel, Field
from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction

from ragguard_concord.tagger import ConflictLabel, ConflictTagger, TaggedResult

logger = logging.getLogger("ragguard.concord.router")

router = APIRouter(prefix="/contradict", tags=["concord"])

# ---------------------------------------------------------------------------
# In-process job store for async mode (production would use Redis / DB)
# ---------------------------------------------------------------------------
_jobs: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Stub NLI backend (used when no heavy backend is configured at startup)
# ---------------------------------------------------------------------------


class _StubBackend(NLIBackend):
    """Lightweight fallback backend returning NEUTRAL for all pairs.

    Replace this by injecting a real backend via dependency injection
    in later phases when model weights are available.
    """

    async def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Return NEUTRAL for any pair (stub)."""
        return NLIPrediction(
            label=NLILabel.NEUTRAL,
            score=0.5,
            premise=premise,
            hypothesis=hypothesis,
        )

    async def predict_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[NLIPrediction]:
        """Return NEUTRAL for every pair (stub)."""
        return [
            NLIPrediction(
                label=NLILabel.NEUTRAL,
                score=0.5,
                premise=p,
                hypothesis=h,
            )
            for p, h in pairs
        ]

    async def health(self) -> bool:
        """Always healthy."""
        return True


_DEFAULT_BACKEND: NLIBackend = _StubBackend()


# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------


class ContradictRequest(BaseModel):
    """Body for POST /contradict.

    Attributes
    ----------
    chunks:
        List of text chunks to analyse.  Must contain at least 2 items.
    embeddings:
        Optional pre-computed embeddings aligned with *chunks*.
        Used for cosine pruning.
    metadatas:
        Optional metadata dicts aligned with *chunks*.
    sim_threshold:
        Cosine similarity pruning threshold.  Default 0.3.
    contradict_threshold:
        Minimum NLI contradiction score to flag a pair.  Default 0.5.
    partial_conflict_ceiling:
        Contradiction score below this value yields PARTIAL_CONFLICT.
        Default 0.85.
    batch:
        Use batched NLI inference.  Default True.
    """

    chunks: list[str] = Field(
        ..., description="Text chunks to analyse (≥ 2)"
    )
    embeddings: list[list[float]] | None = Field(default=None)
    metadatas: list[dict[str, Any]] | None = Field(default=None)
    sim_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    contradict_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    partial_conflict_ceiling: float = Field(default=0.85, ge=0.0, le=1.0)
    batch: bool = Field(default=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _backend() -> NLIBackend:
    """Return the active NLI backend (injectable in future phases)."""
    return _DEFAULT_BACKEND


def _serialise_results(
    results: list[TaggedResult],
    filter_labels: frozenset[ConflictLabel] | None = None,
) -> list[dict[str, Any]]:
    """Serialise TaggedResult list, optionally filtering by label."""
    out: list[dict[str, Any]] = []
    target = filter_labels or frozenset(ConflictLabel)
    for r in results:
        if r.label not in target:
            continue
        out.append(
            {
                "chunk_i_index": r.pair.i,
                "chunk_j_index": r.pair.j,
                "chunk_i": r.chunk_i,
                "chunk_j": r.chunk_j,
                "label": r.label,
                "nli_label": r.nli_label,
                "score": round(r.score, 6),
                "similarity": (
                    round(r.pair.similarity, 4)
                    if r.pair.similarity is not None
                    else None
                ),
            }
        )
    return out


async def _run_pipeline(
    body: ContradictRequest,
    backend: NLIBackend,
) -> tuple[list[TaggedResult], float]:
    """Execute the Concord pipeline and return results + latency_ms."""
    t0 = time.perf_counter()
    tagger = ConflictTagger(
        backend=backend,
        sim_threshold=body.sim_threshold,
        contradict_threshold=body.contradict_threshold,
        partial_conflict_ceiling=body.partial_conflict_ceiling,
    )
    results = await tagger.tag(
        chunks=body.chunks,
        metadatas=body.metadatas,
        embeddings=body.embeddings,
        batch=body.batch,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    return results, latency_ms


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "",
    summary="Detect contradictions across retrieved chunks",
    response_description="Standard envelope with flagged pairs",
)
async def contradict(
    body: ContradictRequest,
    background_tasks: BackgroundTasks,
    mode: str = Query(default="sync", pattern="^(sync|async)$"),
) -> dict[str, Any]:
    """Detect contradictions among retrieved chunks.

    Parameters
    ----------
    body:
        :class:`ContradictRequest` JSON body.
    mode:
        ``sync`` (default) blocks and returns results immediately.
        ``async`` returns ``202 Accepted`` with a ``job_id`` for polling.

    Returns
    -------
    dict[str, Any]
        Standard ``{data, meta, warnings}`` envelope.
    """
    warnings: list[str] = []

    if len(body.chunks) < 2:
        warnings.append("At least 2 chunks required; returning empty results.")
        return {
            "data": {"total_pairs": 0, "flagged_pairs": []},
            "meta": {"mode": mode, "latency_ms": 0.0},
            "warnings": warnings,
        }

    backend = _backend()
    meta_base: dict[str, Any] = {
        "mode": mode,
        "sim_threshold": body.sim_threshold,
        "contradict_threshold": body.contradict_threshold,
        "partial_conflict_ceiling": body.partial_conflict_ceiling,
    }

    if mode == "async":
        job_id = str(uuid.uuid4())
        _jobs[job_id] = {"status": "pending", "result": None}

        async def _job() -> None:
            results, latency_ms = await _run_pipeline(body, backend)
            _jobs[job_id] = {
                "status": "done",
                "result": results,
                "latency_ms": latency_ms,
            }

        background_tasks.add_task(_job)
        logger.info("async job queued job_id=%s", job_id)
        return {
            "data": {"job_id": job_id, "status": "pending"},
            "meta": {**meta_base, "latency_ms": 0.0},
            "warnings": warnings,
        }

    # --- Sync mode ---
    results, latency_ms = await _run_pipeline(body, backend)

    flagged = _serialise_results(
        results,
        filter_labels=frozenset(
            {ConflictLabel.CONTRADICT, ConflictLabel.PARTIAL_CONFLICT}
        ),
    )

    logger.info(
        "contradict chunks=%d pairs_evaluated=%d flagged=%d latency_ms=%.1f",
        len(body.chunks),
        len(results),
        len(flagged),
        latency_ms,
    )

    return {
        "data": {
            "total_pairs": len(results),
            "flagged_pairs": flagged,
        },
        "meta": {**meta_base, "latency_ms": round(latency_ms, 2)},
        "warnings": warnings,
    }


@router.get(
    "/jobs/{job_id}",
    summary="Poll async contradiction job status",
)
async def get_job(job_id: str) -> dict[str, Any]:
    """Poll the status of an async contradiction job.

    Parameters
    ----------
    job_id:
        Job identifier returned by ``POST /contradict?mode=async``.

    Returns
    -------
    dict[str, Any]
        Standard envelope with ``status`` and optional ``flagged_pairs``.
    """
    job = _jobs.get(job_id)
    if job is None:
        return {
            "data": {"job_id": job_id, "status": "not_found"},
            "meta": {},
            "warnings": ["Job ID not found."],
        }
    if job["status"] == "pending":
        return {
            "data": {"job_id": job_id, "status": "pending"},
            "meta": {},
            "warnings": [],
        }
    results: list[TaggedResult] = job["result"]
    flagged = _serialise_results(
        results,
        filter_labels=frozenset(
            {ConflictLabel.CONTRADICT, ConflictLabel.PARTIAL_CONFLICT}
        ),
    )
    return {
        "data": {
            "job_id": job_id,
            "status": "done",
            "total_pairs": len(results),
            "flagged_pairs": flagged,
        },
        "meta": {"latency_ms": round(job.get("latency_ms", 0.0), 2)},
        "warnings": [],
    }
