"""/verify router — Verify citation verification endpoint.

POST /verify
------------
Accepts generated text (and optional corpus entries), extracts citations,
verifies each one, and returns labelled results in the standard RAGGuard
envelope::

    {
        "data": {
            "text_length": int,
            "citations_found": int,
            "results": [
                {
                    "raw": str,
                    "style": str,
                    "label": "VERIFIED" | "HALLUCINATED" | "UNVERIFIED" | "PARTIAL",
                    "confidence": float,
                    "suggestion": str | null,
                    "corpus_found": bool | null,
                    "web_reachable": bool | null
                },
                ...
            ]
        },
        "meta": {
            "styles_detected": list[str],
            "web_fetches_used": int,
            "budget_remaining": int,
            "latency_ms": float
        },
        "warnings": []
    }
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from ragguard_verify.corpus import CorpusVerifier
from ragguard_verify.extractor import CitationExtractor
from ragguard_verify.flagger import HallucinationFlagger
from ragguard_verify.web import WebVerifier

logger = logging.getLogger("ragguard.verify.router")

router = APIRouter(prefix="/verify", tags=["verify"])

# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------


class VerifyRequest(BaseModel):
    """Body for POST /verify.

    Attributes
    ----------
    text:
        The generated text containing citations to verify.
    corpus:
        Optional list of corpus entry dicts.  Each must have a ``"key"``
        field (normalised citation key) and optionally a ``"title"``.
    max_web_fetches:
        Maximum web fetch budget.  Default ``5``.  Set to ``0`` to
        disable web verification entirely.
    web_timeout:
        Per-request HTTP timeout in seconds.  Default ``5.0``.
    partial_threshold:
        Minimum corpus confidence for VERIFIED vs PARTIAL.  Default ``0.8``.
    styles:
        Limit extraction to specific styles.  ``null`` = all styles.
    """

    text: str = Field(..., min_length=1, description="Generated text to verify")
    corpus: list[dict[str, Any]] | None = Field(
        default=None, description="Optional corpus entries"
    )
    max_web_fetches: int = Field(default=5, ge=0, le=50)
    web_timeout: float = Field(default=5.0, gt=0.0, le=30.0)
    partial_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    styles: list[str] | None = Field(
        default=None, description="Citation styles to extract"
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post(
    "",
    summary="Extract and verify citations in generated text",
    response_description="Standard envelope with labelled citations",
    status_code=status.HTTP_200_OK,
)
async def verify(body: VerifyRequest) -> dict[str, Any]:
    """Extract and verify citations in generated text.

    Parameters
    ----------
    body:
        :class:`VerifyRequest` JSON body.

    Returns
    -------
    dict[str, Any]
        Standard ``{data, meta, warnings}`` envelope.
    """
    t0 = time.perf_counter()
    warnings: list[str] = []

    # Extractor
    extractor = CitationExtractor()
    citations = extractor.extract(body.text)

    # Style filter
    if body.styles:
        style_set = set(body.styles)
        citations = [c for c in citations if c.style.value in style_set]

    if not citations:
        warnings.append("No citations found in the provided text.")

    # Corpus verifier
    corpus_verifier: CorpusVerifier | None = None
    if body.corpus:
        corpus_verifier = CorpusVerifier(entries=body.corpus)

    # Web verifier
    web_verifier: WebVerifier | None = None
    if body.max_web_fetches > 0:
        web_verifier = WebVerifier(
            max_fetches=body.max_web_fetches,
            timeout_seconds=body.web_timeout,
        )

    # Flagger
    flagger = HallucinationFlagger(
        corpus_verifier=corpus_verifier,
        web_verifier=web_verifier,
        partial_threshold=body.partial_threshold,
    )

    results = await flagger.flag_batch(citations)

    # Serialise
    styles_seen: set[str] = set()
    results_out: list[dict[str, Any]] = []
    for r in results:
        styles_seen.add(r.citation.style.value)
        results_out.append(
            {
                "raw": r.citation.raw,
                "style": r.citation.style.value,
                "label": r.label.value,
                "confidence": round(r.confidence, 6),
                "suggestion": r.suggestion,
                "corpus_found": (
                    r.corpus_match.found if r.corpus_match is not None else None
                ),
                "web_reachable": (
                    r.web_match.reachable if r.web_match is not None else None
                ),
            }
        )

    web_fetches_used = web_verifier.fetches_used if web_verifier else 0
    web_budget_remaining = web_verifier.budget_remaining if web_verifier else 0

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "verify citations=%d latency_ms=%.1f", len(results), latency_ms
    )

    return {
        "data": {
            "text_length": len(body.text),
            "citations_found": len(results),
            "results": results_out,
        },
        "meta": {
            "styles_detected": sorted(styles_seen),
            "web_fetches_used": web_fetches_used,
            "budget_remaining": web_budget_remaining,
            "latency_ms": round(latency_ms, 2),
        },
        "warnings": warnings,
    }
