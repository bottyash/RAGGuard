"""RAGGuard pipeline — full orchestration: Chronos → Concord → LLM → Verify.

The :class:`RAGGuardPipeline` composes the three safety engines into a
single deterministic pipeline:

Pipeline Flow
-------------
::

    User Query
        │
        ▼
    [Chronos] Retrieve + temporal re-rank chunks
        │
        ▼
    [Concord] Detect contradictions between top-K chunks
        │
        ▼
    [LLM] Generate answer with conflict-aware prompt
        │
        ▼
    [Verify] Extract + verify citations in the answer
        │
        ▼
    PipelineResult  (answer + metadata)

Conflict-Aware Prompting
------------------------
When Concord detects contradictions, the system prompt includes a
structured ``[CONFLICT DETECTED]`` block for each flagged pair::

    [CONFLICT DETECTED]

    Chunk A:
    <text of chunk i>

    Chunk B:
    <text of chunk j>

    Confidence: 0.92

    The model must reason over conflicts.  Never silently remove conflicts.

Design Constraints
------------------
* The pipeline is **stateless** — each call is independent.
* All engine instances are injected at construction (dependency inversion).
* When no LLM client is configured the pipeline uses a ``NullLLM`` stub
  that echoes the context.  This allows full integration-test coverage
  without live API keys.
* ``PipelineConfig`` is a frozen Pydantic model for runtime overrides.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field
from ragguard_chronos.scorer import DecayConfig, DecayScorer, RankedChunk
from ragguard_concord.tagger import (
    ConflictLabel,
    ConflictTagger,
    TaggedResult,
)
from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction
from ragguard_core.config import Settings
from ragguard_verify.extractor import CitationExtractor
from ragguard_verify.flagger import HallucinationFlagger, VerifyResult
from ragguard_verify.web import WebVerifier

logger = logging.getLogger("ragguard.pipeline")


# ---------------------------------------------------------------------------
# Runtime configuration (overridable per-request)
# ---------------------------------------------------------------------------


class PipelineConfig(BaseModel):
    """Per-request pipeline configuration overrides.

    All fields are optional — omitted values fall back to pipeline defaults.

    Attributes
    ----------
    alpha:
        Chronos semantic weight.
    beta:
        Chronos temporal weight.
    halflife_days:
        Chronos half-life in days.
    top_k:
        Maximum chunks passed to Concord and the LLM.
    sim_threshold:
        Concord cosine-similarity pruning threshold.
    contradict_threshold:
        Concord NLI contradiction confidence threshold.
    max_web_fetches:
        Verify web budget.  0 = disabled.
    partial_threshold:
        Verify corpus partial-match threshold.
    llm_model:
        Mistral model identifier for generation.
    llm_temperature:
        Sampling temperature for the LLM.
    max_tokens:
        Maximum tokens for the LLM response.
    """

    alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    beta: float = Field(default=0.3, ge=0.0, le=1.0)
    halflife_days: float = Field(default=365.0, gt=0.0)
    top_k: int = Field(default=5, ge=1, le=50)
    sim_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    contradict_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    max_web_fetches: int = Field(default=0, ge=0, le=20)
    partial_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    llm_model: str = Field(default="mistral-small-latest")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Null LLM stub (used when no API key is configured)
# ---------------------------------------------------------------------------


class _NullLLM:
    """Stub LLM that echoes the context as the answer.

    Enables pipeline integration tests without live API credentials.
    """

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        model: str = "mistral-small-latest",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Return a stub answer based on the user message."""
        return (
            f"[NullLLM] Answer for: {user_message[:100]}"
            f"\n\nContext provided with {system_prompt.count('Chunk')}"
            " chunk(s)."
        )


# ---------------------------------------------------------------------------
# NLI stub (used when no model backend is configured)
# ---------------------------------------------------------------------------


class _StubNLIBackend(NLIBackend):
    """Always returns NEUTRAL — used when no real NLI backend is available."""

    async def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        return NLIPrediction(
            label=NLILabel.NEUTRAL,
            score=0.5,
            premise=premise,
            hypothesis=hypothesis,
        )

    async def predict_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[NLIPrediction]:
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
        return True


# ---------------------------------------------------------------------------
# Pipeline result
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """Full pipeline output.

    Attributes
    ----------
    query:
        Original user query.
    answer:
        LLM-generated answer.
    ranked_chunks:
        Chunks after Chronos temporal re-ranking (top-K).
    conflict_pairs:
        Concord-detected conflict pairs (CONTRADICT or PARTIAL_CONFLICT).
    verify_results:
        Verify results for citations found in the answer.
    conflicts_injected:
        Number of conflict annotations injected into the LLM prompt.
    latency_ms:
        Total pipeline latency in milliseconds.
    stage_latency_ms:
        Per-stage latency breakdown.
    warnings:
        Non-fatal warnings emitted during the run.
    config:
        Pipeline config used for this run.
    """

    query: str
    answer: str
    ranked_chunks: list[RankedChunk]
    conflict_pairs: list[TaggedResult]
    verify_results: list[VerifyResult]
    conflicts_injected: int
    latency_ms: float
    stage_latency_ms: dict[str, float]
    warnings: list[str]
    config: PipelineConfig


# ---------------------------------------------------------------------------
# Conflict-aware prompt builder
# ---------------------------------------------------------------------------


def build_conflict_prompt(
    query: str,
    chunks: list[RankedChunk],
    conflicts: list[TaggedResult],
) -> tuple[str, str]:
    """Build system + user messages with optional conflict annotations.

    Parameters
    ----------
    query:
        The user query.
    chunks:
        Ranked chunks to include as context.
    conflicts:
        Concord-detected conflict pairs.

    Returns
    -------
    tuple[str, str]
        ``(system_prompt, user_message)`` ready for the LLM.
    """
    # Build context section
    context_lines: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        context_lines.append(f"Chunk {idx}:\n{chunk.document}")

    context = "\n\n".join(context_lines)

    # Build conflict section
    conflict_lines: list[str] = []
    for cr in conflicts:
        if cr.label in {ConflictLabel.CONTRADICT, ConflictLabel.PARTIAL_CONFLICT}:
            conflict_lines.append(
                "[CONFLICT DETECTED]\n\n"
                f"Chunk A:\n{cr.chunk_i}\n\n"
                f"Chunk B:\n{cr.chunk_j}\n\n"
                f"Confidence: {cr.score:.2f}"
            )

    conflict_block = "\n\n---\n\n".join(conflict_lines)

    system_parts = [
        "You are RAGGuard, a careful and accurate AI assistant.",
        "",
        "Use ONLY the provided context to answer the question.",
        "Do not fabricate information.",
        "",
        "Context:",
        context,
    ]

    if conflict_block:
        system_parts += [
            "",
            "The following conflicts were detected in the retrieved sources.",
            "You MUST reason over these conflicts explicitly in your answer.",
            "Never silently remove or ignore conflicts.",
            "",
            conflict_block,
        ]

    system_prompt = "\n".join(system_parts)
    user_message = query

    return system_prompt, user_message


# ---------------------------------------------------------------------------
# RAGGuardPipeline
# ---------------------------------------------------------------------------


class RAGGuardPipeline:
    """Orchestrate Chronos → Concord → LLM → Verify.

    Parameters
    ----------
    nli_backend:
        NLI backend for Concord.  Defaults to :class:`_StubNLIBackend`.
    llm_client:
        Any object with an async ``generate(system_prompt, user_message,
        model, temperature, max_tokens) -> str`` method.
        Defaults to :class:`_NullLLM`.
    settings:
        Runtime settings.  Constructed from env when omitted.
    default_config:
        Default :class:`PipelineConfig` applied to all runs.

    Examples
    --------
    >>> pipeline = RAGGuardPipeline()
    >>> result = await pipeline.run(
    ...     query="What is RAG?",
    ...     chunks=retrieved_chunks,
    ... )
    """

    def __init__(
        self,
        nli_backend: NLIBackend | None = None,
        llm_client: Any | None = None,
        settings: Settings | None = None,
        default_config: PipelineConfig | None = None,
    ) -> None:
        """Initialise the pipeline with injectable dependencies."""
        self._settings = settings or Settings()
        self._nli = nli_backend or _StubNLIBackend()
        self._llm = llm_client or _NullLLM()
        self._default_config = default_config or PipelineConfig()
        logger.info(
            "RAGGuardPipeline initialised llm=%s nli=%s",
            type(self._llm).__name__,
            type(self._nli).__name__,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        config: PipelineConfig | None = None,
    ) -> PipelineResult:
        """Execute the full RAGGuard pipeline.

        Parameters
        ----------
        query:
            User question.
        chunks:
            Retrieved chunks, each a dict with at least ``"id"``,
            ``"document"``, ``"metadata"``, and ``"distance"`` keys.
        config:
            Optional per-request :class:`PipelineConfig`.  Merged with
            ``self._default_config`` (request values take precedence).

        Returns
        -------
        PipelineResult
            Full pipeline output including answer and safety metadata.
        """
        cfg = config or self._default_config
        t_total = time.perf_counter()
        stage_ms: dict[str, float] = {}
        warnings: list[str] = []

        # ----------------------------------------------------------
        # Stage 1 — Chronos: temporal re-rank
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        ranked = self._chronos_rank(chunks, cfg)
        top_chunks = ranked[: cfg.top_k]
        stage_ms["chronos"] = (time.perf_counter() - t0) * 1000
        logger.info(
            "chronos ranked=%d top_k=%d",
            len(ranked),
            len(top_chunks),
        )

        if not top_chunks:
            warnings.append("No chunks available after Chronos ranking.")

        # ----------------------------------------------------------
        # Stage 2 — Concord: contradiction detection
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        conflict_pairs = await self._concord_detect(top_chunks, cfg)
        stage_ms["concord"] = (time.perf_counter() - t0) * 1000
        flagged = [
            r
            for r in conflict_pairs
            if r.label in {ConflictLabel.CONTRADICT, ConflictLabel.PARTIAL_CONFLICT}
        ]
        logger.info(
            "concord pairs=%d flagged=%d", len(conflict_pairs), len(flagged)
        )

        # ----------------------------------------------------------
        # Stage 3 — LLM: conflict-aware generation
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        system_prompt, user_message = build_conflict_prompt(
            query, top_chunks, flagged
        )
        answer = await self._llm.generate(
            system_prompt=system_prompt,
            user_message=user_message,
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.max_tokens,
        )
        stage_ms["llm"] = (time.perf_counter() - t0) * 1000
        logger.info(
            "llm generated answer_len=%d model=%s", len(answer), cfg.llm_model
        )

        # ----------------------------------------------------------
        # Stage 4 — Verify: citation verification
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        verify_results = await self._verify_citations(answer, top_chunks, cfg)
        stage_ms["verify"] = (time.perf_counter() - t0) * 1000
        logger.info(
            "verify citations=%d", len(verify_results)
        )

        total_ms = (time.perf_counter() - t_total) * 1000
        logger.info(
            "pipeline complete latency_ms=%.1f conflicts=%d", total_ms, len(flagged)
        )

        return PipelineResult(
            query=query,
            answer=answer,
            ranked_chunks=top_chunks,
            conflict_pairs=conflict_pairs,
            verify_results=verify_results,
            conflicts_injected=len(flagged),
            latency_ms=total_ms,
            stage_latency_ms={k: round(v, 2) for k, v in stage_ms.items()},
            warnings=warnings,
            config=cfg,
        )

    # ------------------------------------------------------------------
    # Private stage implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _chronos_rank(
        chunks: list[dict[str, Any]], cfg: PipelineConfig
    ) -> list[RankedChunk]:
        """Run Chronos temporal re-ranking on raw chunk dicts."""
        decay_cfg = DecayConfig(
            alpha=cfg.alpha,
            beta=cfg.beta,
            halflife_days=cfg.halflife_days,
        )
        scorer = DecayScorer(decay_cfg)
        ids = [c.get("id", f"chunk-{i}") for i, c in enumerate(chunks)]
        documents = [c.get("document", "") for c in chunks]
        metadatas = [c.get("metadata", {}) for c in chunks]
        distances = [float(c.get("distance", 0.5)) for c in chunks]
        return scorer.rank(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            distances=distances,
        )

    async def _concord_detect(
        self,
        chunks: list[RankedChunk],
        cfg: PipelineConfig,
    ) -> list[TaggedResult]:
        """Run Concord contradiction detection on ranked chunks."""
        if len(chunks) < 2:
            return []
        tagger = ConflictTagger(
            backend=self._nli,
            sim_threshold=cfg.sim_threshold,
            contradict_threshold=cfg.contradict_threshold,
        )
        texts = [c.document for c in chunks]
        metadatas = [c.metadata for c in chunks]
        return await tagger.tag(chunks=texts, metadatas=metadatas, batch=True)

    async def _verify_citations(
        self,
        answer: str,
        chunks: list[RankedChunk],
        cfg: PipelineConfig,
    ) -> list[VerifyResult]:
        """Run Verify citation extraction and flagging on the LLM answer."""
        from ragguard_verify.corpus import CorpusVerifier

        extractor = CitationExtractor()
        citations = extractor.extract(answer)
        if not citations:
            return []

        web_verifier: WebVerifier | None = None
        if cfg.max_web_fetches > 0:
            web_verifier = WebVerifier(max_fetches=cfg.max_web_fetches)

        corpus_entries = [
            {"key": f"[{i+1}]", "title": c.document}
            for i, c in enumerate(chunks)
        ]
        corpus_verifier = CorpusVerifier(
            entries=corpus_entries,
            fuzzy_threshold=cfg.partial_threshold,
        )

        flagger = HallucinationFlagger(
            corpus_verifier=corpus_verifier,
            web_verifier=web_verifier,
            partial_threshold=cfg.partial_threshold,
        )
        return await flagger.flag_batch(citations)
