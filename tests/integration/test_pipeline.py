"""Integration tests for the RAGGuard pipeline orchestrator.

Exercises the full Chronos → Concord → LLM → Verify flow with
injectable stub backends — no live services required.

Covers:
- Pipeline runs end-to-end and returns PipelineResult
- PipelineResult fields populated correctly
- Chronos ranking reduces to top_k
- Concord detects stub contradictions (NEUTRAL from stub)
- LLM answer produced by NullLLM
- Verify citations extracted from answer (if any present)
- Conflict-aware prompt includes [CONFLICT DETECTED] block
- Zero-chunk input handled gracefully
- Single-chunk input (no Concord pairs)
- PipelineConfig overrides respected
- Stage latency keys present
- Warnings emitted for empty context
- build_conflict_prompt produces correct structure
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from ragguard.pipeline import (
    PipelineConfig,
    PipelineResult,
    RAGGuardPipeline,
    _NullLLM,
    _StubNLIBackend,
    build_conflict_prompt,
)
from ragguard_chronos.scorer import RankedChunk
from ragguard_concord.pairs import ChunkPair
from ragguard_concord.tagger import ConflictLabel, TaggedResult
from ragguard_core.backends.nli import NLILabel, NLIPrediction

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chunk(
    doc: str,
    chunk_id: str = "c1",
    days_old: int = 30,
    distance: float = 0.1,
) -> dict[str, Any]:
    """Build a minimal chunk dict for pipeline input."""
    pub = datetime.now(UTC).replace(
        day=max(1, datetime.now(UTC).day - days_old)
    )
    return {
        "id": chunk_id,
        "document": doc,
        "metadata": {"published_at": pub.isoformat()},
        "distance": distance,
    }


CHUNKS_3 = [
    _chunk("The Earth orbits the Sun.", chunk_id="c1", distance=0.1),
    _chunk("The Sun orbits the Earth.", chunk_id="c2", distance=0.2),
    _chunk("Dogs are mammals.", chunk_id="c3", distance=0.3),
]


# ---------------------------------------------------------------------------
# RAGGuardPipeline — full run
# ---------------------------------------------------------------------------


class TestPipelineRun:
    @pytest.mark.asyncio
    async def test_returns_pipeline_result(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(
            query="What orbits what?", chunks=CHUNKS_3
        )
        assert isinstance(result, PipelineResult)

    @pytest.mark.asyncio
    async def test_query_preserved(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Test query", chunks=CHUNKS_3)
        assert result.query == "Test query"

    @pytest.mark.asyncio
    async def test_answer_non_empty(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Test query", chunks=CHUNKS_3)
        assert len(result.answer) > 0

    @pytest.mark.asyncio
    async def test_top_k_respected(self) -> None:
        cfg = PipelineConfig(top_k=2)
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(
            query="Test query", chunks=CHUNKS_3, config=cfg
        )
        assert len(result.ranked_chunks) <= 2

    @pytest.mark.asyncio
    async def test_stage_latency_keys_present(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert set(result.stage_latency_ms.keys()) == {
            "chronos", "concord", "llm", "verify"
        }

    @pytest.mark.asyncio
    async def test_total_latency_positive(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert result.latency_ms > 0.0

    @pytest.mark.asyncio
    async def test_config_stored_in_result(self) -> None:
        cfg = PipelineConfig(top_k=3, llm_model="test-model")
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=CHUNKS_3, config=cfg)
        assert result.config.top_k == 3
        assert result.config.llm_model == "test-model"


class TestPipelineEdgeCases:
    @pytest.mark.asyncio
    async def test_zero_chunks_produces_warning(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=[])
        assert len(result.warnings) > 0
        assert result.ranked_chunks == []

    @pytest.mark.asyncio
    async def test_zero_chunks_answer_still_returned(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=[])
        assert isinstance(result.answer, str)

    @pytest.mark.asyncio
    async def test_single_chunk_no_concord_pairs(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(
            query="Q", chunks=[_chunk("Only chunk", chunk_id="c1")]
        )
        assert result.conflict_pairs == []

    @pytest.mark.asyncio
    async def test_stub_nli_gives_neutral_conflicts(self) -> None:
        """Stub NLI always returns NEUTRAL — zero flagged pairs."""
        pipeline = RAGGuardPipeline(nli_backend=_StubNLIBackend())
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        flagged = [
            r
            for r in result.conflict_pairs
            if r.label in {ConflictLabel.CONTRADICT, ConflictLabel.PARTIAL_CONFLICT}
        ]
        assert flagged == []

    @pytest.mark.asyncio
    async def test_conflicts_injected_zero_with_stub(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert result.conflicts_injected == 0


class TestConflictDetection:
    @pytest.mark.asyncio
    async def test_high_contradiction_nli_detected(self) -> None:
        """Custom NLI that always says CONTRADICTION at high confidence."""

        class _AlwaysContradict(_StubNLIBackend):
            async def predict(
                self, premise: str, hypothesis: str
            ) -> NLIPrediction:
                return NLIPrediction(
                    label=NLILabel.CONTRADICTION,
                    score=0.95,
                    premise=premise,
                    hypothesis=hypothesis,
                )

            async def predict_batch(
                self, pairs: list[tuple[str, str]]
            ) -> list[NLIPrediction]:
                return [
                    NLIPrediction(
                        label=NLILabel.CONTRADICTION,
                        score=0.95,
                        premise=p,
                        hypothesis=h,
                    )
                    for p, h in pairs
                ]

        pipeline = RAGGuardPipeline(nli_backend=_AlwaysContradict())
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert result.conflicts_injected > 0

    @pytest.mark.asyncio
    async def test_contradictions_in_conflict_pairs(self) -> None:
        class _AlwaysContradict(_StubNLIBackend):
            async def predict(
                self, premise: str, hypothesis: str
            ) -> NLIPrediction:
                return NLIPrediction(
                    label=NLILabel.CONTRADICTION,
                    score=0.95,
                    premise=premise,
                    hypothesis=hypothesis,
                )

            async def predict_batch(
                self, pairs: list[tuple[str, str]]
            ) -> list[NLIPrediction]:
                return [
                    NLIPrediction(
                        label=NLILabel.CONTRADICTION,
                        score=0.95,
                        premise=p,
                        hypothesis=h,
                    )
                    for p, h in pairs
                ]

        pipeline = RAGGuardPipeline(nli_backend=_AlwaysContradict())
        cfg = PipelineConfig(top_k=2)
        result = await pipeline.run(query="Q", chunks=CHUNKS_3, config=cfg)
        labels = {r.label for r in result.conflict_pairs}
        assert ConflictLabel.CONTRADICT in labels


class TestVerifyIntegration:
    @pytest.mark.asyncio
    async def test_answer_with_url_triggers_verify(self) -> None:
        """LLM stub answer containing a URL should produce verify results."""

        class _URLLLMStub(_NullLLM):
            async def generate(self, **kwargs: object) -> str:
                return "See https://example.com for more info. [1]"

        pipeline = RAGGuardPipeline(llm_client=_URLLLMStub())
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert len(result.verify_results) > 0

    @pytest.mark.asyncio
    async def test_plain_answer_no_verify_results(self) -> None:
        """Answer without citations → empty verify_results."""

        class _PlainLLMStub(_NullLLM):
            async def generate(self, **kwargs: object) -> str:
                return "The Earth orbits the Sun."

        pipeline = RAGGuardPipeline(llm_client=_PlainLLMStub())
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert result.verify_results == []


class TestChronosIntegration:
    @pytest.mark.asyncio
    async def test_chronos_returns_ranked_chunks(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        assert len(result.ranked_chunks) == 3  # top_k default=5 ≥ 3

    @pytest.mark.asyncio
    async def test_ranked_chunks_have_scores(self) -> None:
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=CHUNKS_3)
        for rc in result.ranked_chunks:
            assert hasattr(rc, "final_score")
            assert rc.final_score >= 0.0

    @pytest.mark.asyncio
    async def test_evergreen_chunks_when_flagged_in_metadata(self) -> None:
        """Chunks with metadata evergreen=True should be marked evergreen."""
        chunks = [
            {
                "id": "e1",
                "document": "Evergreen content",
                "metadata": {"evergreen": True},
                "distance": 0.1,
            }
        ]
        pipeline = RAGGuardPipeline()
        result = await pipeline.run(query="Q", chunks=chunks)
        assert result.ranked_chunks[0].evergreen is True



# ---------------------------------------------------------------------------
# Conflict-aware prompt builder
# ---------------------------------------------------------------------------


class TestBuildConflictPrompt:
    def test_no_conflicts_no_conflict_block(self) -> None:
        chunks = [
            RankedChunk(
                id="c1",
                document="The Earth orbits the Sun.",
                metadata={},
                final_score=0.9,
                semantic_score=0.9,
                recency_score=0.9,
                days_old=10,
                evergreen=False,
            )
        ]
        system, user = build_conflict_prompt("Query", chunks, [])
        assert "[CONFLICT DETECTED]" not in system
        assert user == "Query"

    def test_conflict_injects_block(self) -> None:
        chunks = [
            RankedChunk(
                id="c1",
                document="A says X.",
                metadata={},
                final_score=0.9,
                semantic_score=0.9,
                recency_score=0.9,
                days_old=5,
                evergreen=False,
            ),
            RankedChunk(
                id="c2",
                document="B says not X.",
                metadata={},
                final_score=0.8,
                semantic_score=0.8,
                recency_score=0.8,
                days_old=5,
                evergreen=False,
            ),
        ]
        conflict = TaggedResult(
            pair=ChunkPair(i=0, j=1),
            chunk_i="A says X.",
            chunk_j="B says not X.",
            label=ConflictLabel.CONTRADICT,
            nli_label=NLILabel.CONTRADICTION,
            score=0.92,
        )
        system, user = build_conflict_prompt("Q?", chunks, [conflict])
        assert "[CONFLICT DETECTED]" in system
        assert "Chunk A:" in system
        assert "Chunk B:" in system
        assert "Confidence:" in system
        assert "A says X." in system
        assert "B says not X." in system

    def test_prompt_contains_chunks_context(self) -> None:
        chunks = [
            RankedChunk(
                id="c1",
                document="Important fact about dogs.",
                metadata={},
                final_score=0.9,
                semantic_score=0.9,
                recency_score=0.9,
                days_old=1,
                evergreen=False,
            )
        ]
        system, _ = build_conflict_prompt("What about dogs?", chunks, [])
        assert "Important fact about dogs." in system
        assert "Chunk 1:" in system

    def test_partial_conflict_also_injected(self) -> None:
        chunks = [
            RankedChunk(
                id="c1", document="A", metadata={}, final_score=0.9,
                semantic_score=0.9, recency_score=0.9, days_old=1, evergreen=False,
            )
        ]
        partial = TaggedResult(
            pair=ChunkPair(i=0, j=1),
            chunk_i="A",
            chunk_j="B",
            label=ConflictLabel.PARTIAL_CONFLICT,
            nli_label=NLILabel.CONTRADICTION,
            score=0.6,
        )
        system, _ = build_conflict_prompt("Q", chunks, [partial])
        assert "[CONFLICT DETECTED]" in system

    def test_neutral_conflict_not_injected(self) -> None:
        chunks = [
            RankedChunk(
                id="c1", document="A", metadata={}, final_score=0.9,
                semantic_score=0.9, recency_score=0.9, days_old=1, evergreen=False,
            )
        ]
        neutral = TaggedResult(
            pair=ChunkPair(i=0, j=1),
            chunk_i="A",
            chunk_j="B",
            label=ConflictLabel.NEUTRAL,
            nli_label=NLILabel.NEUTRAL,
            score=0.3,
        )
        system, _ = build_conflict_prompt("Q", chunks, [neutral])
        assert "[CONFLICT DETECTED]" not in system


# ---------------------------------------------------------------------------
# NullLLM
# ---------------------------------------------------------------------------


class TestNullLLM:
    @pytest.mark.asyncio
    async def test_generates_non_empty_answer(self) -> None:
        llm = _NullLLM()
        answer = await llm.generate(
            system_prompt="Context: some chunks",
            user_message="What is X?",
        )
        assert len(answer) > 0

    @pytest.mark.asyncio
    async def test_answer_contains_query(self) -> None:
        llm = _NullLLM()
        answer = await llm.generate(
            system_prompt="",
            user_message="unique-query-string",
        )
        assert "unique-query-string" in answer
