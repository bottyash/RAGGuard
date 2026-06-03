"""Unit tests for ragguard_concord.tagger (ConflictTagger, ConflictLabel).

All tests use a stub NLI backend — no model weights required.

Covers:
- CONTRADICT label assigned for high-confidence contradiction
- PARTIAL_CONFLICT label assigned for moderate contradiction
- NEUTRAL label assigned for low-confidence contradiction
- ENTAIL label assigned for entailment
- Batch mode vs sequential mode produce same results
- Pair pruning propagated from PairBuilder
- Empty chunk list returns empty
- Single chunk returns empty
- metadata pass-through in TaggedResult
- TaggedResult fields correctly populated
- NLI backend ABC cannot be instantiated directly
"""

from __future__ import annotations

import pytest
from ragguard_concord.tagger import ConflictLabel, ConflictTagger
from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction

# ---------------------------------------------------------------------------
# Stub backends
# ---------------------------------------------------------------------------


def _make_stub(label: NLILabel, score: float) -> NLIBackend:
    """Return a stub NLIBackend that always predicts the given label/score."""

    class _Stub(NLIBackend):
        async def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
            return NLIPrediction(
                label=label, score=score, premise=premise, hypothesis=hypothesis
            )

        async def predict_batch(
            self, pairs: list[tuple[str, str]]
        ) -> list[NLIPrediction]:
            return [
                NLIPrediction(label=label, score=score, premise=p, hypothesis=h)
                for p, h in pairs
            ]

        async def health(self) -> bool:
            return True

    return _Stub()


CHUNKS = ["The cat sat on the mat.", "The cat stood on the mat.", "Dogs are mammals."]


# ---------------------------------------------------------------------------
# ConflictLabel assignment
# ---------------------------------------------------------------------------


class TestConflictLabelAssignment:
    @pytest.mark.asyncio
    async def test_high_contradiction_gives_contradict(self) -> None:
        """Score ≥ partial_ceiling → CONTRADICT."""
        tagger = ConflictTagger(
            backend=_make_stub(NLILabel.CONTRADICTION, 0.95),
            contradict_threshold=0.5,
            partial_conflict_ceiling=0.85,
        )
        results = await tagger.tag(CHUNKS[:2])
        assert results[0].label == ConflictLabel.CONTRADICT

    @pytest.mark.asyncio
    async def test_moderate_contradiction_gives_partial_conflict(self) -> None:
        """contradict_threshold ≤ score < partial_ceiling → PARTIAL_CONFLICT."""
        tagger = ConflictTagger(
            backend=_make_stub(NLILabel.CONTRADICTION, 0.65),
            contradict_threshold=0.5,
            partial_conflict_ceiling=0.85,
        )
        results = await tagger.tag(CHUNKS[:2])
        assert results[0].label == ConflictLabel.PARTIAL_CONFLICT

    @pytest.mark.asyncio
    async def test_low_contradiction_gives_neutral(self) -> None:
        """score < contradict_threshold → NEUTRAL even for CONTRADICTION label."""
        tagger = ConflictTagger(
            backend=_make_stub(NLILabel.CONTRADICTION, 0.3),
            contradict_threshold=0.5,
            partial_conflict_ceiling=0.85,
        )
        results = await tagger.tag(CHUNKS[:2])
        assert results[0].label == ConflictLabel.NEUTRAL

    @pytest.mark.asyncio
    async def test_entailment_gives_entail(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.ENTAILMENT, 0.95))
        results = await tagger.tag(CHUNKS[:2])
        assert results[0].label == ConflictLabel.ENTAIL

    @pytest.mark.asyncio
    async def test_neutral_nli_gives_neutral_label(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.8))
        results = await tagger.tag(CHUNKS[:2])
        assert results[0].label == ConflictLabel.NEUTRAL


# ---------------------------------------------------------------------------
# Pair counts
# ---------------------------------------------------------------------------


class TestPairCounts:
    @pytest.mark.asyncio
    async def test_three_chunks_give_three_results(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        results = await tagger.tag(CHUNKS)
        assert len(results) == 3  # C(3,2)

    @pytest.mark.asyncio
    async def test_zero_chunks_returns_empty(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        results = await tagger.tag([])
        assert results == []

    @pytest.mark.asyncio
    async def test_one_chunk_returns_empty(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        results = await tagger.tag(["only chunk"])
        assert results == []

    @pytest.mark.asyncio
    async def test_two_chunks_return_one_result(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        results = await tagger.tag(CHUNKS[:2])
        assert len(results) == 1


# ---------------------------------------------------------------------------
# Batch vs sequential mode
# ---------------------------------------------------------------------------


class TestBatchVsSequential:
    @pytest.mark.asyncio
    async def test_batch_and_sequential_same_labels(self) -> None:
        stub = _make_stub(NLILabel.CONTRADICTION, 0.9)
        tagger = ConflictTagger(backend=stub, partial_conflict_ceiling=0.85)

        batch_results = await tagger.tag(CHUNKS, batch=True)
        seq_results = await tagger.tag(CHUNKS, batch=False)

        assert [r.label for r in batch_results] == [r.label for r in seq_results]

    @pytest.mark.asyncio
    async def test_batch_and_sequential_same_scores(self) -> None:
        stub = _make_stub(NLILabel.NEUTRAL, 0.5)
        tagger = ConflictTagger(backend=stub)

        batch_results = await tagger.tag(CHUNKS, batch=True)
        seq_results = await tagger.tag(CHUNKS, batch=False)

        for b, s in zip(batch_results, seq_results):
            assert b.score == pytest.approx(s.score)


# ---------------------------------------------------------------------------
# TaggedResult fields
# ---------------------------------------------------------------------------


class TestTaggedResultFields:
    @pytest.mark.asyncio
    async def test_chunk_texts_stored(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        results = await tagger.tag(["chunk A", "chunk B"])
        assert results[0].chunk_i == "chunk A"
        assert results[0].chunk_j == "chunk B"

    @pytest.mark.asyncio
    async def test_pair_indices_correct(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        results = await tagger.tag(["a", "b", "c"])
        indices = [(r.pair.i, r.pair.j) for r in results]
        assert indices == [(0, 1), (0, 2), (1, 2)]

    @pytest.mark.asyncio
    async def test_nli_label_stored(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.ENTAILMENT, 0.9))
        results = await tagger.tag(["a", "b"])
        assert results[0].nli_label == NLILabel.ENTAILMENT

    @pytest.mark.asyncio
    async def test_score_stored(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.75))
        results = await tagger.tag(["a", "b"])
        assert results[0].score == pytest.approx(0.75)

    @pytest.mark.asyncio
    async def test_metadata_passthrough(self) -> None:
        tagger = ConflictTagger(backend=_make_stub(NLILabel.NEUTRAL, 0.5))
        meta = [{"source": "A"}, {"source": "B"}]
        results = await tagger.tag(["a", "b"], metadatas=meta)
        assert results[0].metadata_i == {"source": "A"}
        assert results[0].metadata_j == {"source": "B"}


# ---------------------------------------------------------------------------
# Pruning integration
# ---------------------------------------------------------------------------


class TestPruningIntegration:
    @pytest.mark.asyncio
    async def test_pruned_pairs_not_in_results(self) -> None:
        """Orthogonal embeddings → all pairs pruned → empty results."""
        tagger = ConflictTagger(
            backend=_make_stub(NLILabel.CONTRADICTION, 0.95),
            sim_threshold=0.9,
        )
        embeddings = [[1.0, 0.0], [0.0, 1.0]]  # orthogonal → sim=0
        results = await tagger.tag(["a", "b"], embeddings=embeddings)
        assert results == []

    @pytest.mark.asyncio
    async def test_no_pruning_all_pairs_kept(self) -> None:
        """No embeddings → no pruning → all C(3,2)=3 pairs evaluated."""
        tagger = ConflictTagger(
            backend=_make_stub(NLILabel.NEUTRAL, 0.5),
            sim_threshold=0.3,
        )
        results = await tagger.tag(["a", "b", "c"])
        assert len(results) == 3


# ---------------------------------------------------------------------------
# ConflictLabel enum
# ---------------------------------------------------------------------------


class TestConflictLabel:
    def test_all_labels_present(self) -> None:
        labels = {c.value for c in ConflictLabel}
        assert labels == {"ENTAIL", "NEUTRAL", "CONTRADICT", "PARTIAL_CONFLICT"}
