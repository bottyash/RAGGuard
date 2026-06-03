"""Unit tests for ragguard_core ABCs (VectorStoreAdapter, NLIBackend).

Covers:
- Abstract method enforcement (cannot instantiate without implementing all methods)
- NLILabel enum values
- NLIPrediction repr and slot access
- Concrete stub implementations satisfy the ABC contract
- Edge cases: batch of one, empty premise/hypothesis
"""

from __future__ import annotations

import pytest
from ragguard_core.adapters.vector_store import VectorStoreAdapter
from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction

# ---------------------------------------------------------------------------
# Minimal concrete stubs (satisfy ABCs for testing)
# ---------------------------------------------------------------------------


class _StubVectorStore(VectorStoreAdapter):
    """Minimal in-memory stub satisfying VectorStoreAdapter."""

    async def upsert(self, collection, ids, documents, metadatas, embeddings=None):
        return None

    async def query(self, collection, query_texts, n_results=5, where=None):
        return [{"ids": [], "documents": [], "distances": [], "metadatas": []}]

    async def delete(self, collection, ids):
        return None

    async def health(self):
        return True


class _StubNLIBackend(NLIBackend):
    """Minimal stub satisfying NLIBackend — always returns NEUTRAL."""

    async def predict(self, premise, hypothesis):
        return NLIPrediction(
            label=NLILabel.NEUTRAL,
            score=0.5,
            premise=premise,
            hypothesis=hypothesis,
        )

    async def predict_batch(self, pairs):
        return [
            NLIPrediction(
                label=NLILabel.NEUTRAL,
                score=0.5,
                premise=p,
                hypothesis=h,
            )
            for p, h in pairs
        ]

    async def health(self):
        return True


# ---------------------------------------------------------------------------
# VectorStoreAdapter tests
# ---------------------------------------------------------------------------


class TestVectorStoreAdapterABC:
    """Ensure the ABC contract is enforced."""

    def test_cannot_instantiate_abc_directly(self) -> None:
        """VectorStoreAdapter cannot be instantiated without implementing methods."""
        with pytest.raises(TypeError):
            VectorStoreAdapter()  # type: ignore[abstract]

    def test_stub_instantiates(self) -> None:
        """A concrete subclass implementing all methods can be instantiated."""
        store = _StubVectorStore()
        assert isinstance(store, VectorStoreAdapter)

    @pytest.mark.asyncio
    async def test_health_returns_true(self) -> None:
        """health() returns True on a healthy stub."""
        store = _StubVectorStore()
        result = await store.health()
        assert result is True

    @pytest.mark.asyncio
    async def test_query_returns_list(self) -> None:
        """query() returns a list with at least one result dict."""
        store = _StubVectorStore()
        results = await store.query("col", ["test query"])
        assert isinstance(results, list)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_upsert_does_not_raise(self) -> None:
        """upsert() completes without raising."""
        store = _StubVectorStore()
        await store.upsert("col", ["id1"], ["doc"], [{}])

    @pytest.mark.asyncio
    async def test_delete_does_not_raise(self) -> None:
        """delete() completes without raising."""
        store = _StubVectorStore()
        await store.delete("col", ["id1"])


# ---------------------------------------------------------------------------
# NLIBackend tests
# ---------------------------------------------------------------------------


class TestNLIBackendABC:
    """Ensure the NLI ABC contract is enforced."""

    def test_cannot_instantiate_abc_directly(self) -> None:
        """NLIBackend cannot be instantiated without implementing methods."""
        with pytest.raises(TypeError):
            NLIBackend()  # type: ignore[abstract]

    def test_stub_instantiates(self) -> None:
        """A concrete subclass implementing all methods can be instantiated."""
        backend = _StubNLIBackend()
        assert isinstance(backend, NLIBackend)

    @pytest.mark.asyncio
    async def test_predict_returns_prediction(self) -> None:
        """predict() returns an NLIPrediction with correct fields."""
        backend = _StubNLIBackend()
        pred = await backend.predict("The sky is blue.", "The sky is green.")
        assert isinstance(pred, NLIPrediction)
        assert pred.label == NLILabel.NEUTRAL
        assert 0.0 <= pred.score <= 1.0

    @pytest.mark.asyncio
    async def test_predict_batch_returns_list(self) -> None:
        """predict_batch() returns one prediction per pair."""
        backend = _StubNLIBackend()
        pairs = [("premise A", "hyp A"), ("premise B", "hyp B")]
        preds = await backend.predict_batch(pairs)
        assert len(preds) == len(pairs)
        assert all(isinstance(p, NLIPrediction) for p in preds)

    @pytest.mark.asyncio
    async def test_predict_batch_single_pair(self) -> None:
        """predict_batch() handles a batch of exactly one pair."""
        backend = _StubNLIBackend()
        preds = await backend.predict_batch([("only premise", "only hyp")])
        assert len(preds) == 1

    @pytest.mark.asyncio
    async def test_health_returns_true(self) -> None:
        """health() returns True on a ready backend."""
        backend = _StubNLIBackend()
        assert await backend.health() is True


class TestNLILabel:
    """Verify NLILabel enum values."""

    def test_label_values(self) -> None:
        """All three labels have the expected string values."""
        assert NLILabel.ENTAILMENT == "entailment"
        assert NLILabel.NEUTRAL == "neutral"
        assert NLILabel.CONTRADICTION == "contradiction"


class TestNLIPrediction:
    """Verify NLIPrediction data class behaviour."""

    def test_repr_contains_label_and_score(self) -> None:
        """repr() includes label and score."""
        pred = NLIPrediction(NLILabel.ENTAILMENT, 0.9, "p", "h")
        r = repr(pred)
        assert "entailment" in r
        assert "0.9" in r

    def test_fields_accessible(self) -> None:
        """All four fields are accessible as attributes."""
        pred = NLIPrediction(NLILabel.CONTRADICTION, 0.75, "prem", "hyp")
        assert pred.label == NLILabel.CONTRADICTION
        assert pred.score == pytest.approx(0.75)
        assert pred.premise == "prem"
        assert pred.hypothesis == "hyp"

    def test_empty_strings(self) -> None:
        """NLIPrediction accepts empty premise and hypothesis (edge case)."""
        pred = NLIPrediction(NLILabel.NEUTRAL, 0.0, "", "")
        assert pred.premise == ""
        assert pred.hypothesis == ""
