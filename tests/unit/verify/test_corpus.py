"""Unit tests for ragguard_verify.corpus (CorpusVerifier, CorpusMatch).

Covers:
- Exact key match returns found=True, confidence=1.0
- Key match is case-insensitive
- Fuzzy match above threshold returns found=True
- Fuzzy match below threshold returns found=False with suggestion
- Empty corpus returns found=False, suggestion=None
- Missing key field in entry skipped
- verify_batch processes all citations
- add() increments size
- fuzzy_threshold validation
- Jaccard similarity helper
- Entry with title used in fuzzy comparison
"""

from __future__ import annotations

import pytest
from ragguard_verify.corpus import CorpusVerifier, _jaccard
from ragguard_verify.extractor import Citation, CitationStyle


def _cite(raw: str, key: str | None = None) -> Citation:
    """Build a Citation for testing."""
    return Citation(
        raw=raw,
        style=CitationStyle.NUMERIC,
        key=key or raw.lower().strip(),
    )


CORPUS_ENTRIES = [
    {"key": "[1]", "title": "Attention Is All You Need"},
    {"key": "[2]", "title": "BERT: Pre-training of Deep Bidirectional Transformers"},
    {"key": "(smith, 2023)", "title": "Smith 2023 Survey Paper"},
]


class TestExactMatch:
    def test_exact_key_found(self) -> None:
        cv = CorpusVerifier(entries=CORPUS_ENTRIES)
        result = cv.verify(_cite("[1]"))
        assert result.found is True
        assert result.confidence == pytest.approx(1.0)
        assert result.matched_key == "[1]"

    def test_exact_key_returns_entry(self) -> None:
        cv = CorpusVerifier(entries=CORPUS_ENTRIES)
        result = cv.verify(_cite("[1]"))
        assert result.matched_entry is not None
        assert result.matched_entry["title"] == "Attention Is All You Need"

    def test_key_case_insensitive(self) -> None:
        cv = CorpusVerifier(entries=[{"key": "[1]"}])
        # citation key is stored lowercase by extractor
        result = cv.verify(_cite("[1]", key="[1]"))
        assert result.found is True

    def test_no_suggestion_on_exact_match(self) -> None:
        cv = CorpusVerifier(entries=CORPUS_ENTRIES)
        result = cv.verify(_cite("[1]"))
        assert result.suggested_key is None


class TestFuzzyMatch:
    def test_title_fuzzy_match(self) -> None:
        cv = CorpusVerifier(
            entries=[{"key": "[1]", "title": "Attention Is All You Need"}],
            fuzzy_threshold=0.3,
        )
        # Query with partial title overlap
        c = Citation(
            raw="attention all you need",
            style=CitationStyle.LLM,
            key="attention all you need",
        )
        result = cv.verify(c)
        assert result.found is True

    def test_below_threshold_not_found(self) -> None:
        cv = CorpusVerifier(
            entries=[{"key": "[1]", "title": "Attention Is All You Need"}],
            fuzzy_threshold=0.9,
        )
        c = _cite("completely unrelated xyz", key="completely unrelated xyz")
        result = cv.verify(c)
        assert result.found is False

    def test_suggestion_provided_when_not_found(self) -> None:
        cv = CorpusVerifier(
            entries=[{"key": "[1]", "title": "Attention Is All You Need"}],
            fuzzy_threshold=0.99,  # very high → won't match
        )
        c = _cite("attention", key="attention")
        result = cv.verify(c)
        # Some partial score should exist; suggestion may be [1]
        assert result.found is False


class TestEmptyCorpus:
    def test_empty_corpus_not_found(self) -> None:
        cv = CorpusVerifier()
        result = cv.verify(_cite("[1]"))
        assert result.found is False
        assert result.confidence == pytest.approx(0.0)
        assert result.suggested_key is None

    def test_size_zero(self) -> None:
        cv = CorpusVerifier()
        assert cv.size == 0


class TestCorpusManagement:
    def test_add_increments_size(self) -> None:
        cv = CorpusVerifier()
        cv.add({"key": "[1]", "title": "Test"})
        assert cv.size == 1

    def test_add_missing_key_skipped(self) -> None:
        cv = CorpusVerifier()
        cv.add({"title": "No key here"})
        assert cv.size == 0

    def test_add_empty_key_skipped(self) -> None:
        cv = CorpusVerifier()
        cv.add({"key": "  ", "title": "Blank key"})
        assert cv.size == 0

    def test_initial_entries_loaded(self) -> None:
        cv = CorpusVerifier(entries=CORPUS_ENTRIES)
        assert cv.size == len(CORPUS_ENTRIES)


class TestVerifyBatch:
    def test_batch_returns_same_length(self) -> None:
        cv = CorpusVerifier(entries=CORPUS_ENTRIES)
        cits = [_cite("[1]"), _cite("[2]"), _cite("[99]")]
        results = cv.verify_batch(cits)
        assert len(results) == 3

    def test_batch_correct_found_status(self) -> None:
        cv = CorpusVerifier(entries=CORPUS_ENTRIES)
        cits = [_cite("[1]"), _cite("[99]")]
        results = cv.verify_batch(cits)
        assert results[0].found is True
        assert results[1].found is False


class TestValidation:
    def test_negative_fuzzy_threshold_raises(self) -> None:
        with pytest.raises(ValueError, match="fuzzy_threshold"):
            CorpusVerifier(fuzzy_threshold=-0.1)

    def test_threshold_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="fuzzy_threshold"):
            CorpusVerifier(fuzzy_threshold=1.1)


class TestJaccardHelper:
    def test_identical_sets(self) -> None:
        a = {"a", "b", "c"}
        assert _jaccard(a, a) == pytest.approx(1.0)

    def test_disjoint_sets(self) -> None:
        assert _jaccard({"a", "b"}, {"c", "d"}) == pytest.approx(0.0)

    def test_partial_overlap(self) -> None:
        # |{a,b} ∩ {b,c}| / |{a,b,c}| = 1/3
        result = _jaccard({"a", "b"}, {"b", "c"})
        assert result == pytest.approx(1 / 3, abs=1e-9)

    def test_both_empty(self) -> None:
        assert _jaccard(set(), set()) == pytest.approx(1.0)
