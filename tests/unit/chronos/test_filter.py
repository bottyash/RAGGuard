"""Unit tests for ragguard_chronos.filter (EvergreenFilter).

Covers:
- Explicit metadata flag (bool and string variants)
- Source-based classification
- Keyword-based classification
- Custom keyword/source extension
- annotate() returns correct metadata copy
- filter_evergreen() subset filtering
- Threshold behaviour
- Edge cases: empty text, empty metadata
"""

from __future__ import annotations

from ragguard_chronos.filter import EvergreenFilter


class TestExplicitFlag:
    def test_bool_true(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("irrelevant", {"evergreen": True}) is True

    def test_bool_false(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("irrelevant", {"evergreen": False}) is False

    def test_string_true(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("irrelevant", {"evergreen": "true"}) is True

    def test_string_1(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("text", {"evergreen": "1"}) is True

    def test_string_yes(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("text", {"evergreen": "yes"}) is True

    def test_string_false_not_evergreen(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("text", {"evergreen": "false"}) is False


class TestSourceClassification:
    def test_wikipedia_source(self) -> None:
        f = EvergreenFilter()
        url = "https://en.wikipedia.org/wiki/Foo"
        assert f.is_evergreen("any text", {"source": url}) is True

    def test_rfc_source(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("any text", {"source": "rfc-2616"}) is True

    def test_ieee_source(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("text", {"source": "ieee.org"}) is True

    def test_unknown_source_not_evergreen(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("text", {"source": "blog.example.com"}) is False

    def test_custom_source(self) -> None:
        f = EvergreenFilter(sources={"mybookstore"})
        assert f.is_evergreen("text", {"source": "mybookstore.com"}) is True


class TestKeywordClassification:
    def test_single_keyword_hit(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("This is a fundamental principle.", {}) is True

    def test_definition_keyword(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("A definition of entropy.", {}) is True

    def test_no_keyword_not_evergreen(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("The market crashed today.", {}) is False

    def test_custom_keyword(self) -> None:
        f = EvergreenFilter(keywords={"glossary"})
        assert f.is_evergreen("This glossary entry explains the term.", {}) is True

    def test_keyword_threshold_not_met(self) -> None:
        f = EvergreenFilter(keyword_threshold=3)
        # Only one keyword → should not pass threshold
        assert f.is_evergreen("A definition of the term.", {}) is False

    def test_keyword_threshold_met(self) -> None:
        f = EvergreenFilter(keyword_threshold=2)
        # Two keyword hits
        assert f.is_evergreen("A fundamental definition of the term.", {}) is True

    def test_empty_text_no_keywords(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("", {}) is False


class TestAnnotate:
    def test_adds_evergreen_true(self) -> None:
        f = EvergreenFilter()
        meta = {"source": "wikipedia"}
        result = f.annotate("text", meta)
        assert result["evergreen"] is True

    def test_adds_evergreen_false(self) -> None:
        f = EvergreenFilter()
        meta = {"source": "blog.example.com"}
        result = f.annotate("plain news text", meta)
        assert result["evergreen"] is False

    def test_does_not_mutate_original(self) -> None:
        f = EvergreenFilter()
        meta: dict = {}
        _ = f.annotate("fundamental", meta)
        assert "evergreen" not in meta

    def test_preserves_existing_keys(self) -> None:
        f = EvergreenFilter()
        meta = {"title": "My Doc", "source": "wikipedia"}
        result = f.annotate("text", meta)
        assert result["title"] == "My Doc"


class TestFilterEvergreen:
    def test_returns_only_evergreen(self) -> None:
        f = EvergreenFilter()
        chunks = [
            ("fundamental textbook content", {}),
            ("breaking news today", {}),
            ("", {"evergreen": True}),
        ]
        result = f.filter_evergreen(chunks)
        assert len(result) == 2

    def test_all_non_evergreen_returns_empty(self) -> None:
        f = EvergreenFilter()
        chunks = [("latest tweet", {}), ("hot take", {})]
        assert f.filter_evergreen(chunks) == []

    def test_empty_input_returns_empty(self) -> None:
        f = EvergreenFilter()
        assert f.filter_evergreen([]) == []


class TestEdgeCases:
    def test_empty_metadata(self) -> None:
        f = EvergreenFilter()
        # No metadata keys → only keyword check on text
        assert f.is_evergreen("textbook introduction", {}) is True

    def test_missing_evergreen_key_not_truthy(self) -> None:
        f = EvergreenFilter()
        assert f.is_evergreen("news today", {"title": "Article"}) is False
