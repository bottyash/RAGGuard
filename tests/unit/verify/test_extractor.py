"""Unit tests for ragguard_verify.extractor (CitationExtractor, CitationStyle).

Covers:
- Numeric bracket extraction: [1], [12], [1, 2], [1-3]
- Author-year extraction: (Smith, 2023), (Smith & Jones, 2021), (Author et al., 2020)
- Footnote extraction: ^1, ^12, ^[1], ^[12]
- URL extraction: http:// and https://
- Mixed-style extraction order
- Deduplication of repeated citations
- LLM fallback invoked when no citations found
- LLM fallback NOT invoked when citations found
- LLM fallback exception handled gracefully
- extract_style() filters by style
- Empty text returns empty list
- Position attribute populated
- Key normalisation (lowercase)
- Citation equality and hashing
"""

from __future__ import annotations

from ragguard_verify.extractor import (
    Citation,
    CitationExtractor,
    CitationStyle,
)


class TestNumericExtraction:
    def test_single_bracket(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("See [1] for details.")
        assert len(cits) == 1
        assert cits[0].raw == "[1]"
        assert cits[0].style == CitationStyle.NUMERIC

    def test_multi_digit(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("Reference [12] is important.")
        assert cits[0].raw == "[12]"

    def test_comma_separated(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("See [1, 2] and [3].")
        raws = {c.raw for c in cits}
        assert "[1, 2]" in raws
        assert "[3]" in raws

    def test_range(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("See [1-3] for the trilogy.")
        assert "[1-3]" in {c.raw for c in cits}

    def test_position_set(self) -> None:
        ex = CitationExtractor()
        text = "Prefix [1] suffix"
        cits = ex.extract(text)
        assert cits[0].position == text.index("[1]")

    def test_key_normalised(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("[1]")
        assert cits[0].key == "[1]"


class TestAuthorYearExtraction:
    def test_simple(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("(Smith, 2023) showed this.")
        assert cits[0].raw == "(Smith, 2023)"
        assert cits[0].style == CitationStyle.AUTHOR_YEAR

    def test_ampersand(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("(Smith & Jones, 2021)")
        assert cits[0].raw == "(Smith & Jones, 2021)"

    def test_et_al(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("(Author et al., 2020)")
        assert cits[0].raw == "(Author et al., 2020)"

    def test_year_with_letter(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("(Smith, 2023a)")
        assert cits[0].raw == "(Smith, 2023a)"

    def test_key_is_inner_text(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("(Smith, 2023)")
        assert "smith" in cits[0].key


class TestFootnoteExtraction:
    def test_caret_number(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("footnote here^1")
        matches = [c for c in cits if c.style == CitationStyle.FOOTNOTE]
        assert len(matches) >= 1
        assert matches[0].raw == "^1"

    def test_caret_bracket(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("footnote^[2] here")
        matches = [c for c in cits if c.style == CitationStyle.FOOTNOTE]
        assert len(matches) >= 1
        assert matches[0].raw == "^[2]"

    def test_multi_digit_footnote(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("note^12")
        matches = [c for c in cits if c.style == CitationStyle.FOOTNOTE]
        assert matches[0].raw == "^12"


class TestURLExtraction:
    def test_https_url(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("See https://example.com for more.")
        assert cits[0].style == CitationStyle.URL
        assert "https://example.com" in cits[0].raw

    def test_http_url(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("Visit http://example.org now.")
        assert cits[0].style == CitationStyle.URL

    def test_url_with_path(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("See https://arxiv.org/abs/1234.5678 for the paper.")
        assert any("arxiv.org" in c.raw for c in cits)

    def test_url_trailing_punctuation_stripped_from_key(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("See https://example.com.")
        # raw may include period; key should not
        url_cits = [c for c in cits if c.style == CitationStyle.URL]
        assert all(not c.key.endswith(".") for c in url_cits)


class TestDeduplication:
    def test_duplicate_numeric_collapsed(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("[1] and again [1] here.")
        numeric = [c for c in cits if c.style == CitationStyle.NUMERIC]
        assert len(numeric) == 1

    def test_duplicate_url_collapsed(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract(
            "See https://example.com and also https://example.com"
        )
        urls = [c for c in cits if c.style == CitationStyle.URL]
        assert len(urls) == 1


class TestMixedStyles:
    def test_numeric_and_author_year(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract("[1] and (Smith, 2023).")
        styles = {c.style for c in cits}
        assert CitationStyle.NUMERIC in styles
        assert CitationStyle.AUTHOR_YEAR in styles

    def test_all_four_styles(self) -> None:
        ex = CitationExtractor()
        text = (
            "See [1], (Smith, 2023), footnote^2, "
            "and https://example.com."
        )
        cits = ex.extract(text)
        styles = {c.style for c in cits}
        assert CitationStyle.NUMERIC in styles
        assert CitationStyle.AUTHOR_YEAR in styles
        assert CitationStyle.FOOTNOTE in styles
        assert CitationStyle.URL in styles


class TestEmptyText:
    def test_empty_string(self) -> None:
        ex = CitationExtractor()
        assert ex.extract("") == []

    def test_no_citations(self) -> None:
        ex = CitationExtractor()
        assert ex.extract("This text has no references.") == []


class TestLLMFallback:
    def test_fallback_invoked_when_no_citations(self) -> None:
        called = []

        def fake_llm(text: str) -> list[str]:
            called.append(text)
            return ["(LLM Ref, 2024)"]

        ex = CitationExtractor(llm_fallback=fake_llm)
        cits = ex.extract("Some text without normal citations.")
        assert len(called) == 1
        assert cits[0].style == CitationStyle.LLM
        assert cits[0].raw == "(LLM Ref, 2024)"

    def test_fallback_not_invoked_when_citations_found(self) -> None:
        called = []

        def fake_llm(text: str) -> list[str]:
            called.append(text)
            return ["(LLM Ref, 2024)"]

        ex = CitationExtractor(llm_fallback=fake_llm)
        ex.extract("See [1].")
        assert len(called) == 0

    def test_fallback_exception_returns_empty(self) -> None:
        def bad_llm(text: str) -> list[str]:
            raise RuntimeError("LLM unavailable")

        ex = CitationExtractor(llm_fallback=bad_llm)
        cits = ex.extract("No citations here at all.")
        assert cits == []

    def test_fallback_deduplicates(self) -> None:
        def dup_llm(text: str) -> list[str]:
            return ["[A]", "[A]", "[B]"]

        ex = CitationExtractor(llm_fallback=dup_llm)
        cits = ex.extract("plain text")
        raws = [c.raw for c in cits]
        assert raws.count("[A]") == 1


class TestExtractStyle:
    def test_numeric_only(self) -> None:
        ex = CitationExtractor()
        cits = ex.extract_style("[1] and (Smith, 2023).", CitationStyle.NUMERIC)
        assert all(c.style == CitationStyle.NUMERIC for c in cits)

    def test_url_only(self) -> None:
        ex = CitationExtractor()
        text = "[1] and https://example.com"
        cits = ex.extract_style(text, CitationStyle.URL)
        assert all(c.style == CitationStyle.URL for c in cits)


class TestCitationModel:
    def test_equality_by_raw(self) -> None:
        a = Citation(raw="[1]", style=CitationStyle.NUMERIC, key="[1]")
        b = Citation(raw="[1]", style=CitationStyle.NUMERIC, key="[1]")
        assert a == b

    def test_inequality_different_raw(self) -> None:
        a = Citation(raw="[1]", style=CitationStyle.NUMERIC, key="[1]")
        b = Citation(raw="[2]", style=CitationStyle.NUMERIC, key="[2]")
        assert a != b

    def test_hashable(self) -> None:
        a = Citation(raw="[1]", style=CitationStyle.NUMERIC, key="[1]")
        b = Citation(raw="[2]", style=CitationStyle.NUMERIC, key="[2]")
        s = {a, b}
        assert len(s) == 2
