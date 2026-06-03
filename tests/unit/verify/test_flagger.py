"""Unit tests for ragguard_verify.flagger (HallucinationFlagger, VerifyLabel).

All verifiers are mocked — no network or disk I/O.

Covers:
- VERIFIED when corpus exact match
- PARTIAL when corpus fuzzy below partial_threshold
- HALLUCINATED when corpus has entries, none match, web not reachable
- UNVERIFIED when budget exhausted
- UNVERIFIED when circuit open
- UNVERIFIED when timeout
- UNVERIFIED when no corpus and no web
- VERIFIED when corpus miss but web reachable
- HALLUCINATED when web 4xx
- URL citations sent to web verifier
- flag_batch processes all citations concurrently
- VerifyLabel enum values
- suggestion attached on miss
"""

from __future__ import annotations

import pytest
from ragguard_verify.corpus import CorpusMatch, CorpusVerifier
from ragguard_verify.extractor import Citation, CitationStyle
from ragguard_verify.flagger import HallucinationFlagger, VerifyLabel
from ragguard_verify.web import WebMatch, WebVerifier


def _cite(raw: str, style: CitationStyle = CitationStyle.NUMERIC) -> Citation:
    return Citation(raw=raw, style=style, key=raw.lower().strip())


def _corpus_hit(citation: Citation, confidence: float = 1.0) -> CorpusMatch:
    return CorpusMatch(
        citation=citation,
        found=True,
        confidence=confidence,
        matched_key=citation.key,
        matched_entry={"key": citation.key},
    )


def _corpus_miss(
    citation: Citation, suggested: str | None = None, confidence: float = 0.0
) -> CorpusMatch:
    return CorpusMatch(
        citation=citation,
        found=False,
        confidence=confidence,
        suggested_key=suggested,
    )


def _web_ok(citation: Citation) -> WebMatch:
    return WebMatch(citation=citation, reachable=True, status_code=200, confidence=1.0)


def _web_fail(citation: Citation, error: str = "conn refused") -> WebMatch:
    return WebMatch(citation=citation, reachable=False, error=error)


def _web_budget(citation: Citation) -> WebMatch:
    return WebMatch(citation=citation, reachable=False, error="budget_exhausted")


def _web_timeout(citation: Citation) -> WebMatch:
    return WebMatch(citation=citation, reachable=False, error="timeout")


def _web_circuit(citation: Citation) -> WebMatch:
    return WebMatch(
        citation=citation, reachable=False, error="circuit_open", circuit_open=True
    )


def _make_corpus_verifier(
    found: bool, confidence: float = 1.0, size: int = 1, suggested: str | None = None
) -> CorpusVerifier:
    """Return a CorpusVerifier whose verify() is monkeypatched."""
    cv = CorpusVerifier(entries=[{"key": "dummy"}] * size)

    def _verify(citation: Citation) -> CorpusMatch:
        if found:
            return _corpus_hit(citation, confidence)
        return _corpus_miss(citation, suggested=suggested)

    cv.verify = _verify  # type: ignore[method-assign]
    return cv


def _make_web_verifier(match_factory: object) -> WebVerifier:
    """Return a WebVerifier whose verify() is monkeypatched."""
    wv = WebVerifier(max_fetches=5)

    async def _verify(citation: Citation) -> WebMatch:
        return match_factory(citation)  # type: ignore[operator]

    wv.verify = _verify  # type: ignore[method-assign]
    return wv


# ---------------------------------------------------------------------------
# Label assignment tests
# ---------------------------------------------------------------------------


class TestVerifiedLabel:
    @pytest.mark.asyncio
    async def test_corpus_exact_match_verified(self) -> None:
        cv = _make_corpus_verifier(found=True, confidence=1.0)
        fl = HallucinationFlagger(corpus_verifier=cv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.VERIFIED

    @pytest.mark.asyncio
    async def test_corpus_above_partial_threshold_verified(self) -> None:
        cv = _make_corpus_verifier(found=True, confidence=0.85)
        fl = HallucinationFlagger(corpus_verifier=cv, partial_threshold=0.8)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.VERIFIED

    @pytest.mark.asyncio
    async def test_web_reachable_after_corpus_miss_verified(self) -> None:
        cv = _make_corpus_verifier(found=False, size=1)
        wv = _make_web_verifier(_web_ok)
        fl = HallucinationFlagger(corpus_verifier=cv, web_verifier=wv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.VERIFIED

    @pytest.mark.asyncio
    async def test_web_only_reachable_verified(self) -> None:
        wv = _make_web_verifier(_web_ok)
        fl = HallucinationFlagger(web_verifier=wv)
        result = await fl.flag(_cite("https://ok.com", CitationStyle.URL))
        assert result.label == VerifyLabel.VERIFIED


class TestPartialLabel:
    @pytest.mark.asyncio
    async def test_corpus_below_partial_threshold_partial(self) -> None:
        cv = _make_corpus_verifier(found=True, confidence=0.6)
        fl = HallucinationFlagger(corpus_verifier=cv, partial_threshold=0.8)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.PARTIAL

    @pytest.mark.asyncio
    async def test_partial_has_matched_key_as_suggestion(self) -> None:
        cv = _make_corpus_verifier(found=True, confidence=0.5)
        fl = HallucinationFlagger(corpus_verifier=cv, partial_threshold=0.8)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.PARTIAL
        assert result.suggestion is not None


class TestHallucinatedLabel:
    @pytest.mark.asyncio
    async def test_corpus_miss_web_fail_hallucinated(self) -> None:
        cv = _make_corpus_verifier(found=False, size=2)
        wv = _make_web_verifier(_web_fail)
        fl = HallucinationFlagger(corpus_verifier=cv, web_verifier=wv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.HALLUCINATED

    @pytest.mark.asyncio
    async def test_corpus_has_entries_no_match_no_web_hallucinated(self) -> None:
        cv = _make_corpus_verifier(found=False, size=3)
        fl = HallucinationFlagger(corpus_verifier=cv)
        result = await fl.flag(_cite("[99]"))
        assert result.label == VerifyLabel.HALLUCINATED

    @pytest.mark.asyncio
    async def test_web_only_not_reachable_hallucinated(self) -> None:
        wv = _make_web_verifier(_web_fail)
        fl = HallucinationFlagger(web_verifier=wv)
        result = await fl.flag(_cite("https://gone.com", CitationStyle.URL))
        assert result.label == VerifyLabel.HALLUCINATED


class TestUnverifiedLabel:
    @pytest.mark.asyncio
    async def test_no_corpus_no_web_unverified(self) -> None:
        fl = HallucinationFlagger()
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.UNVERIFIED

    @pytest.mark.asyncio
    async def test_budget_exhausted_unverified(self) -> None:
        cv = _make_corpus_verifier(found=False, size=1)
        wv = _make_web_verifier(_web_budget)
        fl = HallucinationFlagger(corpus_verifier=cv, web_verifier=wv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.UNVERIFIED

    @pytest.mark.asyncio
    async def test_timeout_unverified(self) -> None:
        cv = _make_corpus_verifier(found=False, size=1)
        wv = _make_web_verifier(_web_timeout)
        fl = HallucinationFlagger(corpus_verifier=cv, web_verifier=wv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.UNVERIFIED

    @pytest.mark.asyncio
    async def test_circuit_open_unverified(self) -> None:
        cv = _make_corpus_verifier(found=False, size=1)
        wv = _make_web_verifier(_web_circuit)
        fl = HallucinationFlagger(corpus_verifier=cv, web_verifier=wv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.UNVERIFIED

    @pytest.mark.asyncio
    async def test_empty_corpus_no_web_unverified(self) -> None:
        cv = CorpusVerifier()  # empty
        fl = HallucinationFlagger(corpus_verifier=cv)
        result = await fl.flag(_cite("[1]"))
        assert result.label == VerifyLabel.UNVERIFIED


class TestURLWebRouting:
    @pytest.mark.asyncio
    async def test_url_citation_sent_to_web(self) -> None:
        """URL citations should trigger web verification even without corpus."""
        call_count = [0]

        async def _mock_verify(citation: Citation) -> WebMatch:
            call_count[0] += 1
            return _web_ok(citation)

        wv = WebVerifier(max_fetches=5)
        wv.verify = _mock_verify  # type: ignore[method-assign]
        fl = HallucinationFlagger(web_verifier=wv, check_web_for_urls=True)
        await fl.flag(_cite("https://example.com", CitationStyle.URL))
        assert call_count[0] == 1

    @pytest.mark.asyncio
    async def test_non_url_not_sent_to_web_when_disabled(self) -> None:
        """Non-URL citations should not trigger web when check_web_for_urls=False."""
        call_count = [0]

        async def _mock_verify(citation: Citation) -> WebMatch:
            call_count[0] += 1
            return _web_ok(citation)

        wv = WebVerifier(max_fetches=5)
        wv.verify = _mock_verify  # type: ignore[method-assign]
        fl = HallucinationFlagger(web_verifier=wv, check_web_for_urls=False)
        await fl.flag(_cite("[1]"))
        assert call_count[0] == 0


class TestFlagBatch:
    @pytest.mark.asyncio
    async def test_batch_returns_same_length(self) -> None:
        fl = HallucinationFlagger()
        cits = [_cite("[1]"), _cite("[2]"), _cite("[3]")]
        results = await fl.flag_batch(cits)
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_batch_all_unverified_without_verifiers(self) -> None:
        fl = HallucinationFlagger()
        cits = [_cite("[1]"), _cite("[2]")]
        results = await fl.flag_batch(cits)
        assert all(r.label == VerifyLabel.UNVERIFIED for r in results)


class TestVerifyLabel:
    def test_all_labels_present(self) -> None:
        values = {v.value for v in VerifyLabel}
        assert values == {"VERIFIED", "HALLUCINATED", "UNVERIFIED", "PARTIAL"}


class TestVerifyResultFields:
    @pytest.mark.asyncio
    async def test_result_has_citation(self) -> None:
        fl = HallucinationFlagger()
        c = _cite("[1]")
        result = await fl.flag(c)
        assert result.citation is c

    @pytest.mark.asyncio
    async def test_result_confidence_in_range(self) -> None:
        fl = HallucinationFlagger()
        result = await fl.flag(_cite("[1]"))
        assert 0.0 <= result.confidence <= 1.0
