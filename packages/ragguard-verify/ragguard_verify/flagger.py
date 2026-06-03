"""HallucinationFlagger — assign verification labels to citations.

The flagger merges corpus and web evidence for each citation and assigns
one of four labels:

Labels
------
================  ============================================================
Label             Semantics
================  ============================================================
``VERIFIED``      Found in corpus (≥ threshold) or web (reachable).
``HALLUCINATED``  High-confidence absence — not in corpus, web returned 4xx/5xx
                  or corpus size > 0 but no match exists.
``UNVERIFIED``    Could not confirm or deny — budget exhausted, circuit open,
                  web timeout, or empty corpus with no web check.
``PARTIAL``       Corpus fuzzy match below exact threshold, or URL reachable
                  but page title does not match citation text.
================  ============================================================

Decision rules (in priority order)
-----------------------------------
1. If corpus found with confidence = 1.0 → ``VERIFIED``
2. If corpus found with confidence ≥ ``partial_threshold`` → ``VERIFIED``
3. If corpus found with confidence < ``partial_threshold`` → ``PARTIAL``
4. If web reachable → ``VERIFIED``
5. If web circuit_open or error = budget_exhausted or timeout → ``UNVERIFIED``
6. If corpus has entries but no match + web not reachable → ``HALLUCINATED``
7. If corpus empty and no web check → ``UNVERIFIED``

Closest-match suggestions
--------------------------
When a citation is not verified, the flagger attaches the closest corpus
key (from :class:`~ragguard_verify.corpus.CorpusVerifier`) or the nearest
title match as a suggestion.  It **never** auto-corrects the citation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum

from ragguard_verify.corpus import CorpusMatch, CorpusVerifier
from ragguard_verify.extractor import Citation, CitationStyle
from ragguard_verify.web import WebMatch, WebVerifier

logger = logging.getLogger("ragguard.verify.flagger")


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class VerifyLabel(StrEnum):
    """Hallucination detection label.

    Attributes
    ----------
    VERIFIED:
        Citation confirmed by corpus or web.
    HALLUCINATED:
        Citation definitively absent from all sources.
    UNVERIFIED:
        Verification inconclusive (budget, timeout, empty corpus).
    PARTIAL:
        Partial match only — details differ.
    """

    VERIFIED = "VERIFIED"
    HALLUCINATED = "HALLUCINATED"
    UNVERIFIED = "UNVERIFIED"
    PARTIAL = "PARTIAL"


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class VerifyResult:
    """Verification result for a single citation.

    Attributes
    ----------
    citation:
        The input :class:`~ragguard_verify.extractor.Citation`.
    label:
        Assigned :class:`VerifyLabel`.
    confidence:
        Combined confidence score in ``[0.0, 1.0]``.
    corpus_match:
        Corpus lookup result, or ``None`` if corpus was not queried.
    web_match:
        Web fetch result, or ``None`` if web was not consulted.
    suggestion:
        Nearest-match corpus key or URL when label ≠ VERIFIED.  Never
        an auto-corrected value — only a suggestion.
    """

    citation: Citation
    label: VerifyLabel
    confidence: float
    corpus_match: CorpusMatch | None = None
    web_match: WebMatch | None = None
    suggestion: str | None = None


# ---------------------------------------------------------------------------
# HallucinationFlagger
# ---------------------------------------------------------------------------


class HallucinationFlagger:
    """Assign hallucination labels by combining corpus and web evidence.

    Parameters
    ----------
    corpus_verifier:
        Optional :class:`~ragguard_verify.corpus.CorpusVerifier`.
        When ``None`` corpus checking is skipped.
    web_verifier:
        Optional :class:`~ragguard_verify.web.WebVerifier`.
        When ``None`` web checking is skipped.
    partial_threshold:
        Minimum corpus confidence to be considered a full VERIFIED match
        rather than PARTIAL.  Default ``0.8``.
    check_web_for_urls:
        When ``True`` (default), URL citations are automatically sent to
        the web verifier when one is configured.

    Examples
    --------
    >>> flagger = HallucinationFlagger(corpus_verifier=cv)
    >>> result = await flagger.flag(citation)
    >>> result.label
    <VerifyLabel.VERIFIED: 'VERIFIED'>
    """

    def __init__(
        self,
        corpus_verifier: CorpusVerifier | None = None,
        web_verifier: WebVerifier | None = None,
        partial_threshold: float = 0.8,
        check_web_for_urls: bool = True,
    ) -> None:
        """Initialise with optional verifiers and thresholds."""
        self._corpus = corpus_verifier
        self._web = web_verifier
        self._partial_threshold = partial_threshold
        self._check_web_for_urls = check_web_for_urls
        logger.info(
            "HallucinationFlagger partial_threshold=%.2f check_web=%s",
            partial_threshold,
            check_web_for_urls,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def flag(self, citation: Citation) -> VerifyResult:
        """Flag a single citation.

        Parameters
        ----------
        citation:
            :class:`~ragguard_verify.extractor.Citation` to evaluate.

        Returns
        -------
        VerifyResult
            Label, confidence, and optional suggestion.
        """
        corpus_match: CorpusMatch | None = None
        web_match: WebMatch | None = None

        # 1. Corpus check
        if self._corpus is not None:
            corpus_match = self._corpus.verify(citation)

        # 2. Web check for URLs (or when corpus didn't find it)
        if self._web is not None:
            should_web = (
                self._check_web_for_urls
                and citation.style == CitationStyle.URL
            ) or (corpus_match is not None and not corpus_match.found)
            if should_web:
                web_match = await self._web.verify(citation)

        label, confidence, suggestion = self._assign(
            corpus_match, web_match
        )
        logger.debug(
            "flagged citation=%r label=%s confidence=%.3f",
            citation.raw,
            label,
            confidence,
        )
        return VerifyResult(
            citation=citation,
            label=label,
            confidence=confidence,
            corpus_match=corpus_match,
            web_match=web_match,
            suggestion=suggestion,
        )

    async def flag_batch(
        self, citations: list[Citation]
    ) -> list[VerifyResult]:
        """Flag multiple citations, running all web fetches concurrently.

        Parameters
        ----------
        citations:
            Citations to evaluate.

        Returns
        -------
        list[VerifyResult]
            Results in the same order as *citations*.
        """
        import asyncio  # noqa: PLC0415

        tasks = [asyncio.create_task(self.flag(c)) for c in citations]
        return list(await asyncio.gather(*tasks))

    # ------------------------------------------------------------------
    # Private label assignment
    # ------------------------------------------------------------------

    def _assign(
        self,
        corpus_match: CorpusMatch | None,
        web_match: WebMatch | None,
    ) -> tuple[VerifyLabel, float, str | None]:
        """Apply the decision rules and return (label, confidence, suggestion)."""
        suggestion: str | None = None

        # --- Corpus branch ---
        if corpus_match is not None:
            if corpus_match.found:
                conf = corpus_match.confidence
                if conf >= self._partial_threshold:
                    return VerifyLabel.VERIFIED, conf, None
                # Fuzzy match below partial threshold → PARTIAL
                return VerifyLabel.PARTIAL, conf, corpus_match.matched_key

            # Corpus queried but not found
            suggestion = corpus_match.suggested_key

            # If web checked:
            if web_match is not None:
                if web_match.circuit_open or web_match.error in {
                    "budget_exhausted", "timeout"
                }:
                    return VerifyLabel.UNVERIFIED, 0.0, suggestion
                if web_match.reachable:
                    return VerifyLabel.VERIFIED, web_match.confidence, None
                # Web returned 4xx/5xx
                if self._corpus is not None and self._corpus.size > 0:
                    return VerifyLabel.HALLUCINATED, 0.9, suggestion
                return VerifyLabel.UNVERIFIED, 0.0, suggestion

            # No web check
            if self._corpus is not None and self._corpus.size > 0:
                return VerifyLabel.HALLUCINATED, 0.9, suggestion
            return VerifyLabel.UNVERIFIED, 0.0, suggestion

        # --- Web-only branch (no corpus) ---
        if web_match is not None:
            if web_match.circuit_open or web_match.error in {
                "budget_exhausted", "timeout"
            }:
                return VerifyLabel.UNVERIFIED, 0.0, None
            if web_match.reachable:
                return VerifyLabel.VERIFIED, web_match.confidence, None
            return VerifyLabel.HALLUCINATED, 0.8, None

        # No corpus, no web → unverified
        return VerifyLabel.UNVERIFIED, 0.0, None
