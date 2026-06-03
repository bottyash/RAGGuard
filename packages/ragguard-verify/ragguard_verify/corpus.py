"""CorpusVerifier — verify citations against a local document corpus.

The corpus is a simple in-memory mapping of citation keys to document
metadata dicts.  Entries can be pre-loaded from a list of dicts or
added incrementally with :meth:`CorpusVerifier.add`.

Lookup strategy
---------------
1. **Exact key match** — ``citation.key`` found verbatim in corpus.
2. **Fuzzy title match** — Levenshtein-like token overlap score.
   A match is accepted when ``fuzzy_threshold`` (0–1) is exceeded.

The verifier never modifies the corpus or auto-corrects citations.
It only returns the best candidate match and a confidence score.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from ragguard_verify.extractor import Citation

logger = logging.getLogger("ragguard.verify.corpus")


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class CorpusMatch:
    """Result of a corpus lookup for a single citation.

    Attributes
    ----------
    citation:
        The input :class:`~ragguard_verify.extractor.Citation`.
    found:
        ``True`` when an acceptable match was found in the corpus.
    confidence:
        Confidence score in ``[0.0, 1.0]``.  ``1.0`` = exact match.
    matched_key:
        Corpus key that matched.  ``None`` when not found.
    matched_entry:
        Full corpus entry dict for the match.  ``None`` when not found.
    suggested_key:
        Best candidate key when ``found`` is ``False``.  ``None`` when no
        near-miss exists.
    """

    citation: Citation
    found: bool
    confidence: float
    matched_key: str | None = None
    matched_entry: dict[str, Any] | None = None
    suggested_key: str | None = None


# ---------------------------------------------------------------------------
# CorpusVerifier
# ---------------------------------------------------------------------------


class CorpusVerifier:
    """Verify citations against a local in-memory corpus.

    Parameters
    ----------
    entries:
        Optional initial corpus.  Each dict must have a ``"key"`` field
        (the normalised citation key) and optionally a ``"title"`` field
        for fuzzy matching.
    fuzzy_threshold:
        Minimum Jaccard token-overlap score to accept a fuzzy match.
        Default ``0.6``.

    Examples
    --------
    >>> cv = CorpusVerifier(
    ...     entries=[{"key": "[1]", "title": "Attention Is All You Need"}]
    ... )
    >>> result = cv.verify(Citation(raw="[1]", style=CitationStyle.NUMERIC, key="[1]"))
    >>> result.found
    True
    """

    def __init__(
        self,
        entries: list[dict[str, Any]] | None = None,
        fuzzy_threshold: float = 0.6,
    ) -> None:
        """Initialise with optional entries and fuzzy threshold."""
        if not (0.0 <= fuzzy_threshold <= 1.0):
            msg = f"fuzzy_threshold must be in [0, 1], got {fuzzy_threshold}"
            raise ValueError(msg)
        self._threshold = fuzzy_threshold
        self._corpus: dict[str, dict[str, Any]] = {}
        for entry in entries or []:
            self.add(entry)
        logger.info(
            "CorpusVerifier initialised entries=%d fuzzy_threshold=%.2f",
            len(self._corpus),
            fuzzy_threshold,
        )

    # ------------------------------------------------------------------
    # Corpus management
    # ------------------------------------------------------------------

    def add(self, entry: dict[str, Any]) -> None:
        """Add a single entry to the corpus.

        Parameters
        ----------
        entry:
            Dict with at least a ``"key"`` field.
        """
        key = str(entry.get("key", "")).strip().lower()
        if not key:
            logger.warning("corpus entry missing 'key'; skipping: %r", entry)
            return
        self._corpus[key] = entry

    @property
    def size(self) -> int:
        """Number of entries in the corpus."""
        return len(self._corpus)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify(self, citation: Citation) -> CorpusMatch:
        """Verify a single citation against the corpus.

        Parameters
        ----------
        citation:
            :class:`~ragguard_verify.extractor.Citation` to check.

        Returns
        -------
        CorpusMatch
            Match result with confidence and optional suggestion.
        """
        key = citation.key.lower().strip()

        # 1. Exact match
        if key in self._corpus:
            logger.debug("corpus exact match key=%r", key)
            return CorpusMatch(
                citation=citation,
                found=True,
                confidence=1.0,
                matched_key=key,
                matched_entry=self._corpus[key],
            )

        # 2. Fuzzy match
        best_key, best_score = self._best_fuzzy(key)
        if best_score >= self._threshold:
            logger.debug(
                "corpus fuzzy match key=%r → %r score=%.3f", key, best_key, best_score
            )
            return CorpusMatch(
                citation=citation,
                found=True,
                confidence=best_score,
                matched_key=best_key,
                matched_entry=self._corpus[best_key],
            )

        # 3. No match — return nearest suggestion
        logger.debug("corpus miss key=%r best_candidate=%r", key, best_key)
        return CorpusMatch(
            citation=citation,
            found=False,
            confidence=best_score,
            suggested_key=best_key,
        )

    def verify_batch(self, citations: list[Citation]) -> list[CorpusMatch]:
        """Verify a list of citations in order.

        Parameters
        ----------
        citations:
            Citations to verify.

        Returns
        -------
        list[CorpusMatch]
            One result per input citation.
        """
        return [self.verify(c) for c in citations]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _best_fuzzy(self, query: str) -> tuple[str | None, float]:
        """Return ``(best_key, best_score)`` using token Jaccard similarity."""
        query_tokens = _tokenize(query)
        best_key: str | None = None
        best_score = 0.0

        for corpus_key, entry in self._corpus.items():
            # Compare against key + title if available
            candidate = corpus_key
            title = str(entry.get("title", "")).lower()
            if title:
                candidate = f"{corpus_key} {title}"
            cand_tokens = _tokenize(candidate)
            score = _jaccard(query_tokens, cand_tokens)
            if score > best_score:
                best_score = score
                best_key = corpus_key

        return best_key, best_score


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> set[str]:
    """Tokenise text into a set of lowercase alphanumeric tokens."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets."""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)
