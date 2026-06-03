"""CitationExtractor — multi-style citation extraction.

Supported citation styles
-------------------------
1. **Numeric bracket** — ``[1]``, ``[12]``, ``[1, 2]``, ``[1-3]``
2. **Author–Year** — ``(Smith, 2023)``, ``(Smith & Jones, 2021)``
3. **Footnote / superscript** — ``^1``, ``^[2]`` (Markdown-style)
4. **URL** — bare ``http://`` / ``https://`` links in text

LLM extraction fallback
-----------------------
When regex extraction yields zero citations from a text that appears
citation-rich (contains parenthetical text, numbers in brackets, etc.)
an optional LLM-based fallback can be invoked.  The fallback calls any
callable that accepts the raw text and returns a list of citation strings.
This keeps the extractor decoupled from any specific LLM client.

Design notes
------------
* All patterns are compiled once at class level.
* The extractor is stateless — ``extract`` can be called concurrently.
* Duplicate raw citations are collapsed by raw text (case-sensitive).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger("ragguard.verify.extractor")

# ---------------------------------------------------------------------------
# Citation style enum
# ---------------------------------------------------------------------------


class CitationStyle(StrEnum):
    """Classification of a detected citation's style.

    Attributes
    ----------
    NUMERIC:
        Bracket-enclosed integer reference, e.g. ``[1]``.
    AUTHOR_YEAR:
        Parenthetical author–year, e.g. ``(Smith, 2023)``.
    FOOTNOTE:
        Superscript or footnote marker, e.g. ``^1`` or ``^[2]``.
    URL:
        A bare HTTP/HTTPS URL.
    LLM:
        Extracted by the LLM fallback (style unknown / mixed).
    """

    NUMERIC = "numeric"
    AUTHOR_YEAR = "author_year"
    FOOTNOTE = "footnote"
    URL = "url"
    LLM = "llm"


# ---------------------------------------------------------------------------
# Citation data model
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    """A single extracted citation reference.

    Attributes
    ----------
    raw:
        The exact text as it appeared in the source (e.g. ``"[1]"``).
    style:
        Detected :class:`CitationStyle`.
    key:
        Normalised lookup key (lower-cased, stripped).  Used for
        deduplication and corpus/web lookup.
    position:
        Character offset of the citation in the source text.
        ``-1`` when the position is unknown (e.g. LLM fallback).
    metadata:
        Arbitrary extra data attached by the LLM fallback or caller.
    """

    raw: str
    style: CitationStyle
    key: str
    position: int = -1
    metadata: dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        """Citations are equal when their ``raw`` strings match."""
        if not isinstance(other, Citation):
            return NotImplemented
        return self.raw == other.raw

    def __hash__(self) -> int:
        """Hash by raw text for set/dict membership."""
        return hash(self.raw)


# ---------------------------------------------------------------------------
# Compiled regex patterns
# ---------------------------------------------------------------------------

# [1]  [12]  [1, 2]  [1-3]  [1,2,3]
_RE_NUMERIC = re.compile(r"\[(\d[\d,\s\-]*)\]")

# (Smith, 2023)  (Smith & Jones, 2021)  (Author et al., 2020)
_RE_AUTHOR_YEAR = re.compile(
    r"\(([A-Z][A-Za-z\s\-&]+(?:et al\.?)?,\s*\d{4}[a-z]?)\)"
)

# ^1   ^12   ^[1]   ^[12]
_RE_FOOTNOTE = re.compile(r"\^\[?(\d+)\]?")

# bare URLs
_RE_URL = re.compile(r"https?://[^\s\)\]\>,\"']+")


# ---------------------------------------------------------------------------
# CitationExtractor
# ---------------------------------------------------------------------------


class CitationExtractor:
    """Extract citations from free text using regex patterns.

    Parameters
    ----------
    llm_fallback:
        Optional callable ``(text: str) -> list[str]``.  When provided,
        it is invoked when regex extraction finds no citations in text
        that appears citation-rich.  The callable should return a list
        of raw citation strings.

    Examples
    --------
    >>> ex = CitationExtractor()
    >>> ex.extract("See [1] and (Smith, 2023) for details.")
    [Citation(raw='[1]', ...), Citation(raw='(Smith, 2023)', ...)]
    """

    def __init__(
        self,
        llm_fallback: Any | None = None,
    ) -> None:
        """Initialise the extractor with an optional LLM fallback."""
        self._llm_fallback = llm_fallback
        logger.debug(
            "CitationExtractor initialised llm_fallback=%s",
            llm_fallback is not None,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, text: str) -> list[Citation]:
        """Extract all citations from *text*, deduplicated.

        Runs all four pattern matchers in order, then optionally triggers
        the LLM fallback when no citations are found.

        Parameters
        ----------
        text:
            Raw text to search for citations.

        Returns
        -------
        list[Citation]
            Unique citations in order of first appearance.
        """
        seen: set[str] = set()
        citations: list[Citation] = []

        for citation in self._extract_numeric(text):
            if citation.raw not in seen:
                seen.add(citation.raw)
                citations.append(citation)

        for citation in self._extract_author_year(text):
            if citation.raw not in seen:
                seen.add(citation.raw)
                citations.append(citation)

        for citation in self._extract_footnote(text):
            if citation.raw not in seen:
                seen.add(citation.raw)
                citations.append(citation)

        for citation in self._extract_url(text):
            if citation.raw not in seen:
                seen.add(citation.raw)
                citations.append(citation)

        if not citations and self._llm_fallback is not None:
            citations = self._run_llm_fallback(text)

        logger.info(
            "extracted citations=%d from text_len=%d",
            len(citations),
            len(text),
        )
        return citations

    def extract_style(self, text: str, style: CitationStyle) -> list[Citation]:
        """Extract only citations of a specific *style*.

        Parameters
        ----------
        text:
            Source text.
        style:
            Target :class:`CitationStyle` to extract.

        Returns
        -------
        list[Citation]
            Citations matching the requested style, deduplicated.
        """
        all_citations = self.extract(text)
        return [c for c in all_citations if c.style == style]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_numeric(text: str) -> list[Citation]:
        """Extract numeric bracket citations: ``[1]``, ``[1, 2]``."""
        results: list[Citation] = []
        for m in _RE_NUMERIC.finditer(text):
            raw = m.group(0)
            results.append(
                Citation(
                    raw=raw,
                    style=CitationStyle.NUMERIC,
                    key=raw.lower().strip(),
                    position=m.start(),
                )
            )
        return results

    @staticmethod
    def _extract_author_year(text: str) -> list[Citation]:
        """Extract author–year parenthetical citations."""
        results: list[Citation] = []
        for m in _RE_AUTHOR_YEAR.finditer(text):
            raw = m.group(0)
            results.append(
                Citation(
                    raw=raw,
                    style=CitationStyle.AUTHOR_YEAR,
                    key=m.group(1).lower().strip(),
                    position=m.start(),
                )
            )
        return results

    @staticmethod
    def _extract_footnote(text: str) -> list[Citation]:
        """Extract footnote / superscript markers: ``^1``, ``^[2]``."""
        results: list[Citation] = []
        for m in _RE_FOOTNOTE.finditer(text):
            raw = m.group(0)
            results.append(
                Citation(
                    raw=raw,
                    style=CitationStyle.FOOTNOTE,
                    key=m.group(1).strip(),
                    position=m.start(),
                )
            )
        return results

    @staticmethod
    def _extract_url(text: str) -> list[Citation]:
        """Extract bare HTTP/HTTPS URLs."""
        results: list[Citation] = []
        for m in _RE_URL.finditer(text):
            raw = m.group(0)
            results.append(
                Citation(
                    raw=raw,
                    style=CitationStyle.URL,
                    key=raw.lower().rstrip(".,;:!?"),
                    position=m.start(),
                )
            )
        return results

    def _run_llm_fallback(self, text: str) -> list[Citation]:
        """Invoke the LLM fallback and wrap results as LLM-style citations."""
        logger.info("invoking LLM fallback for text_len=%d", len(text))
        try:
            raw_strings: list[str] = self._llm_fallback(text)
        except Exception:  # noqa: BLE001
            logger.warning("LLM fallback raised an exception; returning empty")
            return []
        citations: list[Citation] = []
        seen: set[str] = set()
        for raw in raw_strings:
            if raw not in seen:
                seen.add(raw)
                citations.append(
                    Citation(
                        raw=raw,
                        style=CitationStyle.LLM,
                        key=raw.lower().strip(),
                    )
                )
        logger.info("LLM fallback returned citations=%d", len(citations))
        return citations
