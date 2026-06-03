"""Chronos EvergreenFilter — tag-based evergreen document detection.

Evergreen documents are those whose content does not decay meaningfully
over time (e.g. foundational textbooks, standards documents, legal
definitions).  The filter inspects chunk metadata and text heuristics
to determine evergreen status, and can be used to annotate chunks before
upsert or as a post-retrieval pass.

Design
------
* ``EvergreenFilter`` is pure-Python with no network calls.
* It is composable: chain it before or after
  :class:`~ragguard_chronos.scorer.DecayScorer`.
* All checks are additive — a chunk is evergreen if *any* rule matches.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger("ragguard.chronos.filter")

# ---------------------------------------------------------------------------
# Default keyword signals for evergreen classification
# ---------------------------------------------------------------------------

_DEFAULT_KEYWORDS: frozenset[str] = frozenset(
    {
        "definition",
        "fundamental",
        "introduction",
        "overview",
        "primer",
        "reference",
        "specification",
        "standard",
        "textbook",
        "tutorial",
    }
)

_EVERGREEN_SOURCES: frozenset[str] = frozenset(
    {
        "wikipedia",
        "rfc",
        "ieee",
        "iso",
        "ansi",
        "nist",
    }
)


class EvergreenFilter:
    """Classify retrieved chunks as evergreen or time-sensitive.

    A chunk is considered evergreen when **any** of the following is true:

    1. ``metadata["evergreen"]`` is truthy (explicit override).
    2. ``metadata["source"]`` matches a known evergreen source domain.
    3. The chunk text contains enough evergreen keyword signals.

    Parameters
    ----------
    keywords:
        Additional lowercase keywords that signal evergreen content.
        Merged with the built-in default set.
    sources:
        Additional lowercase source identifiers that indicate evergreen
        origin.  Merged with the built-in default set.
    keyword_threshold:
        Minimum number of evergreen keyword hits required for text-based
        classification.  Default is 1.

    Examples
    --------
    >>> filt = EvergreenFilter(keywords={"glossary"})
    >>> filt.is_evergreen("A fundamental textbook definition.", {})
    True
    """

    def __init__(
        self,
        keywords: set[str] | None = None,
        sources: set[str] | None = None,
        keyword_threshold: int = 1,
    ) -> None:
        """Initialise the filter with optional extra keyword/source sets."""
        self._keywords: frozenset[str] = _DEFAULT_KEYWORDS | frozenset(
            keywords or set()
        )
        self._sources: frozenset[str] = _EVERGREEN_SOURCES | frozenset(
            sources or set()
        )
        self._threshold = max(1, keyword_threshold)
        self._pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in sorted(self._keywords)) + r")\b",
            re.IGNORECASE,
        )
        logger.debug(
            "EvergreenFilter initialised keywords=%d sources=%d threshold=%d",
            len(self._keywords),
            len(self._sources),
            self._threshold,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_evergreen(self, text: str, metadata: dict[str, Any]) -> bool:
        """Return ``True`` if the chunk should be treated as evergreen.

        Parameters
        ----------
        text:
            The raw document text.
        metadata:
            Chunk metadata dict.

        Returns
        -------
        bool
            ``True`` when any evergreen rule matches.
        """
        if self._explicit_flag(metadata):
            logger.debug("evergreen=True via explicit metadata flag")
            return True
        if self._source_match(metadata):
            logger.debug("evergreen=True via source match")
            return True
        if self._keyword_match(text):
            logger.debug("evergreen=True via keyword match")
            return True
        return False

    def annotate(
        self, text: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """Return a copy of *metadata* with the ``evergreen`` key set.

        Parameters
        ----------
        text:
            The raw document text.
        metadata:
            Original metadata dict (not mutated).

        Returns
        -------
        dict[str, Any]
            New metadata dict with ``evergreen`` set to the classification result.
        """
        return {**metadata, "evergreen": self.is_evergreen(text, metadata)}

    def filter_evergreen(
        self,
        chunks: list[tuple[str, dict[str, Any]]],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return only the chunks classified as evergreen.

        Parameters
        ----------
        chunks:
            List of ``(text, metadata)`` pairs.

        Returns
        -------
        list[tuple[str, dict[str, Any]]]
            Subset of *chunks* where :meth:`is_evergreen` is ``True``.
        """
        return [(t, m) for t, m in chunks if self.is_evergreen(t, m)]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _explicit_flag(meta: dict[str, Any]) -> bool:
        """Check the explicit ``evergreen`` metadata flag."""
        raw = meta.get("evergreen", False)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in {"true", "1", "yes"}

    def _source_match(self, meta: dict[str, Any]) -> bool:
        """Return True when the source field matches a known evergreen origin."""
        source = str(meta.get("source", "")).lower()
        return any(s in source for s in self._sources)

    def _keyword_match(self, text: str) -> bool:
        """Return True when *text* contains at least ``threshold`` keyword hits."""
        hits = self._pattern.findall(text)
        return len(hits) >= self._threshold
