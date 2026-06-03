"""Chronos DecayScorer — half-life temporal decay re-ranking.

Formula
-------
::

    score(chunk) = α × semantic_similarity
                 + β × recency(days_old)

    recency(days_old) = 0.5 ^ (days_old / halflife_days)

where:

* ``α`` (alpha) — weight for semantic similarity  (default 0.7)
* ``β`` (beta)  — weight for temporal recency      (default 0.3)
* ``halflife_days`` — half-life of the recency function (default 365)

Evergreen documents (``evergreen=true`` in metadata) always receive
``recency = 1.0`` regardless of their age.

The scorer is intentionally stateless and pure-Python so it can run
without any network calls; it operates on already-retrieved Chroma
query results.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger("ragguard.chronos.scorer")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecayConfig:
    """Immutable configuration for the temporal decay scorer.

    Attributes
    ----------
    alpha:
        Weight applied to semantic similarity.  Must be in ``[0, 1]``.
    beta:
        Weight applied to temporal recency.  Must be in ``[0, 1]``.
    halflife_days:
        Number of days after which the recency score halves.
        Must be strictly positive.

    Raises
    ------
    ValueError
        If any weight is out of range or ``halflife_days`` is non-positive.
    """

    alpha: float = 0.7
    beta: float = 0.3
    halflife_days: float = 365.0

    def __post_init__(self) -> None:
        """Validate configuration on construction."""
        if not (0.0 <= self.alpha <= 1.0):
            msg = f"alpha must be in [0, 1], got {self.alpha}"
            raise ValueError(msg)
        if not (0.0 <= self.beta <= 1.0):
            msg = f"beta must be in [0, 1], got {self.beta}"
            raise ValueError(msg)
        if self.halflife_days <= 0:
            msg = f"halflife_days must be > 0, got {self.halflife_days}"
            raise ValueError(msg)


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


@dataclass
class RankedChunk:
    """A retrieved chunk annotated with decay-aware ranking scores.

    Attributes
    ----------
    id:
        Unique document identifier from the vector store.
    document:
        Raw text content of the chunk.
    metadata:
        Arbitrary metadata dict from the vector store.
    semantic_score:
        Similarity score from the vector store query (higher = more similar).
        Normalised to ``[0, 1]`` from Chroma's distance (``1 - distance``).
    recency_score:
        Temporal recency score in ``[0, 1]`` computed by the half-life formula.
    final_score:
        Blended score: ``alpha × semantic_score + beta × recency_score``.
    days_old:
        Age of the document in fractional days at scoring time.
        ``None`` when no timestamp metadata is present.
    evergreen:
        Whether the chunk is tagged as evergreen (recency pinned to 1.0).
    """

    id: str
    document: str
    metadata: dict[str, Any]
    semantic_score: float
    recency_score: float
    final_score: float
    days_old: float | None = None
    evergreen: bool = False


# ---------------------------------------------------------------------------
# Core scorer
# ---------------------------------------------------------------------------


class DecayScorer:
    """Re-rank retrieved chunks using temporal decay.

    The scorer is stateless after construction — ``rank`` can be called
    concurrently without locks.

    Parameters
    ----------
    config:
        Decay configuration.  Defaults to ``DecayConfig()`` when omitted.

    Examples
    --------
    >>> scorer = DecayScorer()
    >>> chunks = scorer.rank(chroma_results, query_results)
    """

    def __init__(self, config: DecayConfig | None = None) -> None:
        """Initialise with an optional :class:`DecayConfig`."""
        self._cfg = config or DecayConfig()
        logger.info(
            "DecayScorer initialised alpha=%.2f beta=%.2f halflife_days=%.1f",
            self._cfg.alpha,
            self._cfg.beta,
            self._cfg.halflife_days,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rank(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        distances: list[float],
        *,
        now: datetime | None = None,
    ) -> list[RankedChunk]:
        """Re-rank a set of retrieved chunks by blended score.

        Parameters
        ----------
        ids:
            Document identifiers (aligned with all other lists).
        documents:
            Raw text of each chunk.
        metadatas:
            Metadata dicts for each chunk.  The scorer inspects:

            * ``published_at`` (ISO-8601 string or Unix timestamp float) —
              used to compute age.  Missing → recency treated as 0 (oldest).
            * ``evergreen`` (bool or string ``"true"``/``"1"``) —
              pins recency to 1.0.
        distances:
            Cosine / L2 distances from the vector store query.
            Converted to similarity via ``semantic_score = 1 - distance``.
        now:
            Reference timestamp for age computation.  Defaults to UTC now.
            Pass an explicit value in tests for determinism.

        Returns
        -------
        list[RankedChunk]
            Chunks sorted descending by ``final_score``.
        """
        ref = now or datetime.now(tz=UTC)
        ranked: list[RankedChunk] = []

        for doc_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            semantic = self._semantic(dist)
            evergreen = self._is_evergreen(meta)
            days_old = self._days_old(meta, ref) if not evergreen else None
            recency = 1.0 if evergreen else self._recency(days_old)
            final = self._cfg.alpha * semantic + self._cfg.beta * recency

            ranked.append(
                RankedChunk(
                    id=doc_id,
                    document=doc,
                    metadata=meta,
                    semantic_score=semantic,
                    recency_score=recency,
                    final_score=final,
                    days_old=days_old,
                    evergreen=evergreen,
                )
            )
            logger.debug(
                "chunk id=%s semantic=%.4f recency=%.4f final=%.4f evergreen=%s",
                doc_id,
                semantic,
                recency,
                final,
                evergreen,
            )

        ranked.sort(key=lambda c: c.final_score, reverse=True)
        return ranked

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _semantic(distance: float) -> float:
        """Convert a vector-store distance to a similarity in ``[0, 1]``.

        Clamps negative values (rare floating-point artefacts) to 0.
        """
        return max(0.0, min(1.0, 1.0 - distance))

    def _recency(self, days_old: float | None) -> float:
        """Compute the half-life recency score.

        Parameters
        ----------
        days_old:
            Age of the document.  ``None`` is treated as infinitely old
            (returns 0.0).
        """
        if days_old is None:
            return 0.0
        if days_old < 0:
            # Future-dated documents are treated as brand-new.
            return 1.0
        return math.pow(0.5, days_old / self._cfg.halflife_days)

    @staticmethod
    def _is_evergreen(meta: dict[str, Any]) -> bool:
        """Return ``True`` when the metadata marks the chunk as evergreen."""
        raw = meta.get("evergreen", False)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in {"true", "1", "yes"}

    @staticmethod
    def _days_old(meta: dict[str, Any], ref: datetime) -> float | None:
        """Extract document age in fractional days from metadata.

        Supports:
        * ISO-8601 string in ``published_at``
        * Unix timestamp (int/float) in ``published_at``
        * Missing key → returns ``None``
        """
        raw = meta.get("published_at")
        if raw is None:
            return None
        try:
            if isinstance(raw, (int, float)):
                pub = datetime.fromtimestamp(float(raw), tz=UTC)
            else:
                pub = datetime.fromisoformat(str(raw))
                if pub.tzinfo is None:
                    pub = pub.replace(tzinfo=UTC)
            delta = ref - pub
            return delta.total_seconds() / 86_400.0
        except (ValueError, OSError, OverflowError):
            logger.warning("could not parse published_at=%r, treating as None", raw)
            return None
