"""Concord PairBuilder — C(K,2) chunk pair generation with cosine pruning.

Given K retrieved chunks, the :class:`PairBuilder` generates all
``K*(K-1)/2`` unique ordered pairs, then optionally prunes pairs whose
cosine similarity is **below** a threshold (i.e. pairs that are too
dissimilar to meaningfully contradict each other).

Cosine Pruning Rationale
------------------------
If two chunks talk about completely different topics their cosine
similarity will be low.  Sending them to an NLI model wastes compute
and typically returns NEUTRAL anyway.  Pruning pairs below
``sim_threshold`` (default 0.3) dramatically reduces NLI calls for
large retrieval sets.

The pruning uses a fast NumPy dot-product when embeddings are provided.
When embeddings are absent the pair is kept (safe default).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

logger = logging.getLogger("ragguard.concord.pairs")


@dataclass(frozen=True)
class ChunkPair:
    """An ordered pair of chunk indices with optional similarity.

    Attributes
    ----------
    i:
        Index of the first chunk in the original list.
    j:
        Index of the second chunk in the original list.
    similarity:
        Cosine similarity between the two chunks when embeddings were
        provided.  ``None`` when no embeddings were available.
    """

    i: int
    j: int
    similarity: float | None = None


class PairBuilder:
    """Build and optionally prune C(K,2) chunk pairs.

    Parameters
    ----------
    sim_threshold:
        Minimum cosine similarity for a pair to be kept.  Pairs below
        this value are discarded before NLI inference.
        Default ``0.3``.  Set to ``0.0`` to disable pruning.

    Examples
    --------
    >>> builder = PairBuilder(sim_threshold=0.3)
    >>> pairs = builder.build(chunks=["doc A", "doc B", "doc C"])
    >>> len(pairs)
    3  # C(3,2)
    """

    def __init__(self, sim_threshold: float = 0.3) -> None:
        """Initialise with a cosine similarity pruning threshold."""
        if not (0.0 <= sim_threshold <= 1.0):
            msg = f"sim_threshold must be in [0, 1], got {sim_threshold}"
            raise ValueError(msg)
        self._threshold = sim_threshold
        logger.info("PairBuilder sim_threshold=%.2f", sim_threshold)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        chunks: list[str],
        embeddings: list[list[float]] | None = None,
    ) -> list[ChunkPair]:
        """Generate all C(K,2) pairs, pruned by cosine similarity.

        Parameters
        ----------
        chunks:
            List of K chunk texts.
        embeddings:
            Optional pre-computed embeddings aligned with *chunks*.
            When provided, pairs whose cosine similarity is below
            ``sim_threshold`` are discarded.

        Returns
        -------
        list[ChunkPair]
            Unique ordered pairs ``(i, j)`` where ``i < j``, sorted by
            ``(i, j)``.  Pairs are filtered when embeddings are present.
        """
        k = len(chunks)
        if k < 2:
            logger.debug("fewer than 2 chunks; no pairs generated")
            return []

        all_pairs: list[ChunkPair] = []
        for i in range(k):
            for j in range(i + 1, k):
                sim: float | None = None
                if embeddings is not None:
                    sim = self._cosine(embeddings[i], embeddings[j])
                    if sim < self._threshold:
                        logger.debug(
                            "pruned pair (%d, %d) sim=%.4f < threshold=%.2f",
                            i,
                            j,
                            sim,
                            self._threshold,
                        )
                        continue
                all_pairs.append(ChunkPair(i=i, j=j, similarity=sim))

        logger.info(
            "built pairs k=%d total_possible=%d kept=%d",
            k,
            k * (k - 1) // 2,
            len(all_pairs),
        )
        return all_pairs

    def expected_pairs(self, k: int) -> int:
        """Return the number of C(K,2) pairs without pruning.

        Parameters
        ----------
        k:
            Number of chunks.

        Returns
        -------
        int
            ``k*(k-1)//2``
        """
        return k * (k - 1) // 2

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors.

        Returns 0.0 when either vector has zero norm (safe default).
        """
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)
