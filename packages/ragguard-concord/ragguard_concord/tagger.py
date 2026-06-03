"""Concord ConflictTagger — NLI-powered contradiction tagging.

The :class:`ConflictTagger` orchestrates the full contradiction detection
pipeline:

1. Build C(K,2) chunk pairs via :class:`~ragguard_concord.pairs.PairBuilder`.
2. Run NLI inference on every pair via an
   :class:`~ragguard_core.backends.nli.NLIBackend`.
3. Apply the ``PARTIAL_CONFLICT`` upgrade rule.
4. Return :class:`TaggedResult` objects for all conflicting pairs.

Labels
------
======================  ===================================================
Label                   Semantics
======================  ===================================================
``ENTAIL``              Hypothesis is entailed by premise
``NEUTRAL``             No meaningful relationship
``CONTRADICT``          Clear contradiction detected
``PARTIAL_CONFLICT``    Contradiction score close to threshold — ambiguous
======================  ===================================================

The ``PARTIAL_CONFLICT`` label is assigned when the NLI model returns
``CONTRADICTION`` but with a confidence score in ``[threshold, upper_bound]``
(i.e. confident enough to flag but below the *certain* contradiction
ceiling).  Both thresholds are configurable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction

from ragguard_concord.pairs import ChunkPair, PairBuilder

logger = logging.getLogger("ragguard.concord.tagger")


# ---------------------------------------------------------------------------
# Output labels
# ---------------------------------------------------------------------------


class ConflictLabel(StrEnum):
    """Extended conflict label set used by Concord.

    Attributes
    ----------
    ENTAIL:
        One chunk entails the other.
    NEUTRAL:
        No meaningful relationship.
    CONTRADICT:
        Clear contradiction (high-confidence NLI CONTRADICTION).
    PARTIAL_CONFLICT:
        Ambiguous conflict — contradiction score is moderate.
    """

    ENTAIL = "ENTAIL"
    NEUTRAL = "NEUTRAL"
    CONTRADICT = "CONTRADICT"
    PARTIAL_CONFLICT = "PARTIAL_CONFLICT"


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class TaggedResult:
    """Tagging result for a single chunk pair.

    Attributes
    ----------
    pair:
        The :class:`~ragguard_concord.pairs.ChunkPair` that was evaluated.
    chunk_i:
        Text of chunk ``pair.i``.
    chunk_j:
        Text of chunk ``pair.j``.
    label:
        Assigned :class:`ConflictLabel`.
    nli_label:
        Raw :class:`~ragguard_core.backends.nli.NLILabel` from the model.
    score:
        Confidence score of the raw NLI label.
    metadata_i:
        Metadata for chunk ``pair.i`` (pass-through).
    metadata_j:
        Metadata for chunk ``pair.j`` (pass-through).
    """

    pair: ChunkPair
    chunk_i: str
    chunk_j: str
    label: ConflictLabel
    nli_label: NLILabel
    score: float
    metadata_i: dict[str, Any] = field(default_factory=dict)
    metadata_j: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ConflictTagger
# ---------------------------------------------------------------------------


class ConflictTagger:
    """Contradiction detector driven by an NLIBackend.

    Uses :class:`~ragguard_core.backends.nli.NLIBackend` for inference.

    Parameters
    ----------
    backend:
        NLI backend instance.  Any :class:`~ragguard_core.backends.nli.NLIBackend`
        implementation is accepted (DeBERTa, Mistral, or a stub).
    sim_threshold:
        Cosine similarity threshold forwarded to
        :class:`~ragguard_concord.pairs.PairBuilder`.
        Pairs below this value are skipped.
    contradict_threshold:
        Minimum NLI confidence for a pair to be promoted from NEUTRAL to
        CONTRADICT / PARTIAL_CONFLICT.  Default ``0.5``.
    partial_conflict_ceiling:
        Contradiction score must be *below* this value to be labelled
        ``PARTIAL_CONFLICT`` instead of ``CONTRADICT``.  Default ``0.85``.

    Examples
    --------
    >>> tagger = ConflictTagger(backend=my_backend)
    >>> results = await tagger.tag(chunks=["A", "B", "C"])
    """

    def __init__(
        self,
        backend: NLIBackend,
        sim_threshold: float = 0.3,
        contradict_threshold: float = 0.5,
        partial_conflict_ceiling: float = 0.85,
    ) -> None:
        """Initialise the tagger."""
        self._backend = backend
        self._pair_builder = PairBuilder(sim_threshold=sim_threshold)
        self._contradict_threshold = contradict_threshold
        self._partial_ceiling = partial_conflict_ceiling
        logger.info(
            "ConflictTagger contradict_threshold=%.2f partial_ceiling=%.2f",
            contradict_threshold,
            partial_conflict_ceiling,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def tag(
        self,
        chunks: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        embeddings: list[list[float]] | None = None,
        *,
        batch: bool = True,
    ) -> list[TaggedResult]:
        """Detect contradictions across all chunk pairs.

        Parameters
        ----------
        chunks:
            Retrieved text chunks to analyse.
        metadatas:
            Optional metadata dicts aligned with *chunks*.
        embeddings:
            Optional embeddings for cosine pruning.
        batch:
            When ``True`` (default), use :meth:`~NLIBackend.predict_batch`
            for a single forward pass.  When ``False``, call
            :meth:`~NLIBackend.predict` sequentially (useful for debugging).

        Returns
        -------
        list[TaggedResult]
            Results for **all** evaluated pairs, including NEUTRAL ones.
            Consumers can filter on ``result.label`` as needed.
        """
        meta = metadatas or [{} for _ in chunks]
        pairs = self._pair_builder.build(chunks, embeddings=embeddings)
        if not pairs:
            return []

        if batch:
            predictions = await self._batch_infer(chunks, pairs)
        else:
            predictions = await self._sequential_infer(chunks, pairs)

        results: list[TaggedResult] = []
        for pair, pred in zip(pairs, predictions):
            label = self._assign_label(pred)
            results.append(
                TaggedResult(
                    pair=pair,
                    chunk_i=chunks[pair.i],
                    chunk_j=chunks[pair.j],
                    label=label,
                    nli_label=pred.label,
                    score=pred.score,
                    metadata_i=meta[pair.i],
                    metadata_j=meta[pair.j],
                )
            )
            logger.debug(
                "pair (%d,%d) nli=%s score=%.4f → %s",
                pair.i,
                pair.j,
                pred.label,
                pred.score,
                label,
            )
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _batch_infer(
        self, chunks: list[str], pairs: list[ChunkPair]
    ) -> list[NLIPrediction]:
        """Run all pairs through ``predict_batch`` in one call."""
        pair_texts = [(chunks[p.i], chunks[p.j]) for p in pairs]
        return await self._backend.predict_batch(pair_texts)

    async def _sequential_infer(
        self, chunks: list[str], pairs: list[ChunkPair]
    ) -> list[NLIPrediction]:
        """Run pairs sequentially through ``predict``."""
        return [
            await self._backend.predict(chunks[p.i], chunks[p.j])
            for p in pairs
        ]

    def _assign_label(self, pred: NLIPrediction) -> ConflictLabel:
        """Map an NLI prediction to a :class:`ConflictLabel`.

        Rules
        -----
        * ``ENTAILMENT`` → ``ENTAIL``
        * ``NEUTRAL``    → ``NEUTRAL``
        * ``CONTRADICTION`` with score ≥ ``partial_conflict_ceiling``
          → ``CONTRADICT``
        * ``CONTRADICTION`` with ``contradict_threshold`` ≤ score
          < ``partial_conflict_ceiling`` → ``PARTIAL_CONFLICT``
        * ``CONTRADICTION`` with score < ``contradict_threshold``
          → ``NEUTRAL``  (below detection threshold)
        """
        if pred.label == NLILabel.ENTAILMENT:
            return ConflictLabel.ENTAIL
        if pred.label == NLILabel.NEUTRAL:
            return ConflictLabel.NEUTRAL
        # CONTRADICTION branch
        if pred.score >= self._partial_ceiling:
            return ConflictLabel.CONTRADICT
        if pred.score >= self._contradict_threshold:
            return ConflictLabel.PARTIAL_CONFLICT
        return ConflictLabel.NEUTRAL
