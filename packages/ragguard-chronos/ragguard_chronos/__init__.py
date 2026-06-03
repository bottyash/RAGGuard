"""ragguard-chronos — Temporal Decay Engine.

Re-ranks RAG retrieved chunks by blending semantic similarity with a
time-based recency score computed via exponential half-life decay.

Public surface::

    from ragguard_chronos import DecayScorer, EvergreenFilter, ChromaAdapter
    from ragguard_chronos import DecayConfig, RankedChunk

Formula::

    score = α × semantic_similarity + β × recency(t)
    recency(t) = 0.5 ^ (days_old / halflife_days)
"""

from ragguard_chronos.chroma import ChromaAdapter
from ragguard_chronos.filter import EvergreenFilter
from ragguard_chronos.scorer import DecayConfig, DecayScorer, RankedChunk

__all__: list[str] = [
    "ChromaAdapter",
    "DecayConfig",
    "DecayScorer",
    "EvergreenFilter",
    "RankedChunk",
]
__version__: str = "0.1.0"
