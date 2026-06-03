"""ragguard-concord — public package surface.

Re-exports the primary types for consumer use::

    from ragguard_concord import ConflictTagger, PairBuilder, ConflictLabel
    from ragguard_concord import TaggedResult, ChunkPair
    from ragguard_concord.nli.deberta import DeBERTaBackend
    from ragguard_concord.nli.mistral import MistralBackend
"""

from ragguard_concord.pairs import ChunkPair, PairBuilder
from ragguard_concord.tagger import ConflictLabel, ConflictTagger, TaggedResult

__all__: list[str] = [
    "ChunkPair",
    "ConflictLabel",
    "ConflictTagger",
    "PairBuilder",
    "TaggedResult",
]
__version__: str = "0.1.0"
