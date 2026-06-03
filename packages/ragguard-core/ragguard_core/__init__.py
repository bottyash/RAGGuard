"""ragguard-core — public package surface.

Re-exports the primary abstractions so consumers can use:
    from ragguard_core import VectorStoreAdapter, NLIBackend, Settings
"""

from ragguard_core.adapters.vector_store import VectorStoreAdapter
from ragguard_core.backends.nli import NLIBackend
from ragguard_core.config import Settings

__all__: list[str] = ["VectorStoreAdapter", "NLIBackend", "Settings"]
__version__: str = "0.1.0"
