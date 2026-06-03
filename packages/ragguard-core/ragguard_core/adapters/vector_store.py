"""VectorStoreAdapter — abstract base class for vector store integrations.

Concrete implementations (e.g. ChromaDB) must subclass this ABC and
implement all abstract methods.  This enforces dependency inversion: the
RAGGuard pipeline depends on this interface, not on any specific backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class VectorStoreAdapter(ABC):
    """Abstract interface for vector store backends.

    All concrete adapters must honour this contract so the core pipeline
    remains decoupled from the underlying storage technology.
    """

    @abstractmethod
    async def upsert(
        self,
        collection: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Insert or update documents in the vector store.

        Parameters
        ----------
        collection:
            Target collection / namespace name.
        ids:
            Unique identifiers for each document.
        documents:
            Raw text of each document.
        metadatas:
            Arbitrary metadata dicts aligned with *documents*.
        embeddings:
            Pre-computed embeddings; computed by the adapter when ``None``.
        """

    @abstractmethod
    async def query(
        self,
        collection: str,
        query_texts: list[str],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-k nearest neighbours for each query.

        Parameters
        ----------
        collection:
            Source collection / namespace name.
        query_texts:
            One or more natural-language query strings.
        n_results:
            Maximum number of results to return per query.
        where:
            Optional metadata filter expression.

        Returns
        -------
        list[dict[str, Any]]
            One result dict per query, each containing at minimum the keys
            ``ids``, ``documents``, ``distances``, and ``metadatas``.
        """

    @abstractmethod
    async def delete(self, collection: str, ids: list[str]) -> None:
        """Delete documents by ID from the vector store.

        Parameters
        ----------
        collection:
            Target collection / namespace name.
        ids:
            IDs of the documents to remove.
        """

    @abstractmethod
    async def health(self) -> bool:
        """Return ``True`` if the underlying store is reachable.

        Returns
        -------
        bool
            ``True`` when healthy, ``False`` when the store is unavailable.
        """
