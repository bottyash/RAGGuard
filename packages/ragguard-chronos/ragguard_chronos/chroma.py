"""Chronos ChromaAdapter — concrete VectorStoreAdapter for ChromaDB.

Implements :class:`ragguard_core.adapters.vector_store.VectorStoreAdapter`
using the ChromaDB HTTP client.  All methods are async; blocking Chroma
client calls are executed in the default thread-pool executor so the
event loop is never blocked.

Configuration is sourced from :class:`ragguard_core.config.Settings`:

* ``chroma_host`` — hostname of the ChromaDB service
* ``chroma_port`` — port of the ChromaDB service
* ``chroma_collection`` — default collection name

Usage::

    adapter = ChromaAdapter()
    results = await adapter.query("my-collection", ["What is RAG?"])
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from functools import partial
from typing import Any

from ragguard_core.adapters.vector_store import VectorStoreAdapter
from ragguard_core.config import Settings

logger = logging.getLogger("ragguard.chronos.chroma")


def _get_chroma_client(host: str, port: int) -> Any:
    """Lazily import and construct a Chroma HTTP client.

    Importing at call-time keeps the package importable even when
    ``chromadb`` is not installed (e.g. during unit tests that mock the
    adapter).
    """
    import chromadb  # noqa: PLC0415

    return chromadb.HttpClient(host=host, port=port)


class ChromaAdapter(VectorStoreAdapter):
    """ChromaDB-backed implementation of :class:`VectorStoreAdapter`.

    Parameters
    ----------
    settings:
        Optional :class:`~ragguard_core.config.Settings` instance.
        Constructed from the environment when omitted.

    Notes
    -----
    * The Chroma HTTP client is created lazily on first use so the
      adapter can be instantiated without a live Chroma server (useful
      in testing with a mock).
    * All blocking I/O is off-loaded to ``asyncio``'s default thread-pool
      executor so the event loop is not blocked.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialise the adapter from settings."""
        self._settings = settings or Settings()
        self._client: Any | None = None
        logger.info(
            "ChromaAdapter configured host=%s port=%d",
            self._settings.chroma_host,
            self._settings.chroma_port,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        """Return (and lazily create) the Chroma HTTP client."""
        if self._client is None:
            self._client = _get_chroma_client(
                self._settings.chroma_host,
                self._settings.chroma_port,
            )
        return self._client

    async def _run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a blocking callable in the thread-pool executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(fn, *args, **kwargs))

    # ------------------------------------------------------------------
    # VectorStoreAdapter implementation
    # ------------------------------------------------------------------

    async def upsert(
        self,
        collection: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Insert or update documents in a ChromaDB collection.

        Parameters
        ----------
        collection:
            Target ChromaDB collection name.
        ids:
            Unique identifiers aligned with *documents*.
        documents:
            Raw text chunks.
        metadatas:
            Metadata dicts aligned with *documents*.
        embeddings:
            Pre-computed embeddings; Chroma computes them when ``None``.
        """

        def _upsert() -> None:
            client = self._get_client()
            col = client.get_or_create_collection(collection)
            kwargs: dict[str, Any] = {
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
            }
            if embeddings is not None:
                kwargs["embeddings"] = embeddings
            col.upsert(**kwargs)

        await self._run(_upsert)
        logger.info(
            "upserted collection=%s count=%d", collection, len(ids)
        )

    async def query(
        self,
        collection: str,
        query_texts: list[str],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query the nearest neighbours from a ChromaDB collection.

        Parameters
        ----------
        collection:
            Source ChromaDB collection name.
        query_texts:
            One or more query strings.
        n_results:
            Maximum results per query.
        where:
            Optional Chroma metadata filter.

        Returns
        -------
        list[dict[str, Any]]
            Chroma query result dicts, one per query text, each containing
            ``ids``, ``documents``, ``distances``, and ``metadatas`` keys.
        """

        def _query() -> dict[str, Any]:
            client = self._get_client()
            col = client.get_or_create_collection(collection)
            kwargs: dict[str, Any] = {
                "query_texts": query_texts,
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            return col.query(**kwargs)

        raw = await self._run(_query)
        # Chroma returns parallel lists; pivot into one dict per query.
        results: list[dict[str, Any]] = []
        for i in range(len(query_texts)):
            results.append(
                {
                    "ids": (raw.get("ids") or [[]])[i],
                    "documents": (raw.get("documents") or [[]])[i],
                    "metadatas": (raw.get("metadatas") or [[]])[i],
                    "distances": (raw.get("distances") or [[]])[i],
                }
            )
        logger.info(
            "queried collection=%s queries=%d n_results=%d",
            collection,
            len(query_texts),
            n_results,
        )
        return results

    async def delete(self, collection: str, ids: list[str]) -> None:
        """Delete documents by ID from a ChromaDB collection.

        Parameters
        ----------
        collection:
            Target ChromaDB collection name.
        ids:
            IDs to delete.
        """

        def _delete() -> None:
            client = self._get_client()
            col = client.get_or_create_collection(collection)
            col.delete(ids=ids)

        await self._run(_delete)
        logger.info(
            "deleted collection=%s count=%d", collection, len(ids)
        )

    async def health(self) -> bool:
        """Return ``True`` if the ChromaDB service is reachable.

        Returns
        -------
        bool
            ``True`` when the heartbeat endpoint responds successfully.
        """

        def _heartbeat() -> bool:
            try:
                client = self._get_client()
                client.heartbeat()
                return True
            except Exception:  # noqa: BLE001
                return False

        result: bool = await self._run(_heartbeat)
        logger.info("chroma health=%s", result)
        return result
