"""Unit tests for ragguard_chronos.chroma (ChromaAdapter).

ChromaDB is not available in unit tests — the HTTP client is mocked
entirely so these tests run offline and fast.

Covers:
- upsert calls the correct Chroma collection method
- query returns the normalised list-of-dicts result format
- delete calls collection.delete with correct IDs
- health returns True/False based on heartbeat success/failure
- Lazy client creation (client is created once)
- Metadata filter (where) forwarded to Chroma query
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from ragguard_chronos.chroma import ChromaAdapter
from ragguard_core.config import Settings


def _make_adapter() -> ChromaAdapter:
    """Return a ChromaAdapter with test settings."""
    settings = Settings(
        chroma_host="localhost",
        chroma_port=8001,
        chroma_collection="test-col",
    )
    return ChromaAdapter(settings)


def _mock_client(collection_mock: MagicMock) -> MagicMock:
    client = MagicMock()
    client.get_or_create_collection.return_value = collection_mock
    client.heartbeat.return_value = {"nanosecond heartbeat": 1}
    return client


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------


class TestUpsert:
    @pytest.mark.asyncio
    async def test_upsert_calls_collection_upsert(self) -> None:
        col = MagicMock()
        client = _mock_client(col)
        adapter = _make_adapter()
        adapter._client = client

        await adapter.upsert(
            collection="test-col",
            ids=["1", "2"],
            documents=["doc a", "doc b"],
            metadatas=[{"k": "v"}, {}],
        )
        col.upsert.assert_called_once()
        call_kwargs = col.upsert.call_args.kwargs
        assert call_kwargs["ids"] == ["1", "2"]
        assert "embeddings" not in call_kwargs

    @pytest.mark.asyncio
    async def test_upsert_with_embeddings(self) -> None:
        col = MagicMock()
        adapter = _make_adapter()
        adapter._client = _mock_client(col)

        await adapter.upsert(
            collection="col",
            ids=["1"],
            documents=["d"],
            metadatas=[{}],
            embeddings=[[0.1, 0.2, 0.3]],
        )
        call_kwargs = col.upsert.call_args.kwargs
        assert "embeddings" in call_kwargs


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


class TestQuery:
    @pytest.mark.asyncio
    async def test_query_returns_normalised_list(self) -> None:
        col = MagicMock()
        col.query.return_value = {
            "ids": [["id1", "id2"]],
            "documents": [["doc1", "doc2"]],
            "metadatas": [[{"a": 1}, {}]],
            "distances": [[0.1, 0.4]],
        }
        adapter = _make_adapter()
        adapter._client = _mock_client(col)

        results = await adapter.query("col", ["what is rag?"], n_results=2)

        assert len(results) == 1
        assert results[0]["ids"] == ["id1", "id2"]
        assert results[0]["documents"] == ["doc1", "doc2"]
        assert results[0]["distances"] == [0.1, 0.4]

    @pytest.mark.asyncio
    async def test_query_forwarded_where_filter(self) -> None:
        col = MagicMock()
        col.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]
        }
        adapter = _make_adapter()
        adapter._client = _mock_client(col)

        await adapter.query("col", ["q"], where={"category": "science"})
        call_kwargs = col.query.call_args.kwargs
        assert call_kwargs["where"] == {"category": "science"}

    @pytest.mark.asyncio
    async def test_query_no_where_not_in_call(self) -> None:
        col = MagicMock()
        col.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]
        }
        adapter = _make_adapter()
        adapter._client = _mock_client(col)

        await adapter.query("col", ["q"])
        call_kwargs = col.query.call_args.kwargs
        assert "where" not in call_kwargs

    @pytest.mark.asyncio
    async def test_query_multiple_texts_returns_multiple_results(self) -> None:
        col = MagicMock()
        col.query.return_value = {
            "ids": [["a"], ["b"]],
            "documents": [["docA"], ["docB"]],
            "metadatas": [[{}], [{}]],
            "distances": [[0.1], [0.2]],
        }
        adapter = _make_adapter()
        adapter._client = _mock_client(col)

        results = await adapter.query("col", ["q1", "q2"])
        assert len(results) == 2
        assert results[0]["ids"] == ["a"]
        assert results[1]["ids"] == ["b"]


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestDelete:
    @pytest.mark.asyncio
    async def test_delete_calls_collection_delete(self) -> None:
        col = MagicMock()
        adapter = _make_adapter()
        adapter._client = _mock_client(col)

        await adapter.delete("col", ["id1", "id2"])
        col.delete.assert_called_once_with(ids=["id1", "id2"])


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_true_when_heartbeat_succeeds(self) -> None:
        col = MagicMock()
        client = _mock_client(col)
        adapter = _make_adapter()
        adapter._client = client

        result = await adapter.health()
        assert result is True

    @pytest.mark.asyncio
    async def test_health_false_when_heartbeat_raises(self) -> None:
        client = MagicMock()
        client.heartbeat.side_effect = ConnectionRefusedError("no server")
        adapter = _make_adapter()
        adapter._client = client

        result = await adapter.health()
        assert result is False


# ---------------------------------------------------------------------------
# Lazy client creation
# ---------------------------------------------------------------------------


class TestLazyClient:
    def test_client_not_created_on_init(self) -> None:
        adapter = _make_adapter()
        assert adapter._client is None

    @pytest.mark.asyncio
    async def test_client_created_on_first_call(self) -> None:
        col = MagicMock()
        col.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]
        }
        mock_client = _mock_client(col)

        adapter = _make_adapter()
        with patch(
            "ragguard_chronos.chroma._get_chroma_client",
            return_value=mock_client,
        ):
            await adapter.query("col", ["q"])
        assert adapter._client is mock_client
