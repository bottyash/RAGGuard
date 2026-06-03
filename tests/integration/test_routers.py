"""Integration tests for POST /query and GET /config endpoints.

Uses FastAPI TestClient — no live services required.

Covers:
- POST /query: 200 response, envelope shape
- POST /query: data.answer non-empty
- POST /query: data.ranked_chunks count
- POST /query: data.conflict_pairs is a list
- POST /query: data.verify_results is a list
- POST /query: meta.latency_ms present
- POST /query: meta.stage_latency_ms has all 4 keys
- POST /query: custom PipelineConfig respected (top_k)
- POST /query: zero chunks handled with warning
- POST /query: validation errors (missing query)
- GET /config: 200 response, envelope shape
- GET /config: data.pipeline_defaults present
- GET /config: data.engines has all 4 engines
- GET /config: data.settings present, no secrets
- GET /config: meta.overridable_fields non-empty
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from ragguard.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


THREE_CHUNKS = [
    {
        "id": "c1",
        "document": "The Earth orbits the Sun.",
        "metadata": {},
        "distance": 0.1,
    },
    {
        "id": "c2",
        "document": "The Sun orbits the Earth.",
        "metadata": {},
        "distance": 0.2,
    },
    {
        "id": "c3",
        "document": "Dogs are mammals.",
        "metadata": {},
        "distance": 0.3,
    },
]


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------


class TestQueryEndpoint:
    def test_status_200(self, client: TestClient) -> None:
        resp = client.post(
            "/query", json={"query": "What orbits what?", "chunks": THREE_CHUNKS}
        )
        assert resp.status_code == 200

    def test_envelope_shape(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert set(body.keys()) == {"data", "meta", "warnings"}

    def test_data_has_required_keys(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert "query" in body["data"]
        assert "answer" in body["data"]
        assert "conflicts_injected" in body["data"]
        assert "ranked_chunks" in body["data"]
        assert "conflict_pairs" in body["data"]
        assert "verify_results" in body["data"]

    def test_answer_non_empty(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert len(body["data"]["answer"]) > 0

    def test_query_preserved(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "special-query-abc", "chunks": THREE_CHUNKS}
        ).json()
        assert body["data"]["query"] == "special-query-abc"

    def test_ranked_chunks_list(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert isinstance(body["data"]["ranked_chunks"], list)

    def test_ranked_chunk_fields(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        if body["data"]["ranked_chunks"]:
            rc = body["data"]["ranked_chunks"][0]
            assert "id" in rc
            assert "document" in rc
            assert "final_score" in rc

    def test_conflict_pairs_list(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert isinstance(body["data"]["conflict_pairs"], list)

    def test_verify_results_list(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert isinstance(body["data"]["verify_results"], list)

    def test_meta_latency_ms(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert "latency_ms" in body["meta"]
        assert body["meta"]["latency_ms"] >= 0.0

    def test_meta_stage_latency_all_keys(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        stage = body["meta"]["stage_latency_ms"]
        assert set(stage.keys()) == {"chronos", "concord", "llm", "verify"}

    def test_top_k_config_respected(self, client: TestClient) -> None:
        body = client.post(
            "/query",
            json={
                "query": "Q",
                "chunks": THREE_CHUNKS,
                "config": {"top_k": 1},
            },
        ).json()
        assert len(body["data"]["ranked_chunks"]) <= 1

    def test_zero_chunks_warning(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": []}
        ).json()
        assert len(body["warnings"]) > 0
        assert body["data"]["ranked_chunks"] == []

    def test_warnings_is_list(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"query": "Q", "chunks": THREE_CHUNKS}
        ).json()
        assert isinstance(body["warnings"], list)


class TestQueryValidation:
    def test_missing_query_returns_422(self, client: TestClient) -> None:
        resp = client.post("/query", json={"chunks": THREE_CHUNKS})
        assert resp.status_code == 422

    def test_empty_query_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/query", json={"query": "", "chunks": THREE_CHUNKS}
        )
        assert resp.status_code == 422

    def test_missing_chunks_returns_422(self, client: TestClient) -> None:
        resp = client.post("/query", json={"query": "Q"})
        assert resp.status_code == 422

    def test_invalid_config_top_k_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/query",
            json={"query": "Q", "chunks": [], "config": {"top_k": 0}},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /config
# ---------------------------------------------------------------------------


class TestConfigEndpoint:
    def test_status_200(self, client: TestClient) -> None:
        resp = client.get("/config")
        assert resp.status_code == 200

    def test_envelope_shape(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert set(body.keys()) == {"data", "meta", "warnings"}

    def test_data_has_pipeline_defaults(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert "pipeline_defaults" in body["data"]

    def test_data_has_engines(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert "engines" in body["data"]
        engines = body["data"]["engines"]
        assert "chronos" in engines
        assert "concord" in engines
        assert "verify" in engines
        assert "llm" in engines

    def test_data_has_settings(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert "settings" in body["data"]

    def test_settings_no_api_key(self, client: TestClient) -> None:
        body = client.get("/config").json()
        settings = body["data"]["settings"]
        assert "mistral_api_key" not in settings

    def test_settings_has_app_name(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert "app_name" in body["data"]["settings"]

    def test_meta_overridable_fields_non_empty(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert len(body["meta"]["overridable_fields"]) > 0

    def test_pipeline_defaults_has_top_k(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert "top_k" in body["data"]["pipeline_defaults"]

    def test_engine_labels_present(self, client: TestClient) -> None:
        body = client.get("/config").json()
        concord = body["data"]["engines"]["concord"]
        assert "labels" in concord
        assert "CONTRADICT" in concord["labels"]

    def test_warnings_empty(self, client: TestClient) -> None:
        body = client.get("/config").json()
        assert body["warnings"] == []
