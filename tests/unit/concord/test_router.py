"""Unit tests for POST /contradict and GET /contradict/jobs/{job_id}.

Uses FastAPI TestClient — no live server or model weights needed.

Covers:
- Sync mode: 200 response, envelope shape, total_pairs count
- Sync mode: flagged_pairs contain only CONTRADICT / PARTIAL_CONFLICT
- Async mode: 200 response with job_id and status=pending
- Job polling: GET /contradict/jobs/{job_id} returns done status
- Chunk count validation (< 2 chunks returns warning)
- Response envelope always has data / meta / warnings keys
- meta contains expected fields (mode, sim_threshold, latency_ms)
- Unknown job_id returns not_found status
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from ragguard.main import app
from ragguard_concord.pairs import ChunkPair
from ragguard_concord.tagger import ConflictLabel, TaggedResult
from ragguard_core.backends.nli import NLILabel


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


CHUNKS_3 = ["The cat sat.", "The cat stood.", "Dogs are mammals."]


class TestContradictSync:
    def test_status_200(self, client: TestClient) -> None:
        resp = client.post("/contradict", json={"chunks": CHUNKS_3})
        assert resp.status_code == 200

    def test_envelope_keys(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert set(body.keys()) == {"data", "meta", "warnings"}

    def test_data_keys(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert "total_pairs" in body["data"]
        assert "flagged_pairs" in body["data"]

    def test_total_pairs_c_k_2(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        # Stub backend returns NEUTRAL → 0 flagged, but 3 pairs evaluated
        assert body["data"]["total_pairs"] == 3

    def test_flagged_pairs_is_list(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert isinstance(body["data"]["flagged_pairs"], list)

    def test_meta_mode_sync(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert body["meta"]["mode"] == "sync"

    def test_meta_has_latency_ms(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert "latency_ms" in body["meta"]

    def test_meta_sim_threshold_default(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert body["meta"]["sim_threshold"] == 0.3

    def test_warnings_empty_by_default(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": CHUNKS_3}).json()
        assert body["warnings"] == []

    def test_custom_thresholds_in_meta(self, client: TestClient) -> None:
        payload = {
            "chunks": CHUNKS_3,
            "sim_threshold": 0.5,
            "contradict_threshold": 0.6,
            "partial_conflict_ceiling": 0.9,
        }
        body = client.post("/contradict", json=payload).json()
        assert body["meta"]["sim_threshold"] == 0.5
        assert body["meta"]["contradict_threshold"] == 0.6
        assert body["meta"]["partial_conflict_ceiling"] == 0.9


class TestContradictFlagging:
    def _flagged_result(self, label: ConflictLabel) -> TaggedResult:
        return TaggedResult(
            pair=ChunkPair(i=0, j=1),
            chunk_i="A",
            chunk_j="B",
            label=label,
            nli_label=NLILabel.CONTRADICTION,
            score=0.92,
        )

    def test_contradict_label_appears_in_flagged(self, client: TestClient) -> None:
        results = [self._flagged_result(ConflictLabel.CONTRADICT)]
        with patch(
            "ragguard_concord.router._run_pipeline",
            return_value=(results, 5.0),
        ):
            body = client.post(
                "/contradict", json={"chunks": ["A", "B"]}
            ).json()
        assert len(body["data"]["flagged_pairs"]) == 1
        assert body["data"]["flagged_pairs"][0]["label"] == "CONTRADICT"

    def test_partial_conflict_label_appears_in_flagged(
        self, client: TestClient
    ) -> None:
        results = [self._flagged_result(ConflictLabel.PARTIAL_CONFLICT)]
        with patch(
            "ragguard_concord.router._run_pipeline",
            return_value=(results, 5.0),
        ):
            body = client.post(
                "/contradict", json={"chunks": ["A", "B"]}
            ).json()
        assert body["data"]["flagged_pairs"][0]["label"] == "PARTIAL_CONFLICT"

    def test_neutral_not_in_flagged(self, client: TestClient) -> None:
        results = [self._flagged_result(ConflictLabel.NEUTRAL)]
        with patch(
            "ragguard_concord.router._run_pipeline",
            return_value=(results, 5.0),
        ):
            body = client.post(
                "/contradict", json={"chunks": ["A", "B"]}
            ).json()
        assert body["data"]["flagged_pairs"] == []

    def test_flagged_pair_has_expected_fields(self, client: TestClient) -> None:
        results = [self._flagged_result(ConflictLabel.CONTRADICT)]
        with patch(
            "ragguard_concord.router._run_pipeline",
            return_value=(results, 5.0),
        ):
            body = client.post(
                "/contradict", json={"chunks": ["A", "B"]}
            ).json()
        fp = body["data"]["flagged_pairs"][0]
        assert "chunk_i_index" in fp
        assert "chunk_j_index" in fp
        assert "chunk_i" in fp
        assert "chunk_j" in fp
        assert "label" in fp
        assert "score" in fp


class TestContradictAsync:
    def test_async_mode_returns_job_id(self, client: TestClient) -> None:
        body = client.post(
            "/contradict?mode=async", json={"chunks": CHUNKS_3}
        ).json()
        assert "job_id" in body["data"]
        assert body["data"]["status"] == "pending"

    def test_async_meta_mode_async(self, client: TestClient) -> None:
        body = client.post(
            "/contradict?mode=async", json={"chunks": CHUNKS_3}
        ).json()
        assert body["meta"]["mode"] == "async"

    def test_async_job_poll_unknown_returns_not_found(
        self, client: TestClient
    ) -> None:
        body = client.get("/contradict/jobs/nonexistent-id").json()
        assert body["data"]["status"] == "not_found"
        assert "Job ID not found" in body["warnings"][0]

    def test_async_job_poll_pending(self, client: TestClient) -> None:
        # Submit async job
        resp = client.post(
            "/contradict?mode=async", json={"chunks": CHUNKS_3}
        ).json()
        job_id = resp["data"]["job_id"]

        # Immediately poll — likely still pending or done (stub is fast)
        poll = client.get(f"/contradict/jobs/{job_id}").json()
        assert poll["data"]["status"] in {"pending", "done"}
        assert poll["data"]["job_id"] == job_id


class TestEdgeCases:
    def test_single_chunk_warning(self, client: TestClient) -> None:
        body = client.post("/contradict", json={"chunks": ["only one"]}).json()
        assert body["data"]["total_pairs"] == 0
        assert len(body["warnings"]) > 0

    def test_invalid_mode_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/contradict?mode=invalid", json={"chunks": CHUNKS_3}
        )
        assert resp.status_code == 422

    def test_missing_chunks_returns_422(self, client: TestClient) -> None:
        resp = client.post("/contradict", json={})
        assert resp.status_code == 422
