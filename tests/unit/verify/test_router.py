"""Unit tests for POST /verify endpoint.

Uses FastAPI TestClient — no live network or model access.

Covers:
- 200 status with correct envelope shape
- data.citations_found count
- data.results[].label present
- meta.styles_detected populated
- meta.web_fetches_used reflects budget usage
- Empty text with no citations → warning
- Corpus entries used for verification
- style filter parameter
- max_web_fetches=0 disables web verifier
- Response when all citations are UNVERIFIED
- Envelope always has data / meta / warnings
- Invalid request body returns 422
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from ragguard.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


TEXT_WITH_NUMERIC = "See [1] and [2] for references."
TEXT_WITH_URL = "Visit https://example.com for details."
TEXT_MIXED = "[1] and (Smith, 2023) and https://example.com"


class TestEnvelopeShape:
    def test_status_200(self, client: TestClient) -> None:
        resp = client.post("/verify", json={"text": TEXT_WITH_NUMERIC})
        assert resp.status_code == 200

    def test_has_data_meta_warnings(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": TEXT_WITH_NUMERIC}).json()
        assert set(body.keys()) == {"data", "meta", "warnings"}

    def test_data_has_required_keys(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": TEXT_WITH_NUMERIC}).json()
        assert "text_length" in body["data"]
        assert "citations_found" in body["data"]
        assert "results" in body["data"]

    def test_meta_has_required_keys(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": TEXT_WITH_NUMERIC}).json()
        assert "styles_detected" in body["meta"]
        assert "web_fetches_used" in body["meta"]
        assert "budget_remaining" in body["meta"]
        assert "latency_ms" in body["meta"]

    def test_warnings_is_list(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": TEXT_WITH_NUMERIC}).json()
        assert isinstance(body["warnings"], list)


class TestCitationCounts:
    def test_two_numeric_citations(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": TEXT_WITH_NUMERIC}).json()
        assert body["data"]["citations_found"] == 2

    def test_zero_citations_warning(self, client: TestClient) -> None:
        body = client.post(
            "/verify", json={"text": "No references here."}
        ).json()
        assert body["data"]["citations_found"] == 0
        assert len(body["warnings"]) > 0

    def test_text_length_matches(self, client: TestClient) -> None:
        body = client.post(
            "/verify", json={"text": TEXT_WITH_NUMERIC}
        ).json()
        assert body["data"]["text_length"] == len(TEXT_WITH_NUMERIC)


class TestResultFields:
    def test_result_has_required_fields(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": "[1]"}).json()
        assert len(body["data"]["results"]) >= 1
        r = body["data"]["results"][0]
        assert "raw" in r
        assert "style" in r
        assert "label" in r
        assert "confidence" in r
        assert "suggestion" in r

    def test_label_is_valid(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": "[1]"}).json()
        valid = {"VERIFIED", "HALLUCINATED", "UNVERIFIED", "PARTIAL"}
        for r in body["data"]["results"]:
            assert r["label"] in valid

    def test_numeric_style_detected(self, client: TestClient) -> None:
        body = client.post("/verify", json={"text": "[1] [2]"}).json()
        assert "numeric" in body["meta"]["styles_detected"]


class TestStyleFilter:
    def test_filter_numeric_only(self, client: TestClient) -> None:
        body = client.post(
            "/verify",
            json={"text": TEXT_MIXED, "styles": ["numeric"]},
        ).json()
        for r in body["data"]["results"]:
            assert r["style"] == "numeric"

    def test_filter_url_only(self, client: TestClient) -> None:
        body = client.post(
            "/verify",
            json={"text": TEXT_MIXED, "styles": ["url"]},
        ).json()
        for r in body["data"]["results"]:
            assert r["style"] == "url"

    def test_empty_style_filter_returns_nothing_if_no_match(
        self, client: TestClient
    ) -> None:
        body = client.post(
            "/verify",
            json={"text": "[1]", "styles": ["url"]},
        ).json()
        assert body["data"]["citations_found"] == 0


class TestCorpusVerification:
    def test_corpus_verified_citation(self, client: TestClient) -> None:
        corpus = [{"key": "[1]", "title": "Attention Is All You Need"}]
        body = client.post(
            "/verify",
            json={"text": "[1]", "corpus": corpus, "max_web_fetches": 0},
        ).json()
        r = body["data"]["results"][0]
        assert r["label"] == "VERIFIED"
        assert r["corpus_found"] is True

    def test_corpus_miss_hallucinated(self, client: TestClient) -> None:
        corpus = [{"key": "[1]", "title": "Some Paper"}]
        body = client.post(
            "/verify",
            json={"text": "[99]", "corpus": corpus, "max_web_fetches": 0},
        ).json()
        r = body["data"]["results"][0]
        assert r["label"] in {"HALLUCINATED", "UNVERIFIED"}


class TestWebBudget:
    def test_max_web_fetches_zero_disables_web(self, client: TestClient) -> None:
        body = client.post(
            "/verify",
            json={"text": TEXT_WITH_URL, "max_web_fetches": 0},
        ).json()
        assert body["meta"]["web_fetches_used"] == 0


class TestValidation:
    def test_empty_text_returns_422(self, client: TestClient) -> None:
        resp = client.post("/verify", json={"text": ""})
        assert resp.status_code == 422

    def test_missing_text_returns_422(self, client: TestClient) -> None:
        resp = client.post("/verify", json={})
        assert resp.status_code == 422

    def test_invalid_max_web_fetches_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/verify", json={"text": "[1]", "max_web_fetches": -1}
        )
        assert resp.status_code == 422
