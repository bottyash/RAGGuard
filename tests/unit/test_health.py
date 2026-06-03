"""Unit tests for the /health endpoint.

Covers:
- 200 response code
- Standard response envelope shape (data, meta, warnings)
- data.status == "ok"
- meta fields present (service, version)
- warnings is an empty list
- Failure path: response is JSON (not HTML)
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from ragguard.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a synchronous TestClient for the ragguard app."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_status_code_200(self, client: TestClient) -> None:
        """GET /health returns HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_response_is_json(self, client: TestClient) -> None:
        """GET /health returns JSON content."""
        response = client.get("/health")
        assert "application/json" in response.headers["content-type"]

    def test_envelope_keys_present(self, client: TestClient) -> None:
        """Response has exactly the keys: data, meta, warnings."""
        body = client.get("/health").json()
        assert set(body.keys()) == {"data", "meta", "warnings"}

    def test_data_status_ok(self, client: TestClient) -> None:
        """data.status is 'ok'."""
        body = client.get("/health").json()
        assert body["data"]["status"] == "ok"

    def test_meta_service_present(self, client: TestClient) -> None:
        """meta.service is present and non-empty."""
        body = client.get("/health").json()
        assert "service" in body["meta"]
        assert body["meta"]["service"]  # non-empty

    def test_meta_version_present(self, client: TestClient) -> None:
        """meta.version is present and non-empty."""
        body = client.get("/health").json()
        assert "version" in body["meta"]
        assert body["meta"]["version"]

    def test_warnings_empty_list(self, client: TestClient) -> None:
        """warnings is an empty list."""
        body = client.get("/health").json()
        assert body["warnings"] == []

    def test_unknown_route_returns_404(self, client: TestClient) -> None:
        """A non-existent route returns 404 (failure path)."""
        response = client.get("/nonexistent")
        assert response.status_code == 404
