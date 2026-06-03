"""Unit tests for ragguard_core.config (Pydantic Settings).

Covers:
- Default field values
- Environment variable overrides
- Edge cases (empty API key, custom ports)
"""

from __future__ import annotations

import pytest
from ragguard_core.config import Settings


class TestSettingsDefaults:
    """Verify default values require no environment variables."""

    def test_app_name_default(self) -> None:
        """app_name defaults to 'ragguard'."""
        s = Settings()
        assert s.app_name == "ragguard"

    def test_app_version_default(self) -> None:
        """app_version defaults to '0.1.0'."""
        s = Settings()
        assert s.app_version == "0.1.0"

    def test_log_level_default(self) -> None:
        """log_level defaults to 'INFO'."""
        s = Settings()
        assert s.log_level == "INFO"

    def test_chroma_host_default(self) -> None:
        """chroma_host defaults to 'chromadb'."""
        s = Settings()
        assert s.chroma_host == "chromadb"

    def test_chroma_port_default(self) -> None:
        """chroma_port defaults to 8001."""
        s = Settings()
        assert s.chroma_port == 8001

    def test_chroma_collection_default(self) -> None:
        """chroma_collection defaults to 'ragguard'."""
        s = Settings()
        assert s.chroma_collection == "ragguard"

    def test_mistral_api_key_default_empty(self) -> None:
        """mistral_api_key defaults to empty string."""
        s = Settings()
        assert s.mistral_api_key == ""

    def test_mlflow_tracking_uri_default(self) -> None:
        """mlflow_tracking_uri defaults to localhost:5000."""
        s = Settings()
        assert s.mlflow_tracking_uri == "http://localhost:5000"


class TestSettingsEnvOverride:
    """Verify environment variables override defaults."""

    def test_log_level_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """LOG_LEVEL env var overrides the default."""
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        s = Settings()
        assert s.log_level == "DEBUG"

    def test_chroma_port_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CHROMA_PORT env var overrides the default."""
        monkeypatch.setenv("CHROMA_PORT", "9999")
        s = Settings()
        assert s.chroma_port == 9999

    def test_mistral_api_key_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MISTRAL_API_KEY env var is captured correctly."""
        monkeypatch.setenv("MISTRAL_API_KEY", "sk-test-key-abc123")
        s = Settings()
        assert s.mistral_api_key == "sk-test-key-abc123"

    def test_app_name_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """APP_NAME env var overrides the default."""
        monkeypatch.setenv("APP_NAME", "ragguard-staging")
        s = Settings()
        assert s.app_name == "ragguard-staging"
