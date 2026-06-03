"""Pydantic Settings for RAGGuard.

All configuration is driven by environment variables.  No hardcoded secrets.
A .env file is supported for local development via pydantic-settings.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global runtime configuration sourced entirely from environment variables.

    Attributes
    ----------
    app_name:
        Human-readable service name echoed in /health responses.
    app_version:
        Semantic version of the running service.
    log_level:
        Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    chroma_host:
        Hostname of the ChromaDB service.
    chroma_port:
        Port of the ChromaDB service.
    chroma_collection:
        Default ChromaDB collection name.
    mistral_api_key:
        API key for the Mistral AI client. Must be supplied via env.
    mlflow_tracking_uri:
        URI for the MLflow tracking server.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Service identity ---
    app_name: str = Field(default="ragguard", description="Service name")
    app_version: str = Field(default="0.1.0", description="Semantic version")
    log_level: str = Field(default="INFO", description="Logging level")

    # --- ChromaDB ---
    chroma_host: str = Field(default="chromadb", description="ChromaDB host")
    chroma_port: int = Field(default=8001, description="ChromaDB port")
    chroma_collection: str = Field(
        default="ragguard", description="Default ChromaDB collection"
    )

    # --- Mistral AI ---
    mistral_api_key: str = Field(
        default="", description="Mistral AI API key (set via env)"
    )

    # --- MLflow ---
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000",
        description="MLflow tracking server URI",
    )
