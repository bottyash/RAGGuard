# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tooling
RUN pip install --no-cache-dir setuptools wheel pip --upgrade

# Copy and install ragguard-core
COPY packages/ragguard-core /build/ragguard-core
RUN pip install --no-cache-dir /build/ragguard-core

# Copy and install ragguard orchestrator
COPY packages/ragguard /build/ragguard
RUN pip install --no-cache-dir /build/ragguard

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="RAGGuard"
LABEL org.opencontainers.image.description="Production-grade RAG safety platform"
LABEL org.opencontainers.image.version="0.1.0"

# Non-root user for security
RUN groupadd --system ragguard && useradd --system --gid ragguard ragguard

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

# Environment defaults (override at runtime via env vars / secrets)
ENV APP_NAME="ragguard" \
    APP_VERSION="0.1.0" \
    LOG_LEVEL="INFO" \
    CHROMA_HOST="chromadb" \
    CHROMA_PORT="8001"

USER ragguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "ragguard.main:app", "--host", "0.0.0.0", "--port", "8000"]
