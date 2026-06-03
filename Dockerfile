# ── Stage 1: builder ──────────────────────────────────────────────────────────
# Compiles wheels for all RAGGuard packages in an isolated layer.
# Heavy build dependencies (setuptools, wheel) are kept out of the runtime image.
FROM python:3.11-slim AS builder

WORKDIR /build

# Upgrade pip & build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# ── Install packages in dependency order ──────────────────────────────────────

# ragguard-core (required by all others)
COPY packages/ragguard-core /build/ragguard-core
RUN pip install --no-cache-dir /build/ragguard-core

# ragguard-chronos
COPY packages/ragguard-chronos /build/ragguard-chronos
RUN pip install --no-cache-dir /build/ragguard-chronos

# ragguard-concord
COPY packages/ragguard-concord /build/ragguard-concord
RUN pip install --no-cache-dir /build/ragguard-concord

# ragguard-verify  (httpx web extra for live URL verification)
COPY packages/ragguard-verify /build/ragguard-verify
RUN pip install --no-cache-dir "/build/ragguard-verify[web]"

# ragguard orchestrator (FastAPI + uvicorn)
COPY packages/ragguard /build/ragguard
RUN pip install --no-cache-dir /build/ragguard

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
# Minimal image — no build tools, non-root user, read-only where possible.
FROM python:3.11-slim AS runtime

# OCI labels
LABEL org.opencontainers.image.title="RAGGuard" \
      org.opencontainers.image.description="Production-grade RAG safety platform — Chronos · Concord · Verify" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.source="https://github.com/bottyash/RAGGuard" \
      org.opencontainers.image.licenses="MIT"

# Non-root user (defence-in-depth)
RUN groupadd --system ragguard \
 && useradd  --system --gid ragguard --no-create-home ragguard

# Copy the entire Python lib + bin from the builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin             /usr/local/bin

WORKDIR /app

# ── Runtime environment defaults ──────────────────────────────────────────────
# All values can be overridden at runtime via environment variables or secrets.
ENV APP_NAME="ragguard" \
    APP_VERSION="0.1.0" \
    LOG_LEVEL="INFO" \
    CHROMA_HOST="chromadb" \
    CHROMA_PORT="8001" \
    CHROMA_COLLECTION="ragguard" \
    MLFLOW_TRACKING_URI="http://mlflow:5000" \
    PYTHONUNBUFFERED="1" \
    PYTHONDONTWRITEBYTECODE="1"

# Secrets injected at runtime (never baked into the image)
# MISTRAL_API_KEY  — set via docker secret / env var

USER ragguard

EXPOSE 8000

# Liveness probe — uses stdlib only (no curl dependency)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c \
        "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Start with 2 uvicorn workers (scale via WORKERS env var)
CMD ["sh", "-c", "uvicorn ragguard.main:app \
     --host 0.0.0.0 \
     --port 8000 \
     --workers ${WORKERS:-2} \
     --log-level ${LOG_LEVEL:-info}"]
