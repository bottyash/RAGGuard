# RAGGuard

> **Production-grade Retrieval-Augmented Generation Safety Platform**

RAGGuard adds three independent trust layers on top of any RAG pipeline:

| Engine | Package | Responsibility |
|---|---|---|
| **Chronos** | `ragguard-chronos` | Temporal Decay — penalise stale retrieved chunks |
| **Concord** | `ragguard-concord` | Contradiction Detection — flag conflicting evidence |
| **Verify** | `ragguard-verify` | Citation Verification — validate source attribution |

---

## Architecture

```
ragguard/                   ← FastAPI orchestrator
packages/
  ragguard-core/            ← Shared ABCs, settings, utilities
  ragguard-chronos/         ← Temporal Decay Engine (Phase 1)
  ragguard-concord/         ← Contradiction Detection Engine (Phase 2)
  ragguard-verify/          ← Citation Verification Engine (Phase 3)
tests/
  unit/                     ← Fast, offline unit tests
  integration/              ← Integration tests (requires services)
```

### Design Principles
- **ABC-first** — all integrations implement typed interfaces (`VectorStoreAdapter`, `NLIBackend`)
- **Dependency inversion** — the core pipeline depends on interfaces, not concretions
- **Environment variables only** — no hardcoded secrets; Pydantic Settings for config
- **Async-ready** — all adapter / backend methods are `async`
- **Structured logging** — `key=value` pairs emitted to stdout

---

## Stack

- Python 3.11+
- FastAPI + Uvicorn
- ChromaDB
- sentence-transformers + DeBERTa-v3-base (NLI)
- Mistral AI
- MLflow
- Docker + Docker Compose
- GitHub Actions
- Pytest + Ruff

---

## Quick Start

### Local development

```bash
# 1. Install packages (editable)
pip install -e packages/ragguard-core
pip install -e packages/ragguard

# 2. Run the API server
uvicorn ragguard.main:app --reload

# 3. Check health
curl http://localhost:8000/health
```

Expected response:
```json
{
  "data": {"status": "ok"},
  "meta": {"service": "ragguard", "version": "0.1.0"},
  "warnings": []
}
```

### Docker

```bash
docker build -t ragguard .
docker run -p 8000:8000 ragguard
```

### Docker Compose (full stack)

```bash
docker compose up
```

---

## Testing

```bash
# Run all unit tests
pytest

# Ruff lint check
ruff check .

# Docker build smoke test
docker build -t ragguard .
```

---

## Configuration

All configuration is driven by environment variables. Copy `.env.example` to `.env` for local use.

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `ragguard` | Service name |
| `APP_VERSION` | `0.1.0` | Semantic version |
| `LOG_LEVEL` | `INFO` | Python log level |
| `CHROMA_HOST` | `chromadb` | ChromaDB host |
| `CHROMA_PORT` | `8001` | ChromaDB port |
| `CHROMA_COLLECTION` | `ragguard` | Default collection |
| `MISTRAL_API_KEY` | _(empty)_ | Mistral AI API key |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server |

---

## API Contract

Every endpoint returns a standard envelope:

```json
{
  "data":     {},
  "meta":     {},
  "warnings": []
}
```

---

## Project Status

| Phase | Description | Status |
|---|---|---|
| **Phase 0** | Foundation — ABCs, settings, /health, Docker, CI | ✅ Done |
| Phase 1 | Chronos — Temporal Decay Engine | 🔜 Pending |
| Phase 2 | Concord — Contradiction Detection Engine | 🔜 Pending |
| Phase 3 | Verify — Citation Verification Engine | 🔜 Pending |
| Phase 4 | Orchestration & scoring pipeline | 🔜 Pending |
| Phase 5 | MLflow tracking + observability | 🔜 Pending |

---

## License

MIT
