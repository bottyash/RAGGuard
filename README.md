# RAGGuard

> **Production-grade Retrieval-Augmented Generation Safety Platform**

[![CI](https://github.com/bottyash/RAGGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/bottyash/RAGGuard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ragguard)](https://pypi.org/project/ragguard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)

---

## The Problem

Large Language Models hallucinate.  In high-stakes RAG systems — legal, medical, financial — a wrong citation or a contradictory source can cause real harm.  Standard RAG pipelines offer no defence:

- Retrieved chunks go stale; the model doesn't know their age.
- Two sources may directly contradict each other; the model picks one silently.
- The model cites sources that don't exist or misrepresents real ones.

**RAGGuard** adds three independent safety engines between retrieval and generation, making every answer auditable and trustworthy.

---

## How It Works

```
User Query
    │
    ▼
[Chronos]  Temporal decay re-ranking — penalise stale chunks
    │
    ▼
[Concord]  Contradiction detection — flag conflicting evidence
    │          ↳ [CONFLICT DETECTED] injected into system prompt
    ▼
[LLM]      Conflict-aware generation (Mistral)
    │
    ▼
[Verify]   Citation extraction + verification (corpus + web)
    │
    ▼
Response   answer + safety metadata
```

---

## Engines

| Engine | Package | Responsibility |
|---|---|---|
| **Chronos** | `ragguard-chronos` | Temporal decay re-ranking — penalise stale retrieved chunks |
| **Concord** | `ragguard-concord` | Contradiction detection — flag conflicting evidence between chunks |
| **Verify** | `ragguard-verify` | Citation verification — validate source attribution, detect hallucinations |

---

## Architecture

```
ragguard/                   ← FastAPI orchestrator
packages/
  ragguard-core/            ← Shared ABCs, settings, backends
  ragguard-chronos/         ← Temporal Decay Engine
  ragguard-concord/         ← Contradiction Detection Engine
  ragguard-verify/          ← Citation Verification Engine
tests/
  unit/                     ← 307 fast, offline unit tests
  integration/              ← 55 integration tests (in-process stubs)
docs/
  architecture.md           ← System design
  api_reference.md          ← Endpoint reference
  configuration.md          ← Environment variable guide
  benchmarks.md             ← Performance numbers
examples/
  quickstart.py             ← 5-minute end-to-end demo
  legal_rag/                ← Legal domain example
```

### Design Principles

- **ABC-first** — all integrations implement typed interfaces (`VectorStoreAdapter`, `NLIBackend`)
- **Dependency inversion** — the pipeline depends on interfaces, not concretions
- **Stateless** — every pipeline call is independent; safe to scale horizontally
- **Environment variables only** — no hardcoded secrets; Pydantic Settings throughout
- **Async-ready** — all I/O paths are `async`; web verification runs concurrently
- **Structured logging** — `key=value` pairs emitted to stdout; JSON-compatible

---

## Installation

### From PyPI

```bash
# Orchestrator (FastAPI server)
pip install ragguard

# Individual engines (standalone use)
pip install ragguard-chronos
pip install ragguard-concord
pip install "ragguard-verify[web]"   # [web] adds httpx for URL verification
```

### From source (monorepo)

```bash
git clone https://github.com/bottyash/RAGGuard.git
cd RAGGuard

pip install -e packages/ragguard-core
pip install -e packages/ragguard-chronos
pip install -e packages/ragguard-concord
pip install -e "packages/ragguard-verify[web]"
pip install -e packages/ragguard
```

---

## Quick Start

### 1. Run the API server

```bash
# With Docker Compose (recommended — starts ChromaDB + MLflow too)
cp .env.example .env     # add your MISTRAL_API_KEY
docker compose up -d

# Or run locally
uvicorn ragguard.main:app --reload
```

### 2. Check health

```bash
curl http://localhost:8000/health
```

```json
{
  "data": {"status": "ok"},
  "meta": {"service": "ragguard", "version": "0.1.0"},
  "warnings": []
}
```

### 3. Run the full pipeline

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the current interest rate policy?",
    "chunks": [
      {
        "id": "doc-001",
        "document": "The Fed raised rates by 25 bps in March 2024.",
        "metadata": {"published_at": "2024-03-20T00:00:00Z", "source": "reuters.com"},
        "distance": 0.12
      },
      {
        "id": "doc-002",
        "document": "The Federal Reserve cut rates by 50 bps in September 2024.",
        "metadata": {"published_at": "2024-09-18T00:00:00Z", "source": "bloomberg.com"},
        "distance": 0.18
      }
    ]
  }'
```

```json
{
  "data": {
    "query": "What is the current interest rate policy?",
    "answer": "As of September 2024, the Federal Reserve cut rates by 50 bps...",
    "conflicts_injected": 1,
    "ranked_chunks": [...],
    "conflict_pairs": [
      {
        "label": "CONTRADICT",
        "score": 0.91,
        "chunk_i_preview": "The Fed raised rates by 25 bps in March 2024.",
        "chunk_j_preview": "The Federal Reserve cut rates by 50 bps in September 2024."
      }
    ],
    "verify_results": []
  },
  "meta": {
    "latency_ms": 1240.5,
    "stage_latency_ms": {"chronos": 0.8, "concord": 18.2, "llm": 1210.0, "verify": 0.4},
    "top_k": 5,
    "model": "mistral-small-latest"
  },
  "warnings": []
}
```

### 4. Verify citations

```bash
curl -X POST http://localhost:8000/verify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "According to Smith (2023), the model achieved 94% accuracy. See [1] for details.",
    "corpus": [
      {"key": "[1]", "title": "Attention Is All You Need"},
      {"key": "(smith, 2023)", "title": "Smith 2023 Accuracy Study"}
    ]
  }'
```

```json
{
  "data": {
    "citations_found": 2,
    "results": [
      {"raw": "(Smith, 2023)", "label": "VERIFIED", "confidence": 1.0},
      {"raw": "[1]",          "label": "VERIFIED", "confidence": 1.0}
    ]
  },
  "meta": {"styles_detected": ["author_year", "numeric"], "web_fetches_used": 0},
  "warnings": []
}
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `POST` | `/query` | Full pipeline (Chronos → Concord → LLM → Verify) |
| `GET` | `/config` | Current pipeline configuration |
| `POST` | `/verify` | Citation extraction and verification only |
| `POST` | `/chronos/rank` | Temporal re-ranking only |
| `POST` | `/concord/detect` | Contradiction detection only |

> See [docs/api_reference.md](docs/api_reference.md) for full request/response schemas.

---

## Configuration

All configuration is driven by environment variables. Copy `.env.example` to `.env` for local development.

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `ragguard` | Service name |
| `APP_VERSION` | `0.1.0` | Semantic version |
| `LOG_LEVEL` | `INFO` | Python log level |
| `CHROMA_HOST` | `chromadb` | ChromaDB hostname |
| `CHROMA_PORT` | `8001` | ChromaDB port |
| `CHROMA_COLLECTION` | `ragguard` | Default collection |
| `MISTRAL_API_KEY` | _(required for LLM)_ | Mistral AI API key |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow tracking server |
| `WORKERS` | `2` | Uvicorn worker count |

> See [docs/configuration.md](docs/configuration.md) for all options and the pipeline override schema.

---

## Docker Deployment

```bash
# Full production stack (RAGGuard + ChromaDB + MLflow)
docker compose up -d

# View logs
docker compose logs -f ragguard

# Scale workers
WORKERS=4 docker compose up -d

# Teardown
docker compose down -v
```

Services:

| Service | Port | Description |
|---|---|---|
| `ragguard` | `8000` | FastAPI orchestrator |
| `chromadb` | `8001` | Vector store |
| `mlflow` | `5000` | Experiment tracking |

---

## Testing

```bash
# Full test suite (362 tests)
pytest --tb=short -q

# Unit tests only
pytest tests/unit --tb=short -q

# Integration tests only
pytest tests/integration --tb=short -q

# Ruff lint
ruff check .
```

---

## Examples

| Example | Description |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | End-to-end pipeline demo — no services required |
| [`examples/legal_rag/`](examples/legal_rag/) | Legal document Q&A with contradiction surfacing |

---

## Project Status

| Phase | Description | Status |
|---|---|---|
| **Phase 0** | Foundation — ABCs, settings, /health, Docker, CI | ✅ Done |
| **Phase 1** | Chronos — Temporal Decay Engine | ✅ Done |
| **Phase 2** | Concord — Contradiction Detection Engine | ✅ Done |
| **Phase 3** | Verify — Citation Verification Engine | ✅ Done |
| **Phase 4** | Full Pipeline Integration | ✅ Done |
| **Phase 5** | Observability, Docker, CI/CD | ✅ Done |
| **Phase 6** | Documentation & Release v0.1.0 | ✅ Done |

---

## Roadmap

- [ ] GPU-accelerated DeBERTa-v3 NLI backend
- [ ] Async ChromaDB adapter
- [ ] Streaming LLM responses
- [ ] HuggingFace Spaces demo
- [ ] Multi-tenant API key management
- [ ] OpenTelemetry integration
- [ ] Confidence calibration for Concord
- [ ] BM25 hybrid retrieval support

---

## Contributing

1. Fork the repo and create a feature branch.
2. Implement changes following the patterns in `packages/`.
3. Add unit tests (aim for > 90 % coverage of new code).
4. Run `ruff check .` and `pytest` — both must pass.
5. Open a pull request against `main`.

---

## License

MIT — see [LICENSE](LICENSE) for details.
