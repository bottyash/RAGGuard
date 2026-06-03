# RAGGuard Configuration Guide

> v0.1.0

All configuration is driven by **environment variables** — no YAML files, no
config objects, no hardcoded values.  [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
reads them at startup with type coercion and validation.

---

## Environment Variables

Copy `.env.example` to `.env` for local development:

```bash
cp .env.example .env
```

### Service Identity

| Variable | Default | Type | Description |
|---|---|---|---|
| `APP_NAME` | `ragguard` | `str` | Human-readable service name |
| `APP_VERSION` | `0.1.0` | `str` | Semantic version |
| `LOG_LEVEL` | `INFO` | `str` | Python logging level (`DEBUG`/`INFO`/`WARNING`/`ERROR`) |

### ChromaDB

| Variable | Default | Type | Description |
|---|---|---|---|
| `CHROMA_HOST` | `chromadb` | `str` | ChromaDB hostname (use `localhost` for local dev) |
| `CHROMA_PORT` | `8001` | `int` | ChromaDB port |
| `CHROMA_COLLECTION` | `ragguard` | `str` | Default collection name |

### LLM — Mistral AI

| Variable | Default | Type | Description |
|---|---|---|---|
| `MISTRAL_API_KEY` | _(empty)_ | `str` | **Required for LLM generation.** Get at [console.mistral.ai](https://console.mistral.ai) |

> The key is read at startup only.  It is never logged, never included in `/config` responses, and never baked into the Docker image.

### MLflow

| Variable | Default | Type | Description |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | `str` | MLflow tracking server URI |

### Docker / Uvicorn

| Variable | Default | Type | Description |
|---|---|---|---|
| `WORKERS` | `2` | `int` | Uvicorn worker count (set in `docker-compose.yml`) |

---

## `.env.example`

```dotenv
# RAGGuard — local development environment

APP_NAME=ragguard
APP_VERSION=0.1.0
LOG_LEVEL=INFO

# ChromaDB (use localhost for local dev, chromadb for Docker Compose)
CHROMA_HOST=localhost
CHROMA_PORT=8001
CHROMA_COLLECTION=ragguard

# Mistral AI (required for LLM generation)
MISTRAL_API_KEY=your-key-here

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000

# Uvicorn workers (Docker only)
WORKERS=2
```

---

## Pipeline Config Overrides

Each `POST /query` request can override pipeline defaults via the `config`
field.  All fields are optional — omitted values use the server defaults.

```json
{
  "query":  "...",
  "chunks": [...],
  "config": {
    "alpha":                0.7,
    "beta":                 0.3,
    "halflife_days":        365.0,
    "top_k":                5,
    "sim_threshold":        0.3,
    "contradict_threshold": 0.5,
    "max_web_fetches":      0,
    "partial_threshold":    0.8,
    "llm_model":            "mistral-small-latest",
    "llm_temperature":      0.2,
    "max_tokens":           1024
  }
}
```

### Chronos Parameters

| Field | Default | Range | Description |
|---|---|---|---|
| `alpha` | `0.7` | `[0, 1]` | Semantic relevance weight |
| `beta` | `0.3` | `[0, 1]` | Temporal recency weight |
| `halflife_days` | `365.0` | `> 0` | Age (days) at which `recency_score = 0.5` |
| `top_k` | `5` | `[1, 50]` | Max chunks to pass to Concord and LLM |

**Tuning guidance:**
- News / finance: lower `halflife_days` (e.g. `30`) to heavily penalise stale data.
- Legal / scientific: higher `halflife_days` (e.g. `3650`) — precedent ages slowly.
- `alpha + beta` need not equal 1.0, but typical configurations sum to 1.

### Concord Parameters

| Field | Default | Range | Description |
|---|---|---|---|
| `sim_threshold` | `0.3` | `[0, 1]` | Cosine similarity below which pairs are pruned |
| `contradict_threshold` | `0.5` | `[0, 1]` | NLI score above which a pair is labelled CONTRADICT |

**Tuning guidance:**
- Higher `contradict_threshold` → fewer false positives but may miss subtle contradictions.
- Lower `sim_threshold` → more pairs checked → higher latency.

### Verify Parameters

| Field | Default | Range | Description |
|---|---|---|---|
| `max_web_fetches` | `0` | `[0, 20]` | HTTP budget for URL citation verification. `0` = disabled |
| `partial_threshold` | `0.8` | `[0, 1]` | Corpus fuzzy-match threshold for VERIFIED vs PARTIAL |

### LLM Parameters

| Field | Default | Range | Description |
|---|---|---|---|
| `llm_model` | `mistral-small-latest` | — | Mistral model identifier |
| `llm_temperature` | `0.2` | `[0, 2]` | Sampling temperature |
| `max_tokens` | `1024` | `[1, 8192]` | Max tokens in LLM response |

---

## Logging Configuration

RAGGuard emits structured `key=value` logs to stdout:

```
2024-01-01 12:00:00 level=INFO logger=ragguard.pipeline
  chronos ranked=5 top_k=5
```

Set `LOG_LEVEL=DEBUG` to see per-request detail including NLI scores,
citation positions, and stage breakdowns.

---

## Docker Compose Environment

In `docker-compose.yml`, environment is set per-service:

```yaml
services:
  ragguard:
    environment:
      MISTRAL_API_KEY: ${MISTRAL_API_KEY:-}   # from shell / .env file
      WORKERS: ${WORKERS:-2}
```

**Secret injection options:**

1. Shell export: `export MISTRAL_API_KEY=sk-...`
2. `.env` file: `MISTRAL_API_KEY=sk-...` (gitignored)
3. Docker secret (production): `docker secret create mistral_key ./key.txt`
