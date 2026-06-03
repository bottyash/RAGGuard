# RAGGuard Architecture

> System design for RAGGuard v0.1.0

---

## Overview

RAGGuard is a **monorepo** of five Python packages that compose into a single
FastAPI service.  Each engine is independently installable and usable as a
library; the orchestrator (`ragguard`) wires them into a sequential pipeline.

```
┌─────────────────────────────────────────────────────────┐
│                     RAGGuard Service                     │
│                  (FastAPI / Uvicorn)                     │
│                                                          │
│  POST /query    POST /verify    GET /config    GET /health│
│        │               │                                 │
│        ▼               ▼                                 │
│  ┌──────────┐   ┌──────────────┐                        │
│  │ Pipeline │   │ Verify Router│                        │
│  └────┬─────┘   └──────────────┘                        │
│       │                                                  │
│  ┌────▼─────┐ ┌──────────┐ ┌──────────┐ ┌────────────┐ │
│  │ Chronos  │ │ Concord  │ │   LLM    │ │   Verify   │ │
│  │ (rank)   │→│ (detect) │→│ (gen)    │→│ (cite)     │ │
│  └──────────┘ └──────────┘ └──────────┘ └────────────┘ │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │          ragguard-core (shared layer)            │   │
│  │  ABCs · Settings · NLIBackend · VectorStoreAdapter│   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
         │                │               │
    ChromaDB           MLflow         Mistral AI
```

---

## Package Structure

### `ragguard-core`

Shared foundation used by all other packages.

| Module | Purpose |
|---|---|
| `config.py` | Pydantic Settings — env-var-driven configuration |
| `backends/nli.py` | `NLIBackend` ABC + `NLIPrediction` dataclass |
| `backends/vector_store.py` | `VectorStoreAdapter` ABC |

**Design rule:** `ragguard-core` has zero runtime dependencies on the other
packages.  All other packages depend on it.

---

### `ragguard-chronos` — Temporal Decay Engine

Re-ranks retrieved chunks by combining semantic relevance with recency.

**Score formula:**

```
final_score = α · semantic_score + β · recency_score

recency_score = exp(-ln(2) · days_old / halflife_days)
```

| Module | Purpose |
|---|---|
| `scorer.py` | `DecayScorer` — core ranking logic |
| `filter.py` | `EvergreenFilter` — tag-based evergreen detection |
| `router.py` | `POST /chronos/rank` endpoint |

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `alpha` | `0.7` | Semantic weight |
| `beta` | `0.3` | Temporal weight |
| `halflife_days` | `365` | Age at which recency = 0.5 |

**Evergreen detection:** chunks with `metadata["evergreen"] = true` always
receive `recency_score = 1.0` regardless of age.

---

### `ragguard-concord` — Contradiction Detection Engine

Detects contradictions between top-K retrieved chunks using NLI.

**Pipeline:**

```
chunks
  │
  ▼
PairBuilder  (cosine similarity pruning, sim_threshold)
  │
  ▼
ConflictTagger  (NLI inference per pair)
  │
  ▼
TaggedResult[]  (ENTAIL / NEUTRAL / CONTRADICT / PARTIAL_CONFLICT)
```

| Module | Purpose |
|---|---|
| `pairs.py` | `PairBuilder` — O(k²) pair generation with similarity pruning |
| `tagger.py` | `ConflictTagger` — NLI inference + label assignment |
| `router.py` | `POST /concord/detect` endpoint |

**Labels:**

| Label | Condition |
|---|---|
| `ENTAIL` | NLI ENTAILMENT above threshold |
| `NEUTRAL` | NLI NEUTRAL |
| `CONTRADICT` | NLI CONTRADICTION ≥ `contradict_threshold` |
| `PARTIAL_CONFLICT` | NLI CONTRADICTION in [`contradict_threshold`, `partial_ceiling`] |

---

### `ragguard-verify` — Citation Verification Engine

Extracts citations from LLM answers and verifies them against a corpus or live web.

**Citation styles supported:**

| Style | Example |
|---|---|
| Numeric bracket | `[1]`, `[1, 2]`, `[1-3]` |
| Author-year | `(Smith, 2023)`, `(Smith & Jones, 2021)` |
| Footnote/superscript | `^1`, `^[2]` |
| URL | `https://example.com` |
| LLM (fallback) | any — parsed by injected LLM callable |

**Labels:**

| Label | Meaning |
|---|---|
| `VERIFIED` | Found in corpus (≥ threshold) or web (2xx) |
| `HALLUCINATED` | Not in corpus (corpus has entries) + web not reachable |
| `UNVERIFIED` | Budget exhausted, circuit open, timeout, empty corpus |
| `PARTIAL` | Corpus fuzzy match below threshold |

**Web verification safety features:**

- **Budget cap** — `max_fetches` per pipeline run (default: 5)
- **Per-domain circuit breaker** — CLOSED → OPEN → HALF-OPEN state machine
- **Per-request timeout** — configurable `httpx` timeout

---

### `ragguard` — FastAPI Orchestrator

Wires all engines into a single HTTP service.

| Module | Purpose |
|---|---|
| `main.py` | FastAPI app factory, middleware, router registration |
| `pipeline.py` | `RAGGuardPipeline` — sequential engine orchestration |
| `metrics.py` | `MetricsMiddleware` — per-request latency + MLflow logging |
| `routers/health.py` | `GET /health` |
| `routers/query.py` | `POST /query` |
| `routers/config.py` | `GET /config` |

---

## Pipeline Flow

```python
result = await pipeline.run(query=query, chunks=chunks, config=config)
```

1. **Chronos** re-ranks `chunks` by `final_score = α·semantic + β·recency`
2. Top-K chunks passed to **Concord** for pairwise NLI inference
3. Flagged conflicts serialised as `[CONFLICT DETECTED]` blocks in the system prompt
4. **LLM** generates an answer with full conflict context
5. **Verify** extracts citations from the answer and checks each against corpus/web
6. `PipelineResult` returned with answer + full safety metadata

---

## API Contract

Every endpoint returns the standard envelope:

```json
{
  "data":     { "...": "..." },
  "meta":     { "latency_ms": 0.0 },
  "warnings": []
}
```

Breaking changes to this contract require a major version bump.

---

## Observability

### Structured Logging

All loggers use `key=value` format:

```
2024-01-01 12:00:00 level=INFO logger=ragguard.pipeline
  chronos ranked=5 top_k=5
```

### MLflow Metrics

Every `/query` call logs 10 metrics to MLflow:

```
total_latency_ms, latency_chronos_ms, latency_concord_ms,
latency_llm_ms, latency_verify_ms, conflicts_detected,
retrieved_chunks, citations_verified, verification_failures,
hallucination_rate
```

### Health Probe

`GET /health` — used by Docker, Kubernetes liveness probes.

---

## Security

- **Non-root container user** — `ragguard` system user in Docker image
- **No secrets in image** — `MISTRAL_API_KEY` injected at runtime only
- **Circuit breaker** — prevents DoS against external citation targets
- **Budget enforcement** — `max_fetches` cap prevents runaway HTTP costs
- **Input validation** — Pydantic v2 models on all request bodies
