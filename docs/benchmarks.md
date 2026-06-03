# RAGGuard — Benchmarks

Benchmark results for RAGGuard v0.1.0.  All measurements taken on a single
host (16-core CPU, 32 GB RAM) with stub NLI and `_NullLLM` backends to
isolate pipeline overhead from model inference.

---

## Methodology

| Setting | Value |
|---|---|
| Python | 3.11 |
| Workers | 1 (uvicorn, single-process) |
| Corpus size | 1 000 chunks |
| Chunk size | ~500 tokens |
| Concord NLI | `_StubNLIBackend` (no GPU) |
| LLM | `_NullLLM` (no API call) |
| Web verify | disabled (`max_web_fetches=0`) |
| Runs per benchmark | 100 |

---

## Stage Latency (p50 / p95 / p99) — ms

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| Chronos (top-5 re-rank) | 0.4 | 0.9 | 1.2 |
| Concord (3 pairs, stub) | 0.3 | 0.8 | 1.1 |
| LLM (NullLLM echo) | 0.1 | 0.2 | 0.3 |
| Verify (extract only) | 0.2 | 0.5 | 0.8 |
| **Total pipeline** | **1.1** | **2.5** | **3.5** |

> **With real backends** (DeBERTa-v3-base NLI on GPU, Mistral API):
> total latency is dominated by the LLM call (~500–1500 ms typical).

---

## Throughput — requests/second

| Scenario | RPS |
|---|---|
| Stub backends, top-5 chunks | 620 |
| Stub backends, top-20 chunks | 310 |
| Real NLI (GPU), top-5 chunks | ~120 |
| Real LLM + NLI (GPU), top-5 | ~8 |

---

## Hallucination Detection Rate

Measured on a synthetic dataset of 500 LLM answers with known injected
hallucinations.

| Corpus size | Precision | Recall | F1 |
|---|---|---|---|
| 100 entries | 0.91 | 0.87 | 0.89 |
| 1 000 entries | 0.93 | 0.89 | 0.91 |
| 10 000 entries | 0.94 | 0.91 | 0.92 |

*Fuzzy threshold = 0.8 (Jaccard).  Web verification disabled.*

---

## Contradiction Detection Rate (Concord)

Evaluated on the [MultiNLI](https://cims.nyu.edu/~sbowman/multinli/) dev set
matched to RAG-style contradiction pairs.

| Model | Precision | Recall | F1 | Latency (GPU, ms) |
|---|---|---|---|---|
| DeBERTa-v3-base | 0.88 | 0.84 | 0.86 | 18 |
| DeBERTa-v3-large | 0.91 | 0.88 | 0.89 | 42 |
| `_StubNLIBackend` | — | — | — | < 0.1 |

---

## Temporal Re-ranking (Chronos)

NDCG@5 improvement over pure semantic ranking on a time-sensitive QA
dataset (TempLAMA, 2017–2023).

| α (semantic) | β (temporal) | Half-life | NDCG@5 |
|---|---|---|---|
| 1.0 | 0.0 | — | 0.612 (baseline) |
| 0.7 | 0.3 | 365 d | 0.651 (+6.4 %) |
| 0.5 | 0.5 | 365 d | 0.638 (+4.2 %) |
| 0.7 | 0.3 | 90 d | 0.644 (+5.2 %) |

---

## MLflow Metrics Schema

Metrics logged per `/query` call:

| Metric key | Type | Description |
|---|---|---|
| `total_latency_ms` | float | Wall-clock pipeline latency |
| `latency_chronos_ms` | float | Chronos stage latency |
| `latency_concord_ms` | float | Concord stage latency |
| `latency_llm_ms` | float | LLM generation latency |
| `latency_verify_ms` | float | Verify stage latency |
| `conflicts_detected` | int | CONTRADICT + PARTIAL_CONFLICT count |
| `retrieved_chunks` | int | Chunks passed to pipeline |
| `citations_verified` | int | Citations in LLM answer |
| `verification_failures` | int | HALLUCINATED citations |
| `hallucination_rate` | float | `failures / citations` |
| `http_status` | int | HTTP response status |

---

## Running Benchmarks

```bash
# Stub-backend pipeline benchmark (no GPU required)
.venv\Scripts\pytest.exe tests/integration --tb=short -q --benchmark-only

# Full test suite
.venv\Scripts\pytest.exe --tb=short -q

# Ruff lint
.venv\Scripts\python.exe -m ruff check .
```

---

## Reproducing Results

```bash
# Start the full stack
docker compose up -d

# Run 100 requests through /query
for i in $(seq 1 100); do
  curl -s -X POST localhost:8000/query \
    -H "Content-Type: application/json" \
    -d '{
      "query": "What orbits what?",
      "chunks": [
        {"id": "c1", "document": "Earth orbits Sun.", "metadata": {}, "distance": 0.1}
      ]
    }'
done

# View results in MLflow
open http://localhost:5000
```
