# RAGGuard API Reference

> v0.1.0 — Base URL: `http://localhost:8000`

All endpoints return the standard envelope:

```json
{
  "data":     {},
  "meta":     {},
  "warnings": []
}
```

---

## GET /health

Liveness probe.

**Response 200**

```json
{
  "data": {
    "status": "ok"
  },
  "meta": {
    "service": "ragguard",
    "version": "0.1.0"
  },
  "warnings": []
}
```

---

## POST /query

Run the full RAGGuard pipeline: Chronos → Concord → LLM → Verify.

### Request Body

```json
{
  "query":  "string (required, min 1 char)",
  "chunks": [
    {
      "id":       "string",
      "document": "string",
      "metadata": {
        "published_at": "ISO-8601 datetime (optional, for Chronos)",
        "source":       "string (optional)",
        "evergreen":    "bool (optional)"
      },
      "distance": "float [0.0, 2.0] — semantic distance from query"
    }
  ],
  "config": {
    "alpha":                 0.7,
    "beta":                  0.3,
    "halflife_days":         365.0,
    "top_k":                 5,
    "sim_threshold":         0.3,
    "contradict_threshold":  0.5,
    "max_web_fetches":       0,
    "partial_threshold":     0.8,
    "llm_model":             "mistral-small-latest",
    "llm_temperature":       0.2,
    "max_tokens":            1024
  }
}
```

All `config` fields are optional and default to the values shown above.

### Response 200

```json
{
  "data": {
    "query":              "string",
    "answer":             "string",
    "conflicts_injected": 0,
    "ranked_chunks": [
      {
        "id":             "string",
        "document":       "string",
        "final_score":    0.0,
        "semantic_score": 0.0,
        "recency_score":  0.0,
        "days_old":       null,
        "evergreen":      false
      }
    ],
    "conflict_pairs": [
      {
        "chunk_i_index":   0,
        "chunk_j_index":   1,
        "chunk_i_preview": "string (120 chars)",
        "chunk_j_preview": "string (120 chars)",
        "label":           "CONTRADICT | PARTIAL_CONFLICT",
        "nli_label":       "CONTRADICTION",
        "score":           0.92
      }
    ],
    "verify_results": [
      {
        "raw":        "string",
        "style":      "numeric | author_year | footnote | url | llm",
        "label":      "VERIFIED | HALLUCINATED | UNVERIFIED | PARTIAL",
        "confidence": 1.0,
        "suggestion": null
      }
    ]
  },
  "meta": {
    "latency_ms":       0.0,
    "stage_latency_ms": {
      "chronos": 0.0,
      "concord": 0.0,
      "llm":     0.0,
      "verify":  0.0
    },
    "top_k":  5,
    "model":  "mistral-small-latest"
  },
  "warnings": []
}
```

### Validation Errors 422

```json
{
  "detail": [
    {
      "loc":   ["body", "query"],
      "msg":   "String should have at least 1 character",
      "type":  "string_too_short"
    }
  ]
}
```

---

## GET /config

Return the current pipeline defaults and engine capability summaries.
Never exposes API keys or secrets.

### Response 200

```json
{
  "data": {
    "pipeline_defaults": {
      "alpha": 0.7, "beta": 0.3, "halflife_days": 365.0,
      "top_k": 5, "sim_threshold": 0.3,
      "contradict_threshold": 0.5, "max_web_fetches": 0,
      "partial_threshold": 0.8, "llm_model": "mistral-small-latest",
      "llm_temperature": 0.2, "max_tokens": 1024
    },
    "engines": {
      "chronos": {
        "description": "Temporal decay re-ranking engine",
        "default_alpha": 0.7,
        "default_beta": 0.3,
        "default_halflife_days": 365.0
      },
      "concord": {
        "description": "Contradiction detection engine",
        "default_sim_threshold": 0.3,
        "default_contradict_threshold": 0.5,
        "labels": ["ENTAIL", "NEUTRAL", "CONTRADICT", "PARTIAL_CONFLICT"]
      },
      "verify": {
        "description": "Citation verification engine",
        "default_max_web_fetches": 0,
        "default_partial_threshold": 0.8,
        "labels": ["VERIFIED", "HALLUCINATED", "UNVERIFIED", "PARTIAL"],
        "citation_styles": ["numeric", "author_year", "footnote", "url", "llm"]
      },
      "llm": {
        "description": "LLM generation stage",
        "default_model": "mistral-small-latest",
        "default_temperature": 0.2,
        "default_max_tokens": 1024
      }
    },
    "settings": {
      "app_name": "ragguard",
      "app_version": "0.1.0",
      "log_level": "INFO",
      "chroma_host": "chromadb",
      "chroma_port": 8001,
      "chroma_collection": "ragguard",
      "mlflow_tracking_uri": "http://localhost:5000"
    }
  },
  "meta": {
    "overridable_fields": [
      "alpha", "beta", "halflife_days", "top_k", "sim_threshold",
      "contradict_threshold", "max_web_fetches", "partial_threshold",
      "llm_model", "llm_temperature", "max_tokens"
    ]
  },
  "warnings": []
}
```

---

## POST /verify

Extract and verify citations in generated text.

### Request Body

```json
{
  "text":             "string (required, min 1 char)",
  "corpus":           [
    {"key": "string", "title": "string (optional)"}
  ],
  "max_web_fetches":  5,
  "web_timeout":      5.0,
  "partial_threshold": 0.8,
  "styles":           ["numeric", "author_year", "footnote", "url"]
}
```

All fields except `text` are optional.

### Response 200

```json
{
  "data": {
    "text_length":      42,
    "citations_found":  2,
    "results": [
      {
        "raw":          "[1]",
        "style":        "numeric",
        "label":        "VERIFIED",
        "confidence":   1.0,
        "suggestion":   null,
        "corpus_found": true,
        "web_reachable": null
      }
    ]
  },
  "meta": {
    "styles_detected":  ["numeric"],
    "web_fetches_used": 0,
    "budget_remaining": 5,
    "latency_ms":       0.8
  },
  "warnings": []
}
```

---

## POST /chronos/rank

Re-rank chunks using temporal decay scoring.

### Request Body

```json
{
  "ids":       ["string"],
  "documents": ["string"],
  "metadatas": [{"published_at": "ISO-8601", "evergreen": false}],
  "distances": [0.1],
  "config": {
    "alpha":          0.7,
    "beta":           0.3,
    "halflife_days":  365.0
  }
}
```

### Response 200

```json
{
  "data": {
    "ranked_chunks": [
      {
        "id":             "string",
        "document":       "string",
        "final_score":    0.85,
        "semantic_score": 0.90,
        "recency_score":  0.72,
        "days_old":       120,
        "evergreen":      false
      }
    ]
  },
  "meta": {"count": 1, "alpha": 0.7, "beta": 0.3, "halflife_days": 365.0},
  "warnings": []
}
```

---

## POST /concord/detect

Detect contradictions between text chunks.

### Request Body

```json
{
  "chunks":    ["string"],
  "metadatas": [{}],
  "config": {
    "sim_threshold":        0.3,
    "contradict_threshold": 0.5
  }
}
```

### Response 200

```json
{
  "data": {
    "pairs": [
      {
        "i":         0,
        "j":         1,
        "label":     "CONTRADICT",
        "nli_label": "CONTRADICTION",
        "score":     0.92,
        "chunk_i":   "string",
        "chunk_j":   "string"
      }
    ],
    "total_pairs":   1,
    "flagged_pairs": 1
  },
  "meta": {"latency_ms": 18.2},
  "warnings": []
}
```
