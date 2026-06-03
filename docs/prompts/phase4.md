Read MASTER_PROMPT.md first.

Follow all global rules before coding.

Do not modify unrelated files.

Stop after tests and git commit instructions.

# Phase 4 — Full Pipeline Integration

## Goal

Connect Chronos, Concord, and Verify into a single orchestration pipeline.

---

# Files To Modify

packages/ragguard/ragguard/pipeline.py

packages/ragguard/ragguard/routers/query.py

packages/ragguard/ragguard/routers/config.py

tests/integration/*

---

# Tasks

1. Build pipeline composer
2. Connect Chronos
3. Connect Concord
4. Connect Mistral generation
5. Connect Verify
6. Create conflict-aware prompting
7. Build /query endpoint
8. Build /config endpoint
9. Add runtime overrides
10. Create integration tests

---

# Required Pipeline

Query

↓

Chronos

↓

Concord

↓

LLM

↓

Verify

↓

Response

---

# Prompt Requirements

Inject contradiction information.

Example:

[CONFLICT DETECTED]

Chunk A:
...

Chunk B:
...

Confidence:
...

The model must reason over conflicts.

Never silently remove conflicts.

---

# Testing Commands

pytest tests/integration

curl -X POST localhost:8000/query

curl localhost:8000/config

---

# Expected Outputs

* complete pipeline runs
* conflicts surfaced
* citations verified
* integration tests pass

---

# Git Commit

git add packages/ragguard

git add tests/integration

git commit -m "phase-4: implement full ragguard pipeline"

STOP AFTER COMPLETION.