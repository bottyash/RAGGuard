Read MASTER_PROMPT.md first.

Follow all global rules before coding.

Do not modify unrelated files.

Stop after tests and git commit instructions.

# Phase 5 — Observability, Docker, CI/CD

## Goal

Prepare RAGGuard for production deployment.

---

# Files To Modify

Dockerfile

docker-compose.yml

.github/workflows/ci.yml

.github/workflows/publish.yml

packages/ragguard/*

docs/benchmarks.md

---

# Tasks

1. Create production Docker image
2. Implement multi-stage build
3. Configure Chroma service
4. Configure MLflow
5. Configure latency tracking
6. Configure CI
7. Configure package publishing
8. Add benchmark reporting
9. Add runtime metrics
10. Verify Docker deployment

---

# Metrics To Log

Stage latency

Total latency

NLI confidence

Hallucination rate

Retrieved chunks

Token usage

Verification failures

---

# CI Pipeline

Run:

ruff

pytest

docker build

package build

---

# Testing Commands

docker compose up

pytest

ruff check .

---

# Expected Outputs

* Docker deployment works
* CI passes
* metrics recorded
* benchmarks generated

---

# Git Commit

git add Dockerfile

git add docker-compose.yml

git add .github

git commit -m "phase-5: add deployment and observability"

STOP AFTER COMPLETION.