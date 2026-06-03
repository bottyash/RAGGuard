Read MASTER_PROMPT.md first.

Follow all global rules before coding.

Stop after tests and git instructions.

# Phase 0 — Foundation

## Goal

Create the RAGGuard monorepo foundation.

## Files To Modify

packages/ragguard-core/*
packages/ragguard/*
Dockerfile
docker-compose.yml
.github/workflows/ci.yml
README.md

## Tasks

1. Create monorepo structure
2. Implement VectorStoreAdapter ABC
3. Implement NLIBackend ABC
4. Create Pydantic settings
5. Implement FastAPI skeleton
6. Create /health endpoint
7. Configure Ruff
8. Configure Pytest
9. Configure Docker
10. Configure GitHub Actions

## Requirements

* Python 3.11+
* Full type hints
* Docstrings
* Structured logging
* Environment variables
* Importable packages

## Testing Commands

pytest

ruff check .

docker build -t ragguard .

uvicorn ragguard.main:app --reload

## Expected Outputs

* CI passes
* /health returns 200
* Packages import successfully
* Docker builds

## Git Commit

git add .

git commit -m "phase-0: bootstrap ragguard monorepo"

STOP AFTER COMPLETION.
