# RAGGuard — Global Build Rules

## Project Goal

Build a production-grade Retrieval-Augmented Generation safety platform that adds three independent trust layers:

1. Chronos — Temporal Decay Engine
2. Concord — Contradiction Detection Engine
3. Verify — Citation Verification Engine

The platform ships as:

* ragguard-core
* ragguard-chronos
* ragguard-concord
* ragguard-verify
* ragguard (FastAPI orchestrator)

---

# Mandatory Stack

* Python 3.11+
* FastAPI
* ChromaDB
* sentence-transformers
* transformers
* DeBERTa-v3-base
* mistralai
* MLflow
* Docker
* GitHub Actions
* Pytest
* Ruff
* Pydantic Settings

---

# Architecture Rules

* Monorepo architecture
* Four installable packages plus orchestrator
* ABC-first design
* Dependency inversion
* Type hints everywhere
* Docstrings everywhere
* Structured logging
* Environment variables only
* No hardcoded secrets
* Async-ready implementation
* Docker-first deployment

---

# Engineering Rules

* Build ONE phase at a time
* Never continue automatically
* Stop after each phase
* Run tests after every phase
* Print testing commands
* Print expected outputs
* Print git commit command
* Do not modify files outside current phase

---

# API Rules

Every endpoint must return:

{
"data": {},
"meta": {},
"warnings": []
}

Never break response compatibility.

---

# Testing Rules

Every phase must include:

* Unit tests
* Edge-case tests
* Failure-path tests
* Type checking
* Ruff compliance

---

# Documentation Rules

Every phase must update:

* README sections impacted
* Usage examples
* API documentation if endpoints change

---

# Repository Assumptions

# Repository Assumptions

Assume the repository is already initialized and in a valid working state.

Assume:

* Git is already configured
* Repository structure already exists
* No merge conflicts exist
* No branch conflicts exist
* Current branch is correct
* Required files listed in the phase document exist
* Dependencies listed in previous phases are already installed

## STRICTLY FORBIDDEN

Do NOT perform repository discovery.

Do NOT run:

* git status
* git log
* git diff
* git branch
* git branch -a
* git remote -v
* git fetch
* git pull
* git show
* git reflog

Do NOT:

* inspect commit history
* inspect branches
* inspect remotes
* search for merge conflicts
* check repository health
* scan the entire repository
* recursively inspect unrelated directories
* analyze files not explicitly listed in the current phase
* modify files not explicitly listed in the current phase
* refactor code outside the current phase scope
* create additional files unless explicitly requested
* rename files unless explicitly requested
* move files unless explicitly requested

## FILE ACCESS RULES

Read only:

* files explicitly listed in the current phase
* direct imports required to understand those files

Do not open unrelated files for "context".

Do not perform exploratory codebase analysis.

Do not attempt architecture reviews.

Do not suggest unrelated improvements.

## EXECUTION RULES

Implement only the tasks listed in the current phase.

When finished:

1. Run only the specified tests.
2. Print only the specified testing commands.
3. Print expected outputs.
4. Print the exact git add commands provided.
5. Print the exact git commit command provided.
6. STOP.

Never continue to the next phase automatically.

Never suggest future-phase implementations.

Never perform work outside the current phase.

Token efficiency is a requirement.
Avoid unnecessary repository inspection.
Avoid unnecessary reasoning about unrelated code.

Only work on files listed in the current phase.

STOP after completing the current phase.
