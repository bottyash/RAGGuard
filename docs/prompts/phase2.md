Read MASTER_PROMPT.md first.

Follow all global rules before coding.

Do not modify unrelated files.

Stop after tests and git commit instructions.

# Phase 2 — Concord (Contradiction Detection Engine)

## Goal

Build the contradiction detection engine capable of identifying conflicting retrieved chunks before generation.

---

# Files To Modify

packages/ragguard-concord/ragguard_concord/pairs.py

packages/ragguard-concord/ragguard_concord/tagger.py

packages/ragguard-concord/ragguard_concord/nli/deberta.py

packages/ragguard-concord/ragguard_concord/nli/mistral.py

packages/ragguard-concord/ragguard_concord/router.py

tests/unit/concord/*

---

# Tasks

1. Implement PairBuilder
2. Generate C(K,2) chunk pairs
3. Implement cosine similarity pruning
4. Implement DeBERTa backend
5. Implement Mistral backend
6. Implement lazy model loading
7. Implement ConflictTagger
8. Add PARTIAL_CONFLICT support
9. Implement async batch mode
10. Create /contradict endpoint

---

# Requirements

Default similarity threshold = 0.3

Supported labels:

- ENTAIL
- NEUTRAL
- CONTRADICT
- PARTIAL_CONFLICT

Support:

?mode=sync

?mode=async

Must use NLIBackend abstraction.

---

# Testing Commands

pytest tests/unit/concord

curl -X POST localhost:8000/contradict

---

# Expected Outputs

* contradiction pairs generated
* labels returned correctly
* async mode works
* both NLI backends pass tests

---

# Git Commit

git add packages/ragguard-concord

git add tests/unit/concord

git commit -m "phase-2: implement concord contradiction engine"

STOP AFTER COMPLETION.