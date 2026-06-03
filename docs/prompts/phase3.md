Read MASTER_PROMPT.md first.

Follow all global rules before coding.

Do not modify unrelated files.

Stop after tests and git commit instructions.

# Phase 3 — Verify (Citation Verification Engine)

## Goal

Build a citation verification engine capable of detecting hallucinated references.

---

# Files To Modify

packages/ragguard-verify/ragguard_verify/extractor.py

packages/ragguard-verify/ragguard_verify/corpus.py

packages/ragguard-verify/ragguard_verify/web.py

packages/ragguard-verify/ragguard_verify/flagger.py

packages/ragguard-verify/ragguard_verify/router.py

tests/unit/verify/*

---

# Tasks

1. Build CitationExtractor
2. Support citation styles:
   - [1]
   - (Author, Year)
   - Footnotes
   - URLs
3. Implement LLM extraction fallback
4. Build CorpusVerifier
5. Build WebVerifier
6. Enforce verification budget
7. Add timeout circuit breaker
8. Build HallucinationFlagger
9. Add closest-match suggestions
10. Create /verify endpoint

---

# Required Labels

VERIFIED

HALLUCINATED

UNVERIFIED

PARTIAL

---

# Requirements

MAX_WEB_FETCHES default = 5

Never auto-correct citations.

Only suggest nearest match.

Circuit breaker required.

---

# Testing Commands

pytest tests/unit/verify

curl -X POST localhost:8000/verify

---

# Expected Outputs

* citation extraction works
* hallucinations detected
* budget enforced
* timeout handling works

---

# Git Commit

git add packages/ragguard-verify

git add tests/unit/verify

git commit -m "phase-3: implement citation verification engine"

STOP AFTER COMPLETION.