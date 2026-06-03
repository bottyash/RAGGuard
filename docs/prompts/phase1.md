Read MASTER_PROMPT.md first.

Follow all global rules before coding.

Stop after tests and git instructions.

# Phase 1 — Chronos Temporal Decay Engine

## Goal

Implement the Temporal Decay retrieval layer.

## Files To Modify

packages/ragguard-chronos/*
tests/unit/chronos/*

## Tasks

1. Implement ChromaAdapter
2. Implement DecayScorer
3. Implement half-life scoring
4. Implement EvergreenFilter
5. Implement inheritance rules
6. Create /retrieve endpoint
7. Add alpha/beta weighting
8. Add benchmark suite
9. Add unit tests

## Core Formula

score = α × semantic_similarity
+ β × temporal_recency

recency(t) = 0.5^(days_old / halflife_days)

## Requirements

* Configurable half-life
* Configurable α and β
* Chroma metadata support
* Deterministic ranking

## Testing Commands

pytest tests/unit/chronos

curl -X POST localhost:8000/retrieve

## Expected Outputs

* Re-ranked chunks
* Decay scores returned
* Evergreen support works
* Latency under target budget

## Git Commit

git add packages/ragguard-chronos

git commit -m "phase-1: implement chronos temporal decay engine"

STOP AFTER COMPLETION.
