"""RAGGuard Quickstart — end-to-end pipeline demo.

Demonstrates the full RAGGuard safety pipeline without any running services:

    Chronos → Concord → LLM (stub) → Verify

Run with:
    python examples/quickstart.py

No API keys or external services are required.  The demo uses in-process
stub backends (_NullLLM, _StubNLIBackend) so you can explore the output
format and pipeline behaviour immediately.

For production use, replace the stubs with real backends:
    - NLIBackend → DeBERTa-v3-base via HuggingFace transformers
    - LLM → Mistral AI client (set MISTRAL_API_KEY)
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from ragguard.pipeline import PipelineConfig, RAGGuardPipeline

# ---------------------------------------------------------------------------
# Sample chunks — finance / macro topic with a deliberate contradiction
# ---------------------------------------------------------------------------

def _iso(year: int, month: int, day: int) -> str:
    return datetime(year, month, day, tzinfo=UTC).isoformat()


SAMPLE_CHUNKS = [
    {
        "id": "reuters-2024-03",
        "document": (
            "The Federal Reserve raised the federal funds rate by 25 basis "
            "points at its March 2024 meeting, bringing the target range to "
            "5.25–5.50%. Fed Chair Powell signalled further hikes may follow."
        ),
        "metadata": {"published_at": _iso(2024, 3, 20), "source": "reuters.com"},
        "distance": 0.10,
    },
    {
        "id": "bloomberg-2024-09",
        "document": (
            "The Federal Reserve cut interest rates by 50 basis points in "
            "September 2024 — a larger-than-expected move — bringing the "
            "target range to 4.75–5.00%. This marked the first rate cut "
            "since March 2020."
        ),
        "metadata": {"published_at": _iso(2024, 9, 18), "source": "bloomberg.com"},
        "distance": 0.15,
    },
    {
        "id": "ft-2024-06",
        "document": (
            "Consumer price inflation in the US fell to 3.3% in May 2024, "
            "down from its 2022 peak of 9.1%. The Fed expressed cautious "
            "optimism but stressed data dependency."
        ),
        "metadata": {"published_at": _iso(2024, 6, 12), "source": "ft.com"},
        "distance": 0.28,
    },
    {
        "id": "stale-2019",
        "document": (
            "The Federal Reserve cut rates to near zero in 2019 in response "
            "to global trade uncertainty and slowing growth."
        ),
        "metadata": {"published_at": _iso(2019, 10, 30), "source": "wsj.com"},
        "distance": 0.35,
    },
    {
        "id": "evergreen-def",
        "document": (
            "The federal funds rate is the interest rate at which depository "
            "institutions lend reserve balances to other institutions overnight."
        ),
        "metadata": {"evergreen": True},
        "distance": 0.40,
    },
]


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

async def main() -> None:
    print("=" * 60)
    print("RAGGuard Quickstart — full pipeline demo")
    print("=" * 60)
    print()

    # Pipeline with default stub backends (no API keys needed)
    pipeline = RAGGuardPipeline()

    # Per-request config — prefer recent chunks, enable some web verification
    cfg = PipelineConfig(
        alpha=0.7,
        beta=0.3,
        halflife_days=365,
        top_k=4,
        contradict_threshold=0.5,
        max_web_fetches=0,   # set > 0 to enable live URL checks
    )

    query = "What is the current US interest rate policy?"
    print(f"Query: {query}")
    print(f"Chunks submitted: {len(SAMPLE_CHUNKS)}")
    print()

    result = await pipeline.run(
        query=query,
        chunks=SAMPLE_CHUNKS,
        config=cfg,
    )

    # ── Chronos output ────────────────────────────────────────────────────────
    print("-" * 60)
    print("CHRONOS — Temporal Re-ranking")
    print("-" * 60)
    for i, rc in enumerate(result.ranked_chunks, 1):
        age = f"{rc.days_old}d" if rc.days_old is not None else "evergreen"
        print(
            f"  #{i:2}  id={rc.id:<22}  "
            f"score={rc.final_score:.4f}  "
            f"age={age}"
        )
    print()

    # ── Concord output ────────────────────────────────────────────────────────
    print("-" * 60)
    print("CONCORD — Contradiction Detection")
    print("-" * 60)
    if result.conflict_pairs:
        for cr in result.conflict_pairs:
            print(f"  [{cr.label.value}] score={cr.score:.2f}")
            print(f"    A: {cr.chunk_i[:80]}...")
            print(f"    B: {cr.chunk_j[:80]}...")
    else:
        print("  No contradictions detected.")
    print()

    # ── LLM output ────────────────────────────────────────────────────────────
    print("-" * 60)
    print(f"LLM — Answer (conflicts_injected={result.conflicts_injected})")
    print("-" * 60)
    print(result.answer[:500])
    print()

    # ── Verify output ─────────────────────────────────────────────────────────
    print("-" * 60)
    print("VERIFY — Citation Check")
    print("-" * 60)
    if result.verify_results:
        for vr in result.verify_results:
            print(
                f"  [{vr.label.value}]  {vr.citation.raw!r:30}  "
                f"confidence={vr.confidence:.3f}"
            )
    else:
        print("  No citations found in the answer.")
    print()

    # ── Pipeline summary ──────────────────────────────────────────────────────
    print("-" * 60)
    print("PIPELINE SUMMARY")
    print("-" * 60)
    print(f"  Total latency  : {result.latency_ms:.1f} ms")
    for stage, ms in result.stage_latency_ms.items():
        print(f"    {stage:<10}: {ms:.1f} ms")
    print(f"  Conflicts      : {result.conflicts_injected}")
    print(f"  Citations      : {len(result.verify_results)}")
    print(f"  Warnings       : {result.warnings or 'none'}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
