"""RAGGuard Legal RAG example — contract review Q&A.

Simulates a legal document Q&A system where:
1. Multiple contract versions are retrieved (deliberate temporal conflict).
2. Concord flags the contradiction between old and new termination clauses.
3. The LLM answer explicitly references the conflict.
4. Verify checks the citations in the generated answer.

Run with:
    python examples/legal_rag/contract_qa.py

No external services required (stub backends used).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from mistralai.client import Mistral
from ragguard.pipeline import PipelineConfig, RAGGuardPipeline
from ragguard_concord.nli.deberta import DeBERTaBackend
from ragguard_core.config import Settings

# ---------------------------------------------------------------------------
# Sample legal chunks — two versions of the same contract clause
# ---------------------------------------------------------------------------

def _iso(year: int, month: int, day: int) -> str:
    return datetime(year, month, day, tzinfo=UTC).isoformat()


LEGAL_CHUNKS = [
    {
        "id": "contract-v1-clause-8",
        "document": (
            "Section 8 — Termination.  Either party may terminate this "
            "Agreement with 30 days' written notice.  Upon termination, "
            "all outstanding invoices become immediately due and payable."
        ),
        "metadata": {
            "published_at": _iso(2022, 1, 15),
            "source": "contract-v1.pdf",
            "version": "1.0",
        },
        "distance": 0.08,
    },
    {
        "id": "contract-v2-clause-8",
        "document": (
            "Section 8 — Termination.  Either party may terminate this "
            "Agreement with 90 days' written notice (amended from 30 days "
            "per Amendment No. 2, dated March 2024).  Upon termination, "
            "outstanding invoices are payable within 60 days."
        ),
        "metadata": {
            "published_at": _iso(2024, 3, 1),
            "source": "contract-v2.pdf",
            "version": "2.0",
        },
        "distance": 0.10,
    },
    {
        "id": "contract-v2-clause-12",
        "document": (
            "Section 12 — Governing Law.  This Agreement shall be governed "
            "by the laws of the State of New York, without regard to its "
            "conflict of law provisions."
        ),
        "metadata": {
            "published_at": _iso(2024, 3, 1),
            "source": "contract-v2.pdf",
            "version": "2.0",
        },
        "distance": 0.25,
    },
    {
        "id": "black-law-termination",
        "document": (
            "Termination clause: a contractual provision specifying the "
            "conditions under which a contract may be ended by one or both "
            "parties, including notice periods and post-termination obligations."
        ),
        "metadata": {"evergreen": True, "source": "black-law-dictionary"},
        "distance": 0.45,
    },
]


# ---------------------------------------------------------------------------
# Real LLM Backend Wrapper
# ---------------------------------------------------------------------------




class MistralLLM:
    def __init__(self) -> None:
        settings = Settings()
        self.client = Mistral(api_key=settings.mistral_api_key)

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        model: str = "mistral-small-latest",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        response = await self.client.chat.complete_async(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "system", 
                    "content": (
                        system_prompt + 
                        "\n\nMake sure to cite your sources using numeric "
                        "brackets based on the Chunk number, e.g. [1] or [2]."
                    )
                },
                {"role": "user", "content": user_message},
            ]
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

async def main() -> None:
    print("=" * 65)
    print("RAGGuard Legal RAG — Contract Review Q&A")
    print("=" * 65)
    print()

    pipeline = RAGGuardPipeline(
        nli_backend=DeBERTaBackend(),
        llm_client=MistralLLM()
    )

    cfg = PipelineConfig(
        alpha=0.6,        # legal docs: slightly less bias toward semantic match
        beta=0.4,         # prefer more recent contract version
        halflife_days=1825,  # 5-year half-life — legal docs age slowly
        top_k=4,
        contradict_threshold=0.5,
        max_web_fetches=0,
    )

    query = "What is the notice period required to terminate the contract?"
    print(f"Query: {query}")
    print(f"Chunks submitted: {len(LEGAL_CHUNKS)}")
    print()

    result = await pipeline.run(
        query=query,
        chunks=LEGAL_CHUNKS,
        config=cfg,
    )

    # ── Chronos ranking ───────────────────────────────────────────────────────
    print("-" * 65)
    print("CHRONOS — Temporal Re-ranking")
    print("-" * 65)
    for i, rc in enumerate(result.ranked_chunks, 1):
        age = f"{rc.days_old}d" if rc.days_old is not None else "evergreen"
        meta = rc.metadata
        version = meta.get("version", "—")
        print(
            f"  #{i}  id={rc.id:<28}  "
            f"score={rc.final_score:.4f}  "
            f"age={age:<12}  "
            f"version={version}"
        )
    print()

    # ── Concord conflicts ─────────────────────────────────────────────────────
    print("-" * 65)
    print("CONCORD — Contradiction Detection")
    print("-" * 65)
    if result.conflict_pairs:
        for cr in result.conflict_pairs:
            print(f"  [{cr.label.value}]  confidence={cr.score:.2f}")
            print(f"    Chunk A (i={cr.pair.i}): {cr.chunk_i[:90]}...")
            print(f"    Chunk B (j={cr.pair.j}): {cr.chunk_j[:90]}...")
            print()
    else:
        print("  No contradictions detected (stub NLI always returns NEUTRAL).")
        print("  With a real DeBERTa NLI backend, the 30-day vs 90-day")
        print("  termination notice conflict would be flagged as CONTRADICT.")
    print()

    # ── LLM answer ────────────────────────────────────────────────────────────
    print("-" * 65)
    print(f"LLM — Answer  (conflicts_injected={result.conflicts_injected})")
    print("-" * 65)
    print(result.answer)
    print()

    # ── Verify output ─────────────────────────────────────────────────────────
    print("-" * 65)
    print("VERIFY — Citation Check")
    print("-" * 65)
    if result.verify_results:
        for vr in result.verify_results:
            print(
                f"  [{vr.label.value:<12}]  {vr.citation.raw!r:<35}  "
                f"confidence={vr.confidence:.3f}"
            )
            if vr.suggestion:
                print(f"              Suggestion: {vr.suggestion}")
    else:
        print("  No citations extracted from the answer.")
    print()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("-" * 65)
    print("PIPELINE SUMMARY")
    print("-" * 65)
    print(f"  Total latency  : {result.latency_ms:.1f} ms")
    for stage, ms in result.stage_latency_ms.items():
        print(f"    {stage:<12}: {ms:.1f} ms")
    print(f"  Conflicts      : {result.conflicts_injected}")
    print(f"  Citations      : {len(result.verify_results)}")
    print()

if __name__ == "__main__":
    asyncio.run(main())
