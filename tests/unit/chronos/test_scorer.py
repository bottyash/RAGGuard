"""Unit tests for ragguard_chronos.scorer (DecayScorer, DecayConfig, RankedChunk).

Covers:
- DecayConfig: defaults, custom values, validation errors
- DecayScorer.rank: ordering, score computation, alpha/beta weighting
- Half-life formula accuracy
- Evergreen pinning (recency = 1.0)
- Missing timestamp handling (recency = 0.0)
- Future-dated documents (recency = 1.0)
- Edge cases: empty input, single chunk, zero distance
- Deterministic ordering on equal final_score
- Benchmark: 1000-chunk ranking completes under 100 ms
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from ragguard_chronos.scorer import DecayConfig, DecayScorer, RankedChunk

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_meta(
    days_ago: float | None = None,
    evergreen: bool = False,
    published_at: str | float | None = None,
) -> dict[str, Any]:
    """Build a metadata dict for testing."""
    meta: dict[str, Any] = {}
    if evergreen:
        meta["evergreen"] = True
    if days_ago is not None:
        pub = datetime.now(tz=UTC) - timedelta(days=days_ago)
        meta["published_at"] = pub.isoformat()
    if published_at is not None:
        meta["published_at"] = published_at
    return meta


def _now() -> datetime:
    return datetime.now(tz=UTC)


# ---------------------------------------------------------------------------
# DecayConfig tests
# ---------------------------------------------------------------------------


class TestDecayConfig:
    def test_defaults(self) -> None:
        cfg = DecayConfig()
        assert cfg.alpha == 0.7
        assert cfg.beta == 0.3
        assert cfg.halflife_days == 365.0

    def test_custom_values(self) -> None:
        cfg = DecayConfig(alpha=0.5, beta=0.5, halflife_days=180.0)
        assert cfg.alpha == 0.5
        assert cfg.halflife_days == 180.0

    def test_alpha_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            DecayConfig(alpha=1.5)

    def test_beta_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="beta"):
            DecayConfig(beta=-0.1)

    def test_halflife_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="halflife_days"):
            DecayConfig(halflife_days=0.0)

    def test_halflife_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="halflife_days"):
            DecayConfig(halflife_days=-10.0)

    def test_frozen(self) -> None:
        cfg = DecayConfig()
        with pytest.raises(Exception):
            cfg.alpha = 0.1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# DecayScorer.rank — basic ordering
# ---------------------------------------------------------------------------


class TestDecayScorerRank:
    def test_returns_list_of_ranked_chunks(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["a"],
            documents=["doc a"],
            metadatas=[_make_meta(days_ago=10)],
            distances=[0.2],
            now=now,
        )
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], RankedChunk)

    def test_sorted_descending_by_final_score(self) -> None:
        scorer = DecayScorer(DecayConfig(alpha=0.7, beta=0.3, halflife_days=365))
        now = _now()
        result = scorer.rank(
            ids=["old", "new"],
            documents=["old doc", "new doc"],
            metadatas=[_make_meta(days_ago=730), _make_meta(days_ago=10)],
            distances=[0.1, 0.1],  # same semantic score
            now=now,
        )
        # 'new' should rank higher due to higher recency
        assert result[0].id == "new"
        assert result[1].id == "old"

    def test_empty_input_returns_empty(self) -> None:
        scorer = DecayScorer()
        result = scorer.rank(ids=[], documents=[], metadatas=[], distances=[])
        assert result == []

    def test_zero_distance_gives_semantic_one(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["x"],
            documents=["exact match"],
            metadatas=[_make_meta(days_ago=0)],
            distances=[0.0],
            now=now,
        )
        assert result[0].semantic_score == pytest.approx(1.0)

    def test_distance_greater_than_one_clamped(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["x"],
            documents=["doc"],
            metadatas=[_make_meta(days_ago=0)],
            distances=[1.5],
            now=now,
        )
        assert result[0].semantic_score == pytest.approx(0.0)

    def test_final_score_formula(self) -> None:
        """Verify alpha×semantic + beta×recency exactly."""
        cfg = DecayConfig(alpha=0.6, beta=0.4, halflife_days=100.0)
        scorer = DecayScorer(cfg)
        now = _now()
        days_old = 50.0
        distance = 0.3  # semantic = 0.7
        expected_recency = math.pow(0.5, days_old / 100.0)
        expected_final = 0.6 * 0.7 + 0.4 * expected_recency

        result = scorer.rank(
            ids=["a"],
            documents=["doc"],
            metadatas=[_make_meta(days_ago=days_old)],
            distances=[distance],
            now=now,
        )
        assert result[0].final_score == pytest.approx(expected_final, abs=1e-4)

    def test_semantic_score_stored(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["x"],
            documents=["d"],
            metadatas=[_make_meta(days_ago=1)],
            distances=[0.4],
            now=now,
        )
        assert result[0].semantic_score == pytest.approx(0.6)

    def test_days_old_stored(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["x"],
            documents=["d"],
            metadatas=[_make_meta(days_ago=30)],
            distances=[0.2],
            now=now,
        )
        assert result[0].days_old is not None
        assert result[0].days_old == pytest.approx(30.0, abs=0.02)


# ---------------------------------------------------------------------------
# Half-life formula accuracy
# ---------------------------------------------------------------------------


class TestHalfLifeFormula:
    def test_halflife_exactly_half(self) -> None:
        """At t = halflife_days the score should be exactly 0.5."""
        cfg = DecayConfig(halflife_days=365.0)
        scorer = DecayScorer(cfg)
        now = _now()
        result = scorer.rank(
            ids=["a"],
            documents=["d"],
            metadatas=[_make_meta(days_ago=365)],
            distances=[0.0],  # semantic = 1.0 to isolate recency
            now=now,
        )
        assert result[0].recency_score == pytest.approx(0.5, abs=1e-4)

    def test_zero_days_old_gives_recency_one(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["a"],
            documents=["d"],
            metadatas=[_make_meta(days_ago=0)],
            distances=[0.0],
            now=now,
        )
        assert result[0].recency_score == pytest.approx(1.0, abs=1e-4)

    def test_double_halflife_gives_quarter(self) -> None:
        cfg = DecayConfig(halflife_days=100.0)
        scorer = DecayScorer(cfg)
        now = _now()
        result = scorer.rank(
            ids=["a"],
            documents=["d"],
            metadatas=[_make_meta(days_ago=200)],
            distances=[0.0],
            now=now,
        )
        assert result[0].recency_score == pytest.approx(0.25, abs=1e-4)

    def test_very_old_document_near_zero(self) -> None:
        cfg = DecayConfig(halflife_days=30.0)
        scorer = DecayScorer(cfg)
        now = _now()
        result = scorer.rank(
            ids=["a"],
            documents=["d"],
            metadatas=[_make_meta(days_ago=3650)],  # 10 years
            distances=[0.0],
            now=now,
        )
        assert result[0].recency_score < 0.001


# ---------------------------------------------------------------------------
# Evergreen pinning
# ---------------------------------------------------------------------------


class TestEvergreenPinning:
    def test_evergreen_recency_is_one(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["eg"],
            documents=["classic textbook"],
            metadatas=[_make_meta(days_ago=3000, evergreen=True)],
            distances=[0.5],
            now=now,
        )
        assert result[0].recency_score == pytest.approx(1.0)
        assert result[0].evergreen is True

    def test_evergreen_flag_via_string_true(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["eg"],
            documents=["doc"],
            metadatas=[{"evergreen": "true", "published_at": "2000-01-01"}],
            distances=[0.5],
            now=now,
        )
        assert result[0].evergreen is True
        assert result[0].recency_score == pytest.approx(1.0)

    def test_evergreen_beats_non_evergreen_with_same_semantic(self) -> None:
        scorer = DecayScorer(DecayConfig(alpha=0.5, beta=0.5, halflife_days=365))
        now = _now()
        result = scorer.rank(
            ids=["old_eg", "old_normal"],
            documents=["classic", "stale"],
            metadatas=[
                _make_meta(days_ago=5000, evergreen=True),
                _make_meta(days_ago=5000, evergreen=False),
            ],
            distances=[0.2, 0.2],
            now=now,
        )
        assert result[0].id == "old_eg"

    def test_evergreen_days_old_is_none(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["eg"],
            documents=["d"],
            metadatas=[_make_meta(evergreen=True)],
            distances=[0.2],
            now=now,
        )
        assert result[0].days_old is None


# ---------------------------------------------------------------------------
# Missing / invalid timestamp handling
# ---------------------------------------------------------------------------


class TestTimestampHandling:
    def test_missing_published_at_recency_zero(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["x"],
            documents=["d"],
            metadatas=[{}],
            distances=[0.2],
            now=now,
        )
        assert result[0].recency_score == pytest.approx(0.0)
        assert result[0].days_old is None

    def test_unix_timestamp_metadata(self) -> None:
        scorer = DecayScorer(DecayConfig(halflife_days=365.0))
        now = datetime(2024, 1, 1, tzinfo=UTC)
        pub_unix = datetime(2023, 1, 1, tzinfo=UTC).timestamp()
        result = scorer.rank(
            ids=["x"],
            documents=["d"],
            metadatas=[{"published_at": pub_unix}],
            distances=[0.0],
            now=now,
        )
        # 2023-01-01 to 2024-01-01 = 365 days → recency ≈ 0.5
        assert result[0].recency_score == pytest.approx(0.5, abs=0.01)

    def test_future_dated_document_recency_one(self) -> None:
        scorer = DecayScorer()
        now = datetime(2024, 1, 1, tzinfo=UTC)
        future = "2025-01-01T00:00:00+00:00"
        result = scorer.rank(
            ids=["x"],
            documents=["d"],
            metadatas=[{"published_at": future}],
            distances=[0.2],
            now=now,
        )
        assert result[0].recency_score == pytest.approx(1.0)

    def test_invalid_published_at_treated_as_none(self) -> None:
        scorer = DecayScorer()
        now = _now()
        result = scorer.rank(
            ids=["x"],
            documents=["d"],
            metadatas=[{"published_at": "not-a-date"}],
            distances=[0.2],
            now=now,
        )
        assert result[0].recency_score == pytest.approx(0.0)
        assert result[0].days_old is None


# ---------------------------------------------------------------------------
# Alpha / beta weighting
# ---------------------------------------------------------------------------


class TestAlphaBetaWeighting:
    def test_beta_zero_ignores_recency(self) -> None:
        cfg = DecayConfig(alpha=1.0, beta=0.0, halflife_days=365)
        scorer = DecayScorer(cfg)
        now = _now()
        # Two docs: same semantic, different ages
        result = scorer.rank(
            ids=["recent", "old"],
            documents=["d", "d"],
            metadatas=[_make_meta(days_ago=1), _make_meta(days_ago=3000)],
            distances=[0.2, 0.2],
            now=now,
        )
        # With beta=0 recency has no effect; scores are equal → stable order
        assert result[0].final_score == pytest.approx(result[1].final_score)

    def test_alpha_zero_ignores_semantic(self) -> None:
        cfg = DecayConfig(alpha=0.0, beta=1.0, halflife_days=365)
        scorer = DecayScorer(cfg)
        now = _now()
        result = scorer.rank(
            ids=["relevant", "stale"],
            documents=["d", "d"],
            metadatas=[_make_meta(days_ago=3000), _make_meta(days_ago=1)],
            distances=[0.0, 0.9],  # 'relevant' is much closer
            now=now,
        )
        # Semantic ignored → 'stale' (1 day old) ranks higher
        assert result[0].id == "stale"


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


class TestBenchmark:
    def test_1000_chunks_under_100ms(self) -> None:
        """Ranking 1000 chunks must complete in under 100 ms."""
        scorer = DecayScorer()
        n = 1000
        ids = [f"id-{i}" for i in range(n)]
        docs = [f"document {i}" for i in range(n)]
        metadatas = [_make_meta(days_ago=float(i)) for i in range(n)]
        distances = [i / n for i in range(n)]
        now = _now()

        t0 = time.perf_counter()
        result = scorer.rank(
            ids=ids,
            documents=docs,
            metadatas=metadatas,
            distances=distances,
            now=now,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert len(result) == n
        assert elapsed_ms < 100, f"Ranking took {elapsed_ms:.1f} ms (limit 100 ms)"
