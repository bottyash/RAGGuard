"""Unit tests for ragguard_concord.pairs (PairBuilder, ChunkPair).

Covers:
- C(K,2) pair count formula
- Pair index ordering (i < j always)
- Cosine similarity computation accuracy
- Pruning: pairs below threshold are discarded
- Pruning: pairs above threshold are kept
- No embeddings → all pairs kept regardless of threshold
- Edge cases: 0 chunks, 1 chunk, exactly 2 chunks
- Custom sim_threshold validation
- expected_pairs() helper
"""

from __future__ import annotations

import math

import pytest
from ragguard_concord.pairs import ChunkPair, PairBuilder


def _unit_vec(n: int, idx: int) -> list[float]:
    """Return a unit basis vector of length n with 1.0 at position idx."""
    v = [0.0] * n
    v[idx] = 1.0
    return v


def _uniform_vec(n: int, val: float = 1.0) -> list[float]:
    """Return a vector with all entries = val, then normalise."""
    raw = [val] * n
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class TestPairCount:
    def test_c_3_2_gives_3_pairs(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(["a", "b", "c"])
        assert len(pairs) == 3

    def test_c_4_2_gives_6_pairs(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(["a", "b", "c", "d"])
        assert len(pairs) == 6

    def test_c_5_2_gives_10_pairs(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(["a", "b", "c", "d", "e"])
        assert len(pairs) == 10

    def test_expected_pairs_helper(self) -> None:
        pb = PairBuilder()
        assert pb.expected_pairs(5) == 10
        assert pb.expected_pairs(2) == 1
        assert pb.expected_pairs(0) == 0


class TestPairOrdering:
    def test_i_always_less_than_j(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(["a", "b", "c", "d"])
        for p in pairs:
            assert p.i < p.j

    def test_pairs_sorted_by_i_then_j(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(["a", "b", "c"])
        assert [(p.i, p.j) for p in pairs] == [(0, 1), (0, 2), (1, 2)]

    def test_chunk_pair_is_frozen(self) -> None:
        cp = ChunkPair(i=0, j=1, similarity=0.9)
        with pytest.raises(Exception):
            cp.i = 5  # type: ignore[misc]


class TestEdgeCases:
    def test_zero_chunks_returns_empty(self) -> None:
        pb = PairBuilder()
        assert pb.build([]) == []

    def test_one_chunk_returns_empty(self) -> None:
        pb = PairBuilder()
        assert pb.build(["only"]) == []

    def test_two_chunks_returns_one_pair(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(["a", "b"])
        assert len(pairs) == 1
        assert pairs[0].i == 0
        assert pairs[0].j == 1


class TestCosineComputation:
    def test_identical_vectors_similarity_one(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        v = [1.0, 0.0, 0.0]
        pairs = pb.build(["a", "b"], embeddings=[v, v])
        assert pairs[0].similarity == pytest.approx(1.0)

    def test_orthogonal_vectors_similarity_zero(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(
            ["a", "b"],
            embeddings=[_unit_vec(3, 0), _unit_vec(3, 1)],
        )
        assert pairs[0].similarity == pytest.approx(0.0, abs=1e-9)

    def test_opposite_vectors_similarity_negative_one(self) -> None:
        # At threshold 0.0 pairs with negative similarity are pruned (sim < threshold).
        # Use threshold=-1.0 equivalent — set to 0.0 and verify sim is negative.
        pb = PairBuilder(sim_threshold=0.0)
        # Verify internal _cosine helper directly
        result = pb._cosine([1.0, 0.0], [-1.0, 0.0])
        assert result == pytest.approx(-1.0, abs=1e-9)

    def test_zero_norm_vector_gives_zero_similarity(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        pairs = pb.build(
            ["a", "b"],
            embeddings=[[0.0, 0.0], [1.0, 0.0]],
        )
        assert pairs[0].similarity == pytest.approx(0.0)


class TestCosinePruning:
    def test_low_sim_pair_pruned(self) -> None:
        """Orthogonal vectors → similarity 0.0 → pruned at threshold 0.3."""
        pb = PairBuilder(sim_threshold=0.3)
        pairs = pb.build(
            ["a", "b"],
            embeddings=[_unit_vec(3, 0), _unit_vec(3, 1)],
        )
        assert len(pairs) == 0

    def test_high_sim_pair_kept(self) -> None:
        """Identical vectors → similarity 1.0 → kept."""
        pb = PairBuilder(sim_threshold=0.3)
        v = [1.0, 0.0, 0.0]
        pairs = pb.build(["a", "b"], embeddings=[v, v])
        assert len(pairs) == 1

    def test_exactly_at_threshold_kept(self) -> None:
        """Similarity exactly equal to threshold should be kept (≥ check)."""
        # cos([1,0], [0.5, 0.866]) ≈ 0.5 → kept at threshold 0.5
        import math

        v1 = [1.0, 0.0]
        angle = math.radians(60)
        v2 = [math.cos(angle), math.sin(angle)]
        pb = PairBuilder(sim_threshold=0.5)
        pairs = pb.build(["a", "b"], embeddings=[v1, v2])
        assert len(pairs) == 1
        assert pairs[0].similarity == pytest.approx(0.5, abs=1e-4)

    def test_no_embeddings_no_pruning(self) -> None:
        """Without embeddings all pairs are kept regardless of threshold."""
        pb = PairBuilder(sim_threshold=0.99)
        pairs = pb.build(["a", "b", "c"])
        assert len(pairs) == 3
        assert all(p.similarity is None for p in pairs)

    def test_partial_pruning_three_chunks(self) -> None:
        """Two pairs kept, one pruned in a 3-chunk set."""
        pb = PairBuilder(sim_threshold=0.5)
        # (0,1): identical → sim 1.0 → kept
        # (0,2): orthogonal → sim 0.0 → pruned
        # (1,2): orthogonal → sim 0.0 → pruned
        embeddings = [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
        pairs = pb.build(["a", "b", "c"], embeddings=embeddings)
        assert len(pairs) == 1
        assert pairs[0].i == 0 and pairs[0].j == 1


class TestValidation:
    def test_negative_threshold_raises(self) -> None:
        with pytest.raises(ValueError, match="sim_threshold"):
            PairBuilder(sim_threshold=-0.1)

    def test_threshold_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="sim_threshold"):
            PairBuilder(sim_threshold=1.1)

    def test_zero_threshold_keeps_all(self) -> None:
        pb = PairBuilder(sim_threshold=0.0)
        embeddings = [_unit_vec(3, i) for i in range(3)]
        pairs = pb.build(["a", "b", "c"], embeddings=embeddings)
        assert len(pairs) == 3
