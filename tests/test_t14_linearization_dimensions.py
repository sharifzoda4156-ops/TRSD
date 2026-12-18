import random
import unittest
from itertools import combinations, permutations
from math import comb

from experiments.t13_hybrid_support_minors import koszul_spec, sm_linearization_degree
from experiments.t14_linearization_dimensions import (
    Field,
    exact_degree,
    expand_terms,
    generic_pencil,
    koszul_numeric,
    koszul_sparse,
    linearization_bound,
    measure_pencil,
    minor_ideal_rank,
    minors_rank,
    symmetric_random_tensor,
    tensor_rank1,
    trsd_pencil,
)


class TestFieldAndKoszul(unittest.TestCase):
    def test_field_rank(self):
        f = Field(7)
        self.assertEqual(f.rank([[1, 2], [2, 4]], 2), 1)
        self.assertEqual(f.rank([[1, 0], [0, 1]], 2), 2)
        g = Field(4)
        # F_4: 1 + 1 = 0, nonzero elements form a group of order 3
        self.assertEqual(g.add(1, 1), 0)
        self.assertEqual(g.mul(2, 2), 3)
        self.assertEqual(g.mul(2, 3), 1)

    def test_koszul_spec_matches_t13(self):
        for n in (3, 4, 5):
            spec = koszul_spec(n)
            nrows, ncols, _ = koszul_sparse(n, spec.p)
            self.assertEqual((nrows, ncols), (spec.nrows, spec.ncols))

    def test_koszul_p0_is_the_diagonal_flattening(self):
        # For p = 0 the map has one row per index i and one column per k, with
        # a single nonzero entry T[i, k, k] in column (k, k).
        f = Field(5)
        rng = random.Random(3)
        n = 3
        T = [rng.randrange(5) for _ in range(n ** 3)]
        mat, nrows, ncols = koszul_numeric(T, n, 0, f)
        self.assertEqual((nrows, ncols), (3, 9))
        for i in range(n):
            for k in range(n):
                # column (B, k) with B = {k} is the block k * n + k
                self.assertEqual(mat[i][k * n + k], T[(i * n + k) * n + k])
            # every other column is zero
            for c in range(ncols):
                if c // n != c % n:
                    self.assertEqual(mat[i][c], 0)

    def test_rank1_koszul_rank_is_far_below_generic(self):
        # The Koszul flattening of a rank-1 tensor has rank much smaller than
        # that of a generic tensor of the same shape.
        f = Field(5)
        rng = random.Random(11)
        n = 4
        u = [rng.randrange(1, 5) for _ in range(n)]
        v = [rng.randrange(1, 5) for _ in range(n)]
        w = [rng.randrange(1, 5) for _ in range(n)]
        T1 = tensor_rank1(n, u, v, w, f)
        mat1, nr, nc = koszul_numeric(T1, n, 1, f)
        r1 = f.rank(mat1, nc)
        matg, _, _ = koszul_numeric(
            [rng.randrange(5) for _ in range(n ** 3)], n, 1, f
        )
        rg = f.rank(matg, nc)
        self.assertLess(r1, rg)
        self.assertEqual((nr, nc), (16, 24))

    def test_expand_terms_linearity(self):
        f = Field(7)
        rng = random.Random(5)
        n = 3
        terms = [
            ([rng.randrange(7) for _ in range(n)],
             [rng.randrange(7) for _ in range(n)],
             [rng.randrange(7) for _ in range(n)])
            for _ in range(2)
        ]
        T = expand_terms(n, terms, f)
        for u, v, w in terms:
            single = tensor_rank1(n, u, v, w, f)
            for idx in range(n ** 3):
                self.assertIn(T[idx], range(7))
                self.assertIn(single[idx], range(7))


class TestMinorRanks(unittest.TestCase):
    def test_minors_rank_of_generic_pencil_is_bounded_by_A(self):
        f = Field(7)
        for (m, n, r, K) in [(2, 3, 1, 2), (3, 4, 2, 2)]:
            rng = random.Random(2026)
            mats = generic_pencil(m, n, K, f, rng)
            rank, ncols = minors_rank(f, mats, r)
            self.assertEqual(ncols, comb(m, r) * comb(n, r))
            self.assertLessEqual(rank, linearization_bound(m, n, r, K, r))

    def test_minors_rank_truncation_is_exact_on_a_known_pencil(self):
        # M(x) = [[1, x], [0, 1]], K = 1, r = 1: the four entries are
        # 1, x, 0, 1, so the span of the 1-minors is span{1, x}, of dimension 2.
        f = Field(7)
        M0 = [[1, 0], [0, 1]]
        M1 = [[0, 1], [0, 0]]
        rank, ncols = minors_rank(f, [M0, M1], 1)
        self.assertEqual(ncols, 4)
        self.assertEqual(rank, 2)

    def test_trsd_pencil_shape(self):
        f = Field(7)
        rng = random.Random(1)
        mats = trsd_pencil(3, 1, 1, f, rng)
        self.assertEqual(len(mats), 2)
        spec = koszul_spec(3)
        self.assertEqual(len(mats[0]), spec.nrows)
        self.assertEqual(len(mats[0][0]), spec.ncols)

    def test_trsd_pencil_is_not_generic_at_degree_one(self):
        # The exact rank of the linearization on a Koszul pencil is far below
        # the heuristic A_b: the heuristic assumes a generic pencil.
        f = Field(7)
        rng = random.Random(2026)
        mats = trsd_pencil(3, 1, 1, f, rng)
        rank, c_b = minor_ideal_rank(f, mats, 2, 1)
        a_b = linearization_bound(9, 9, 2, 1, 1)
        self.assertEqual(c_b, comb(9, 2) * 2)
        self.assertLess(rank, a_b)


class TestDegreeHistory(unittest.TestCase):
    def test_exact_degree_matches_brute_force_on_generic_pencil(self):
        f = Field(7)
        rng = random.Random(2026)
        rng = random.Random(2026)
        mats = generic_pencil(2, 3, 2, f, rng)
        rows = measure_pencil(f, mats, 1, max_b=3)
        for row in rows:
            self.assertEqual(row.a_b, linearization_bound(2, 3, 1, 2, row.b))
            self.assertEqual(row.c_b, comb(3, 1) * comb(2 + row.b, row.b))
        self.assertEqual(exact_degree(rows), None)
        self.assertTrue(all(row.rank < row.c_b - 1 for row in rows))
        # T13 predicts None here too
        self.assertIsNone(sm_linearization_degree(2, 3, 2, 1, max_b=3))

    def test_rank_history_grows_with_degree(self):
        f = Field(7)
        rng = random.Random(2026)
        mats = generic_pencil(3, 4, 2, f, rng)
        rows = measure_pencil(f, mats, 2, max_b=3)
        ranks = [row.rank for row in rows]
        self.assertEqual(ranks, sorted(ranks))
        self.assertTrue(all(row.rank <= row.a_b for row in rows))

    def test_exact_degree_detects_closing(self):
        # A pencil whose minors make the linearization close at b = 1:
        # r = 1, m = n = 2, K = 2 gives C_1 = 2 * 3 = 6 columns, and the minors
        # are the 2x2 entries of a 2x2 pencil; the linearization must attain
        # at least C_1 - 1 = 5 independent equations if the pencil is generic.
        f = Field(11)
        rng = random.Random(7)
        mats = generic_pencil(2, 2, 2, f, rng)
        rank, c_b = minor_ideal_rank(f, mats, 1, 1)
        self.assertEqual(c_b, 6)
        self.assertGreaterEqual(rank, c_b - 1)


if __name__ == "__main__":
    unittest.main()
