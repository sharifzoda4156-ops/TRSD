"""Unit tests for experiments/t14_exact_linearization_rank.py."""

from itertools import combinations
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t13_hybrid_support_minors import koszul_spec, sm_linearization_degree
from experiments.t14_exact_linearization_rank import (
    column_linearization_reports,
    column_minor_identities,
    formula_A_b,
    generic_pencil,
    koszul_cols,
    koszul_matrix,
    koszul_rank,
    koszul_rows,
    linearization_reports,
    minor_identities,
    model_vs_formula_table,
    r_minor_sets,
    random_rank_tensor,
    random_tensor,
    rank_mod,
    trsd_pencil,
)


def planted_pencil(q, m_mat, n_mat, r, K, seed):
    """Pencil M(x) = M0 + sum x_i M_i with rank(M(x*)) = r at a known x*."""
    rng = random.Random(seed)
    mats = [[[rng.randrange(q) for _ in range(n_mat)] for _ in range(m_mat)] for _ in range(K)]
    target = [[0] * n_mat for _ in range(m_mat)]
    for t in range(r):
        target[t][t] = rng.randrange(1, q)
    xstar = [rng.randrange(1, q) for _ in range(K)]
    m0 = [
        [
            (target[i][j] - sum(xstar[t] * mats[t][i][j] for t in range(K))) % q
            for j in range(n_mat)
        ]
        for i in range(m_mat)
    ]
    return [m0] + mats, xstar


class TestT14ExactLinearizationRank(unittest.TestCase):
    def test_koszul_shape_matches_t13_spec(self):
        # The Koszul flattening K_p(T) must have the shape koszul_spec from T13 predicts.
        for n in (3, 4, 5, 6, 7, 8):
            spec = koszul_spec(n)
            self.assertEqual(len(koszul_rows(n, spec.p)), spec.nrows)
            self.assertEqual(len(koszul_cols(n, spec.p)), spec.ncols)

    def test_koszul_rank_of_rank_r_tensor_is_r_times_step(self):
        # A tensor of CP rank r has K_p(T) of rank exactly r * step (Koszul flattening identity).
        q = 251
        spec = koszul_spec(3)
        for r in (1, 2, 3):
            rng = random.Random(2026 + r)
            for _ in range(3):
                tensor = random_rank_tensor(rng, 3, r, q)
                self.assertEqual(koszul_rank(tensor, 3, spec.p, q), r * spec.step)

    def test_rank_mod_basic(self):
        self.assertEqual(rank_mod([[1, 2, 3], [2, 4, 6], [1, 0, 1]], 251), 2)
        self.assertEqual(rank_mod([[0, 0], [0, 0]], 101), 0)
        self.assertEqual(rank_mod([[1, 0], [0, 1]], 7), 2)

    def test_minor_identities_vanish_at_planted_rank_r_point(self):
        # The r-minor (rows x cols) vector of a rank-r matrix satisfies every Support Minors
        # identity: sum_t (-1)^t M[Rs_t, Ts_t] * (r-minor without t) = 0.
        q, m_mat, n_mat, r, K = 101, 4, 4, 2, 1
        pencil, xstar = planted_pencil(q, m_mat, n_mat, r, K, seed=3)
        ident, pairs = minor_identities(pencil, r, n_mat, m_mat, q)
        self.assertTrue(ident)
        mx = [
            [
                (pencil[0][i][j] + sum(xstar[t] * pencil[t + 1][i][j] for t in range(K))) % q
                for j in range(n_mat)
            ]
            for i in range(m_mat)
        ]
        values = [self._minor(mx, rs, cs, q) for rs, cs in pairs]
        self.assertTrue(any(values), "planted point must have a nonzero r-minor")
        for terms in ident:
            total = 0
            for coeff, ci in terms:
                poly = 0
                for mono, coef in coeff.items():
                    val = coef
                    for t in mono:
                        val = val * xstar[t] % q
                    poly = (poly + val) % q
                total = (total + poly * values[ci]) % q
            self.assertEqual(total, 0)

    @staticmethod
    def _minor(matrix, rows_idx, cols_idx, q):
        size = len(rows_idx)
        a = [[matrix[rows_idx[i]][cols_idx[j]] for j in range(size)] for i in range(size)]
        sign = 1
        det = 1
        for c in range(size):
            piv = None
            for i in range(c, size):
                if a[i][c] % q:
                    piv = i
                    break
            if piv is None:
                return 0
            if piv != c:
                a[c], a[piv] = a[piv], a[c]
                sign = -sign
            det = det * a[c][c] % q
            inv = pow(a[c][c], q - 2, q)
            for i in range(c + 1, size):
                f = a[i][c] * inv % q
                for j in range(c, size):
                    a[i][j] = (a[i][j] - f * a[c][j]) % q
        return det * sign % q

    def test_column_count_matches_t13_C_b(self):
        # In the T13 convention the number of unknowns is exactly C(n', r) * C(K + b, b),
        # i.e. the C_b used by sm_linearization_degree.
        import math

        q, m_mat, n_mat, r, K = 101, 4, 4, 2, 1
        rng = random.Random(5)
        pencil = generic_pencil(rng, m_mat, n_mat, K, q)
        for rep in column_linearization_reports(pencil, r, (1, 2), q):
            expected = math.comb(n_mat, r) * math.comb(K + rep.b, rep.b)
            self.assertEqual(rep.n_cols, expected)

    def test_full_row_col_model_has_more_unknowns(self):
        # The complete model indexes r-minors by (rows, cols), so it has C(m,r)*C(n',r)
        # Plucker variables -- strictly more than T13's column-only C(n',r).
        q, m_mat, n_mat, r, K = 101, 4, 4, 2, 1
        rng = random.Random(5)
        pencil = generic_pencil(rng, m_mat, n_mat, K, q)
        rep = linearization_reports(pencil, r, (1,), q)[0]
        self.assertEqual(rep.n_cols, len(r_minor_sets(m_mat, n_mat, r)) * (K + 1))

    def test_planted_point_kernel_is_one_dimensional(self):
        # With a planted rank-r point the linearized system must have a one-dimensional
        # kernel: exact rank = C_b - 1 with the T13 column convention.
        q, m_mat, n_mat, r, K = 101, 4, 4, 2, 1
        pencil, _ = planted_pencil(q, m_mat, n_mat, r, K, seed=11)
        rep = column_linearization_reports(pencil, r, (1,), q)[0]
        self.assertEqual(rep.exact_rank, rep.n_cols - 1)
        self.assertFalse(rep.full_column_rank)

    def test_random_pencil_kernel_is_trivial(self):
        # A random pencil has no rank-r point, so the linearized system has trivial kernel.
        q, m_mat, n_mat, r, K = 101, 5, 5, 2, 1
        rng = random.Random(7)
        pencil = generic_pencil(rng, m_mat, n_mat, K, q)
        rep = column_linearization_reports(pencil, r, (1,), q)[0]
        self.assertEqual(rep.exact_rank, rep.n_cols)

    def test_heuristic_disagrees_with_exact_rank(self):
        # T13 decides linearization by A_b >= C_b - 1. The exact rank can equal C_b - 1 while
        # the formula says A_b < C_b - 1, i.e. the heuristic can report a false negative.
        q, m_mat, n_mat, r, K = 101, 4, 4, 2, 2
        pencil, _ = planted_pencil(q, m_mat, n_mat, r, K, seed=21)
        rep = column_linearization_reports(pencil, r, (1,), q)[0]
        self.assertEqual(rep.exact_rank, rep.n_cols - 1)
        self.assertLess(rep.formula_A_b, rep.n_cols - 1)
        self.assertIsNotNone(formula_A_b(m_mat, n_mat, K, r, 1))

    def test_formula_can_be_negative(self):
        # A famous defect of the inclusion-exclusion count: A_b can be negative.
        # n=3 Koszul point from the previous T14 step: 9x9, K=1, r=4, b=2.
        self.assertLess(formula_A_b(9, 9, 1, 4, 2), 0)

    def test_corridor_point_unmeasured_but_formula_underflows_criterion(self):
        # At the T13 corridor point (n=7, R=14, m=273, k=2 -> r=240, K=70) the exact rank
        # cannot be computed here. What can be checked: the T13 criterion stays false for
        # every b <= 12, which is exactly why T13 falls back to BruteKer there.
        self.assertIsNone(sm_linearization_degree(245, 245, 70, 240, max_b=12))

    def test_model_vs_formula_table_contains_disagreement(self):
        table = model_vs_formula_table(seed=2026)
        self.assertTrue(table)
        self.assertTrue(any(row["disagree"] for row in table))

    def test_koszul_pencil_shape_and_structure(self):
        # The TRSD pencil is built from Koszul flattenings of independent tensors.
        rng = random.Random(13)
        pencil = trsd_pencil(rng, 3, 1, 1, 101)
        self.assertEqual(len(pencil), 2)
        for matrix in pencil:
            self.assertEqual(len(matrix), 9)
            self.assertEqual(len(matrix[0]), 9)

    def test_koszul_matrix_entries_are_signs_times_tensor(self):
        # Every entry of K_p(T) is 0 or +/- a tensor coordinate (mod q).
        q = 101
        tensor = [i % q for i in range(27)]
        matrix = koszul_matrix(tensor, 3, 1, q)
        allowed = {0}
        for value in tensor:
            allowed.add(value % q)
            allowed.add((-value) % q)
        for row in matrix:
            for value in row:
                self.assertIn(value % q, allowed)
        self.assertEqual(len(matrix), len(koszul_rows(3, 1)))
        self.assertEqual(len(matrix[0]), len(koszul_cols(3, 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
