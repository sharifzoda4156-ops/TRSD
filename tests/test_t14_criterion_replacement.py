"""Unit tests for experiments/t14_criterion_replacement.py."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t14_exact_linearization_rank import formula_A_b, generic_pencil
from experiments.t14_criterion_replacement import (
    CriterionRow,
    criterion_row,
    enumeration_grid,
    n_equations_bound,
    planted_check,
    planted_rank_r_pencil,
    rank_profile,
    summarise,
)


class TestT14CriterionReplacement(unittest.TestCase):
    def test_n_equations_bound_matches_measured_rows(self):
        # The number of Support Minors identities actually built must equal the bound.
        q = 101
        for m_mat, n_prime, r, K, b in ((4, 4, 2, 1, 1), (5, 5, 2, 1, 2), (6, 6, 3, 1, 1)):
            pencil = generic_pencil(__import__("random").Random(7), m_mat, n_prime, K, q)
            n_eqs, _, _ = rank_profile(pencil, r, b, q, n_prime)
            self.assertEqual(n_eqs, n_equations_bound(m_mat, n_prime, r, K, b))

    def test_planted_point_has_rank_r_and_one_dimensional_kernel(self):
        # A pencil with a rank-r point gives rank_b = C_b - 1: the Plucker vector is read.
        for m_mat, n_mat, r, K, b, expected_kernel in (
            (4, 4, 2, 2, 1, 1),
            (5, 5, 2, 1, 1, 1),
            (6, 6, 3, 1, 1, 1),
        ):
            chk = planted_check(101, m_mat, n_mat, r, K, b)
            self.assertEqual(chk["rank_at_some_x"], r)
            self.assertEqual(chk["C_b"] - chk["rank_planted"], expected_kernel)
            # a generic pencil of the same shape has trivial kernel
            self.assertEqual(chk["C_b"] - chk["rank_generic"], 0)

    def test_rank_distinguishes_planted_from_generic(self):
        # Same shape, same b: planted rank = C_b - 1, generic rank = C_b.
        row_planted = criterion_row(3, 4, 4, 2, 2, 1, planted=True)
        row_generic = criterion_row(3, 4, 4, 2, 2, 1, planted=False)
        self.assertEqual(row_planted.C_b, row_generic.C_b)
        self.assertEqual(row_planted.rank_b, row_planted.C_b - 1)
        self.assertEqual(row_generic.rank_b, row_generic.C_b)

    def test_formula_A_b_gives_false_no_against_exact_rank(self):
        # Concrete disagreement from the grid: T13 says no, the measured rank is C_b.
        row = criterion_row(3, 9, 9, 2, 1, 2)
        self.assertEqual(row.C_b, 108)
        self.assertEqual(row.rank_b, 108)
        self.assertEqual(row.formula_A_b, -4158)
        self.assertFalse(row.heuristic_ok)
        self.assertTrue(row.exact_ok)

    def test_formula_A_b_can_be_negative(self):
        row = criterion_row(3, 9, 5, 2, 1, 2)
        self.assertLess(row.formula_A_b, 0)
        self.assertGreater(row.rank_b, 0)

    def test_bound_agrees_with_measured_rank_on_small_grid(self):
        # The number-of-rows bound never contradicts the measured rank.
        grid = enumeration_grid(max_cols=60, max_eqs=8000)
        self.assertGreater(len(grid), 10)
        rows = [criterion_row(*case) for case in grid]
        self.assertEqual(summarise(rows)["bound_mismatch"], 0)

    def test_rank_never_falls_below_C_b_minus_1_on_grid(self):
        # Over the grid the rank is C_b or C_b - 1 only.
        grid = enumeration_grid(max_cols=60, max_eqs=8000)
        for case in grid:
            row = criterion_row(*case)
            self.assertIn(row.rank_b, (row.C_b, row.C_b - 1), msg=str(case))

    def test_content_model(self):
        # content_b = rank_b - rank_{b-1}; the content criterion is a property of the system.
        row = criterion_row(3, 5, 5, 2, 1, 2)
        self.assertEqual(row.content, row.rank_b - row.rank_lower)
        self.assertLessEqual(row.rank_b, row.C_b)
        self.assertGreaterEqual(row.rank_lower, 0)

    def test_criterion_row_flags(self):
        row = CriterionRow(
            n=3, m_mat=4, n_prime=4, r=2, K=1, b=1, planted=False,
            C_b=18, n_eqs=48, rank_b=17, rank_lower=0,
            formula_A_b=64,
        )
        self.assertTrue(row.heuristic_ok)
        self.assertTrue(row.exact_ok)
        self.assertTrue(row.content_ok)
        self.assertTrue(row.bound_ok)
        self.assertEqual(row.kernel_dim, 1)
        d = row.as_dict()
        self.assertEqual(d["content"], 17)
        self.assertEqual(d["kernel_dim"], 1)

    def test_corridor_point_bound_still_permissive(self):
        # n=7 corridor point: the row bound holds at b=1, so it does not close the corridor.
        from experiments.t13_hybrid_support_minors import koszul_spec
        import math

        spec = koszul_spec(7)
        m = min(spec.nrows, spec.ncols)
        r_res, K = 240, 70
        c1 = math.comb(m, r_res) * math.comb(K + 1, 1)
        bound = n_equations_bound(m, m, r_res, K, 1)
        self.assertGreaterEqual(bound, c1 - 1)
        self.assertEqual(formula_A_b(m, m, K, r_res, 1), 35886606525)

    def test_planted_pencil_shape(self):
        pencil = planted_rank_r_pencil(101, 4, 4, 2, 2, seed=11)
        self.assertEqual(len(pencil), 3)
        self.assertEqual(len(pencil[0]), 4)
        self.assertEqual(len(pencil[0][0]), 4)


if __name__ == "__main__":
    unittest.main()
