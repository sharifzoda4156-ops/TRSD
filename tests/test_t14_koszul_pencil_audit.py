"""Unit tests for experiments/t14_koszul_pencil_audit.py (T14, step 3)."""

import functools
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t13_hybrid_support_minors import koszul_spec, sm_linearization_degree
from experiments.t14_exact_linearization_rank import (
    formula_A_b,
    koszul_matrix,
    random_tensor,
)
from experiments.t14_criterion_replacement import n_equations_bound
from experiments.t14_koszul_pencil_audit import (
    KoszulPencilRow,
    corridor_audit,
    degenerate_column_minor_cases,
    explain_A_b,
    formula_A_b_break,
    formula_A_b_terms,
    formula_A_plus,
    koszul_audit_grid,
    koszul_audit_row,
    koszul_audit_rows,
    koszul_pencil,
    rank_capped_by_m,
    summarise_koszul_audit,
)


@functools.lru_cache(maxsize=None)
def audit_rows_cached():
    """The whole grid once per process: the measurement is the expensive part."""
    return tuple(koszul_audit_rows())


class TestT14KoszulPencilAudit(unittest.TestCase):
    def test_koszul_pencil_has_trsd_shape_and_rank(self):
        # The real TRSD pencil K_p(T_i): shape from koszul_spec and full rank min(nrows, ncols).
        from experiments.t14_exact_linearization_rank import rank_mod

        for n in (3, 4):
            spec = koszul_spec(n)
            pencil = koszul_pencil(n, 1, 101, seed=2026)
            self.assertEqual(len(pencil), 2)  # K + 1 matrices
            for mat in pencil:
                self.assertEqual(len(mat), spec.nrows)
                self.assertEqual(len(mat[0]), spec.ncols)
                self.assertEqual(rank_mod(mat, 101), min(spec.nrows, spec.ncols))

    def test_koszul_pencil_is_flattening_of_random_tensors(self):
        # The generator builds K_p(T_i) from uniform tensors, not an arbitrary matrix.
        import random

        n, q = 3, 101
        spec = koszul_spec(n)
        pencil = koszul_pencil(n, 1, q, seed=7)
        rng = random.Random(7)
        direct = koszul_matrix(random_tensor(rng, n, q), n, spec.p, q)
        self.assertEqual(pencil[0], direct)

    def test_audit_grid_covers_n3_n4_within_budget(self):
        grid = koszul_audit_grid()
        self.assertGreater(len(grid), 40)
        self.assertEqual({case[0] for case in grid}, {3, 4})
        for n, m_mat, n_prime, r, K, b in grid:
            spec = koszul_spec(n)
            self.assertEqual(m_mat, min(spec.nrows, spec.ncols))
            C_b = math.comb(n_prime, r) * math.comb(K + b, b)
            self.assertLessEqual(C_b, 200)
            self.assertLessEqual(n_equations_bound(m_mat, n_prime, r, K, b), 20000)

    def test_koszul_pencil_rank_never_exceeds_random(self):
        # Structural Koszul pencils must not gain rank over a random pencil of the same
        # shape: no extra independent equations from the Koszul structure.
        for row in audit_rows_cached():
            self.assertLessEqual(
                row.rank_koszul,
                row.rank_generic,
                msg=f"n={row.n} r={row.r} K={row.K} b={row.b} n'={row.n_prime}",
            )

    def test_koszul_pencil_matches_random_on_grid(self):
        # 55 of 57 configurations agree exactly; the 2 exceptions are the degenerate
        # column-minor layout r = n' - 1 = 15 (n=4), where the agreement fails for
        # lack of row count, not because of the Koszul structure.
        rows = audit_rows_cached()
        stats = summarise_koszul_audit(rows)
        self.assertEqual(stats["total"], len(rows))
        self.assertEqual(stats["koszul_higher"], 0)
        self.assertEqual(stats["koszul_lower"], 2)
        self.assertEqual(stats["koszul_equals_generic"], len(rows) - 2)

    def test_koszul_pencil_difference_is_only_the_degenerate_layout(self):
        # Where Koszul differs from random, the column-based linearization is degenerate.
        diffs = [x for x in audit_rows_cached() if not x.koszul_equals_generic]
        self.assertTrue(diffs)
        for x in diffs:
            self.assertTrue(rank_capped_by_m(x.m_mat, x.n_prime, x.r))
            self.assertLessEqual(x.rank_koszul, x.m_mat + 1)

    def test_no_early_rank_drop_from_koszul_structure(self):
        # A rank drop below C_b - 1 would be evidence of extra syzygies from the
        # Koszul structure. It happens only at the degenerate layout r = n' - 1.
        for row in audit_rows_cached():
            if row.rank_koszul < row.C_b - 1:
                self.assertTrue(
                    rank_capped_by_m(row.m_mat, row.n_prime, row.r),
                    msg=f"unexpected drop r={row.r} b={row.b} rank={row.rank_koszul} C_b={row.C_b}",
                )

    def test_degenerate_column_minor_cases_detected(self):
        grid = koszul_audit_grid()
        degen = degenerate_column_minor_cases(grid)
        self.assertTrue(degen)
        for n, m_mat, n_prime, r, K, b in degen:
            self.assertEqual(r, n_prime - 1)
            self.assertEqual(n_prime, m_mat)
        # n=3: r=8 (9x9); n=4: r=15 (16x16); both K = 1, 2 at b = 1
        self.assertEqual(len(degen), 4)

    def test_column_minor_degeneracy_caps_rank(self):
        # r = n' - 1 and n' = m: column r-minors are columns of M, so the rank of the
        # column-based linearization is bounded by m, far below C_b - 1 = 47.
        row = koszul_audit_row(4, 16, 16, 15, 1, 2, q=101, seed=2026)
        self.assertEqual(row.C_b, 48)
        self.assertLess(row.rank_koszul, row.C_b - 1)
        self.assertLessEqual(row.rank_koszul, row.m_mat + 1)
        self.assertIsNone(row.rank_planted)  # planted control is not built there

    def test_formula_A_b_terms_and_truncation(self):
        # Terms of the T13 formula and where the alternating sum is cut.
        terms = formula_A_b_terms(9, 9, 1, 2, 2)
        self.assertEqual([i for i, _ in terms], [1, 2])
        a = formula_A_b(9, 9, 1, 2, 2)
        self.assertEqual(sum(t if i % 2 else -t for i, t in terms), a)
        self.assertEqual(a, -4158)
        self.assertEqual(formula_A_plus(9, 9, 1, 2, 2), 7182)
        # truncation: at 9x9 r=8 only i = 1 fits before r + i > min(m, n')
        self.assertEqual([i for i, _ in formula_A_b_terms(9, 9, 1, 8, 3)], [1])
        n_terms, truncated = formula_A_b_break(9, 9, 1, 8, 3)
        self.assertEqual(n_terms, 1)
        self.assertTrue(truncated)

    def test_explain_A_b_negative_without_truncation(self):
        # Negative A_b does not require truncation: the terms alternate too slowly.
        diag = explain_A_b(9, 9, 1, 2, 2)
        self.assertTrue(diag["negative"])
        self.assertFalse(diag["truncated"])
        self.assertEqual(diag["A_b"], -4158)
        self.assertGreater(diag["A_plus_b"], 0)
        self.assertEqual(diag["terms"], [1, 2])

    def test_formula_A_b_not_a_rank_measure_on_koszul_grid(self):
        # A_b gives false "no" against the measured Koszul rank, and can be negative.
        rows = audit_rows_cached()
        stats = summarise_koszul_audit(rows)
        self.assertGreaterEqual(stats["A_b_false_no"], 1)
        self.assertGreaterEqual(stats["A_b_negative"], 1)
        for x in rows:
            if x.A_b < x.C_b - 1 and x.rank_koszul >= x.C_b - 1:
                self.assertEqual(x.rank_koszul, x.C_b)

    def test_corridor_audit_unchanged_at_b1(self):
        # On the corridor point (n=7, 245x245, r=240, K=70) A_1 = A_1^+ and stays << C_1.
        cor = corridor_audit()
        first = cor["b_values"][0]
        self.assertEqual(first["b"], 1)
        self.assertEqual(first["A_b"], 35_886_606_525)
        self.assertEqual(first["A_b"], first["A_plus_b"])
        self.assertFalse(first["says_yes"])
        self.assertEqual(cor["C_b_b1"], 501_269_978_979)
        self.assertEqual(sm_linearization_degree(245, 245, 70, 240, max_b=12), None)
        # at b = 6 the series is cut at i = 5 (r + i > 245), so A_b != A_b^+
        last = cor["b_values"][-1]
        self.assertEqual(last["b"], 6)
        self.assertTrue(last["truncated"])
        self.assertGreater(last["A_plus_b"], last["A_b"])

    def test_row_dataclass_flags(self):
        row = KoszulPencilRow(
            n=3, m_mat=9, n_prime=5, r=2, K=1, b=1,
            C_b=10, n_eqs=630, rank_koszul=10, rank_generic=10,
            rank_planted=9, A_b=9, A_plus_b=9,
        )
        self.assertTrue(row.koszul_equals_generic)
        self.assertEqual(row.kernel_koszul, 0)
        self.assertEqual(row.kernel_generic, 0)
        d = row.as_dict()
        self.assertEqual(d["rank_koszul"], 10)
        self.assertTrue(d["koszul_equals_generic"])
        row2 = KoszulPencilRow(
            n=3, m_mat=9, n_prime=5, r=2, K=1, b=1,
            C_b=10, n_eqs=630, rank_koszul=10, rank_generic=9,
            rank_planted=9, A_b=9, A_plus_b=9,
        )
        self.assertFalse(row2.koszul_equals_generic)


if __name__ == "__main__":
    unittest.main()
