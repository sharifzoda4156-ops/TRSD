"""
Unit tests for T22 (higher-degree flattenings and hidden-tensor barriers).
"""

from __future__ import annotations

import unittest

from experiments.t22_higher_flattenings_and_barriers import (
    audit_nonlinear_flattening_minrank,
    build_compound_slice_flattening,
    exact_matrix_rank,
    flattening_thresholds,
    format_report,
    run_degree2_flattening_experiments,
)


class T22HigherFlatteningsTests(unittest.TestCase):
    def test_thresholds_hierarchy(self) -> None:
        for n in (3, 5, 8, 10, 12):
            ft = flattening_thresholds(n)
            self.assertLessEqual(ft.one_mode_max, ft.strassen_max)
            self.assertLessEqual(ft.strassen_max, ft.koszul_max)
            self.assertLess(ft.koszul_max, ft.v02_min_rank)
            self.assertLess(ft.v02_min_rank, ft.egow_linear_barrier)

    def test_degree2_flattening_exact_ranks_n3(self) -> None:
        for q in (101, 16):
            res = run_degree2_flattening_experiments(n=3, q=q, ranks=[1, 2, 3, 4, 5], seed=2026)
            rnd = res["random"]
            # Single-Kronecker constructions saturate at n^2 = 9 on random tensors.
            self.assertLessEqual(rnd["naive"], 9)
            self.assertLessEqual(rnd["compound"], 9)
            # Multi-partition degree-2 flattenings break n^2 = 9 on random tensors.
            self.assertGreater(rnd["sum3"], 9)
            self.assertGreater(rnd["diff2"], 9)
            self.assertEqual(rnd["sum3"], 25)
            self.assertEqual(rnd["diff2"], 16)
            by_r = {row["R"]: row for row in res["by_rank"]}
            self.assertEqual(by_r[1]["sum3"], 1)
            self.assertEqual(by_r[1]["diff2"], 0)
            self.assertEqual(by_r[2]["sum3"], 8)
            self.assertEqual(by_r[2]["diff2"], 4)
            self.assertEqual(by_r[3]["sum3"], 21)
            self.assertEqual(by_r[3]["diff2"], 12)
            # Both saturate to random rank by R = 4 (linear O(n) threshold).
            self.assertEqual(by_r[4]["sum3"], rnd["sum3"])
            self.assertEqual(by_r[4]["diff2"], rnd["diff2"])

    def test_compound_slice_n4_saturates_at_n_squared(self) -> None:
        from random import Random

        for q in (101, 16):
            rng = Random(2026)
            rand4 = [rng.randrange(q) for _ in range(64)]
            rk = exact_matrix_rank(build_compound_slice_flattening(4, q, rand4), q)
            self.assertEqual(rk, 16)

    def test_optimistic_linearized_support_minors_infeasible_in_v02_corridor(self) -> None:
        for q, n, R, m in [
            (16, 8, 16, 360),
            (16, 8, 16, 392),
            (251, 8, 16, 360),
            (16, 9, 18, 459),
            (16, 10, 20, 570),
        ]:
            a = audit_nonlinear_flattening_minrank(n, R, m, q, degree_d=2)
            self.assertFalse(a.b1_feasible)
            self.assertIsNone(a.sm_min_b_at_r_plus_1)
            self.assertGreater(a.delta_needed_b1, 10.0 * a.max_corank)
            self.assertEqual(a.direct_minor_degree_in_x, 2 * (R * R + 1))

    def test_report_renders(self) -> None:
        txt = format_report()
        self.assertIn("T22: Higher-Degree (Nonlinear) Flattenings", txt)
        self.assertIn("M_sum3", txt)
        self.assertIn("11780", txt)
        self.assertIn("608,684", txt)


if __name__ == "__main__":
    unittest.main()
