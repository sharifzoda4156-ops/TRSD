"""
Unit tests for T44: Projective Hyperplane / Multi-Slice MinRank cryptanalysis over GF(16) vs GF(251).
"""

from __future__ import annotations

import unittest

from experiments.t44_multislice_minrank_analysis import (
    count_corridor_n8_fixture_mode_u_subsets,
    expected_planted_hyperplanes_ge,
    expected_random_slices_rank_le,
    kipnis_shamir_t26_audit,
    monte_carlo_planted_slices,
    prob_matrix_rank_le,
    spurious_log_q_exponent,
)


class T44MultiSliceMinRankTests(unittest.TestCase):
    def test_corridor_n8_fixture_mode_u_degenerate_subset_counts(self) -> None:
        # Matches the T44 remediation plan observation: 60 subsets of size 9 and 3 of size 10
        fix = count_corridor_n8_fixture_mode_u_subsets()
        self.assertEqual(fix["subsets_9_rank_le_7"], 60)
        self.assertEqual(fix["subsets_10_rank_le_7"], 3)
        self.assertEqual(fix["subsets_11_rank_le_7"], 0)

    def test_random_background_swamps_r6_and_r7_at_corridor_n8(self) -> None:
        # At (q=16, n=8): net_codim(r=6) = 4 - 7 = -3 < 0 -> random tensor has ~4096 rank<=6 slices!
        bg_r7 = expected_random_slices_rank_le(8, 7, 16)
        bg_r6 = expected_random_slices_rank_le(8, 6, 16)
        bg_r5 = expected_random_slices_rank_le(8, 5, 16)
        self.assertGreater(bg_r7, 1e7)
        self.assertGreater(bg_r6, 4000.0)
        self.assertLess(bg_r5, 0.01)

        # Spurious log_q exponent increases with s for r=6, decreases by 2 per slice for r=5
        self.assertGreater(spurious_log_q_exponent(8, 152, 6, 10), 152.0)
        self.assertEqual(spurious_log_q_exponent(8, 152, 5, 76), 0.0)

    def test_structural_slice_deficit_at_corridor_n8(self) -> None:
        # Required s = 76 rank<=5 slices vs expected planted count < 0.2 across all 3 modes
        exp_3modes_r5 = 3.0 * expected_planted_hyperplanes_ge(8, 16, 16, 11)
        self.assertLess(exp_3modes_r5, 0.2)
        # Over GF(251), even rank<=6 planted slices across 3 modes are ~0.00149 (< 2e-3)
        exp_251_r6 = 3.0 * expected_planted_hyperplanes_ge(8, 16, 251, 10)
        self.assertLess(exp_251_r6, 2e-3)

    def test_monte_carlo_matches_combinatorics_n4_gf16(self) -> None:
        # Exact enumeration on n=4, R=8, q=16 (50 trials) agrees with analytical expectation
        th = expected_planted_hyperplanes_ge(4, 8, 16, 5)
        mc = monte_carlo_planted_slices(4, 8, 16, trials=50, seed=2026)
        self.assertAlmostEqual(mc["emp_N_le_n_minus_1"], th, delta=0.5)

    def test_prob_matrix_rank_le_exact_small(self) -> None:
        # 2x2 over GF(2): 16 matrices total; 6 invertible (rank 2), 10 of rank <= 1, 1 of rank 0
        self.assertAlmostEqual(prob_matrix_rank_le(2, 0, 2), 1.0 / 16.0, places=12)
        self.assertAlmostEqual(prob_matrix_rank_le(2, 1, 2), 10.0 / 16.0, places=12)
        self.assertAlmostEqual(prob_matrix_rank_le(2, 2, 2), 1.0, places=12)

    def test_kipnis_shamir_t26_audit_rows(self) -> None:
        rows = kipnis_shamir_t26_audit()
        cor_r5 = [r for r in rows if r["level"] == "gf16_l5_corridor_n8" and r["target_r"] == 5][0]
        self.assertEqual(cor_r5["net_codim_per_slice"], 2)
        self.assertEqual(cor_r5["s_needed_to_kill_spurious"], 76)
        self.assertLess(cor_r5["exp_planted_3modes"], 0.2)


if __name__ == "__main__":
    unittest.main()
