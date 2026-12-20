"""Checks for the T15 meet-in-the-middle cost model. No randomness without a fixed seed."""

import math
import unittest

from experiments.t13_hybrid_support_minors import rank1_space_size, witness_dof
from experiments.t15_meet_in_the_middle import (
    best_meet_in_the_middle,
    dimension_estimate_bits,
    expected_solutions_bits,
    fixed_outer_factor_trials,
    k_tree_applicable,
    kernel_enumeration_bits,
    measurement_window,
    meet_in_the_middle_bits,
    multiset_bound_bits,
    rank_le_counts_exact,
    report,
    solve_with_fixed_outer_factors,
    _solve_mod_p,
)
from src.trsd import expand, matches, measure


class ListSizeEstimates(unittest.TestCase):
    def test_exact_counts_over_two_tiny_fields(self):
        self.assertEqual(rank_le_counts_exact(2, 2, 2), [28, 190])
        self.assertEqual(rank_le_counts_exact(2, 3, 2), [129, 4161])

    def test_rank_one_count_matches_closed_form(self):
        for q in (2, 3):
            self.assertEqual(rank_le_counts_exact(2, q, 1)[0], rank1_space_size(2, q) + 1)

    def test_multiset_bound_is_an_upper_bound(self):
        for n, q, max_h in ((2, 2, 2), (2, 3, 2)):
            for h, exact in enumerate(rank_le_counts_exact(n, q, max_h), start=1):
                self.assertLessEqual(math.log2(exact), multiset_bound_bits(n, q, h) + 1e-9)

    def test_dimension_estimate_is_capped_by_the_whole_space(self):
        self.assertEqual(dimension_estimate_bits(2, 2, 10), 8.0)
        self.assertEqual(dimension_estimate_bits(2, 3, 1), 4 * math.log2(3))

    def test_estimate_converges_to_the_exact_rank_one_count(self):
        ratios = [rank1_space_size(7, q) / q ** (3 * 7 - 2) for q in (2, 16, 251)]
        self.assertTrue(all(a > b for a, b in zip(ratios, ratios[1:])))
        self.assertLess(ratios[-1], 1.01)
        self.assertGreater(ratios[-1], 1.0)

    def test_exact_enumeration_refuses_large_parameters(self):
        with self.assertRaises(ValueError):
            rank_le_counts_exact(3, 7, 1)


class MeetInTheMiddleCostModel(unittest.TestCase):
    def test_corridor_point_cost_and_memory(self):
        cost = meet_in_the_middle_bits(7, 16, 14, 273)
        self.assertEqual(cost.h_low, 7)
        self.assertEqual(cost.h_high, 7)
        self.assertAlmostEqual(cost.total_bits, 7 * 19 * 4)
        self.assertAlmostEqual(cost.memory_bits, cost.list_bits)
        self.assertLess(cost.false_pairs_bits, 0.0)

    def test_guessing_terms_helps_only_to_fix_parity(self):
        even = best_meet_in_the_middle(7, 16, 14, 273)
        self.assertEqual(even.k_terms, 0)
        odd = best_meet_in_the_middle(7, 16, 15, witness_dof(7, 15) + 7)
        self.assertEqual(odd.k_terms, 1)
        self.assertLess(odd.total_bits, meet_in_the_middle_bits(7, 16, 15, witness_dof(7, 15) + 7, 0).total_bits)

    def test_kernel_enumeration_bits(self):
        self.assertAlmostEqual(kernel_enumeration_bits(7, 16, 273), 70 * 4)
        with self.assertRaises(ValueError):
            kernel_enumeration_bits(7, 16, 344)

    def test_invalid_number_of_guessed_terms(self):
        with self.assertRaises(ValueError):
            meet_in_the_middle_bits(7, 16, 14, 273, 15)


class GeneralizedBirthday(unittest.TestCase):
    def test_k_tree_is_not_applicable_in_the_corridor(self):
        for q in (16, 251):
            for k_lists in (2, 4, 8):
                info = k_tree_applicable(7, q, 14, 273, k_lists)
                self.assertFalse(info["applicable"])
                self.assertFalse(info["solution_space_dense"])

    def test_solution_space_is_sparse_when_m_exceeds_dof(self):
        self.assertLess(expected_solutions_bits(7, 16, 14, 273), 0.0)
        self.assertGreater(expected_solutions_bits(7, 16, 14, 200), 0.0)


class MeasurementWindow(unittest.TestCase):
    def test_window_matches_the_recorded_t13_values(self):
        binary = measurement_window(7, 16, 14, 128)
        self.assertEqual((binary["m_min"], binary["m_max"]), (266, 311))
        prime = measurement_window(7, 251, 14, 128)
        self.assertEqual((prime["m_min"], prime["m_max"]), (266, 326))

    def test_meet_in_the_middle_condition_holds_in_the_corridor(self):
        for q in (16, 251):
            for n, R in ((7, 14), (8, 16), (9, 18)):
                self.assertTrue(measurement_window(n, q, R, 128)["mitm_ok"])


class FixedOuterFactors(unittest.TestCase):
    def test_small_linear_system_solution(self):
        solution = _solve_mod_p([[2, 1], [1, 3]], [1, 2], 7)
        self.assertEqual(
            [(2 * solution[0] + solution[1]) % 7, (solution[0] + 3 * solution[1]) % 7], [1, 2]
        )

    def test_singular_system_over_a_small_field(self):
        self.assertIsNone(_solve_mod_p([[2, 1], [1, 3]], [1, 2], 5))

    def test_inconsistent_system_returns_none(self):
        self.assertIsNone(_solve_mod_p([[1, 1], [2, 2]], [1, 3], 5))

    def test_witness_is_accepted_when_m_does_not_exceed_rn(self):
        n, q, R, m = 4, 251, 5, 16
        rows = [[(7 * i + 3 * j + 1) % q for j in range(n**3)] for i in range(m)]
        planted = [([1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0])] * R
        y = measure(n, q, rows, expand(n, q, planted))
        outer = [([1, 2, 3, 4 + a], [2 + a, 1, 0, 1]) for a in range(R)]
        terms = solve_with_fixed_outer_factors(n, q, R, rows, y, outer)
        self.assertIsNotNone(terms)
        self.assertTrue(matches(n, q, R, rows, y, terms))

    def test_trials_split_exactly_at_rn(self):
        below = fixed_outer_factor_trials(4, 251, 5, 20, trials=5, seed=2026)
        self.assertEqual((below["accepted"], below["inconsistent"]), (5, 0))
        above = fixed_outer_factor_trials(4, 251, 5, 21, trials=5, seed=2026)
        self.assertEqual((above["accepted"], above["inconsistent"]), (0, 5))

    def test_outer_factor_count_is_checked(self):
        with self.assertRaises(ValueError):
            solve_with_fixed_outer_factors(2, 2, 2, [[1] * 8], [0], [([1, 0], [1, 0])])


class Report(unittest.TestCase):
    def test_report_mentions_every_section(self):
        text = report()
        for marker in ("0.", "1.", "2.", "3.", "4.", "5."):
            self.assertIn(f"\n{marker} ", text)


if __name__ == "__main__":
    unittest.main()
