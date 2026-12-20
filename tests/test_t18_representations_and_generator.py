import math
import unittest

from experiments.t13_hybrid_support_minors import rank1_space_size
from experiments.t18_representations_and_generator import (
    CORRIDOR_POINTS,
    asymptotic_gain_bound_bits,
    audit_generator_corridor,
    exact_collinear_prob_one_mode,
    exact_duplicate_rank1_prob,
    exact_zero_gauge_coord_prob,
    format_report,
    memory_and_quantum_summary,
    optimize_representation_2level,
    representation_2level_cost,
)


class RepresentationTechniqueTests(unittest.TestCase):
    def test_e_zero_matches_unordered_split_bound(self):
        row = representation_2level_cost(7, 16, 14, 273, e=0)
        self.assertEqual(row.h1, 7)
        self.assertEqual(row.h2, 7)
        self.assertAlmostEqual(row.reps_bits, math.log2(math.comb(14, 7)), places=2)
        self.assertLess(row.time_bits, row.t15_mitm_bits)
        self.assertGreater(row.time_bits, 500.0)

    def test_s1_exponent_cancels_in_level1(self):
        # For sparse sums (R << S_1), increasing e reduces |L_1| only logarithmically
        # (factorial factor), never reducing the leading exponent h1 * log2(S_1).
        r0 = representation_2level_cost(7, 16, 14, 273, e=0)
        r5 = representation_2level_cost(7, 16, 14, 273, e=5)
        self.assertLess(r5.level1_bits, r0.level1_bits)
        self.assertLess(r0.level1_bits - r5.level1_bits, 15.0)
        # Meanwhile leaf size grows monotonically by ~0.5 * log2(S_1) per +2 in e
        self.assertGreater(r5.leaf_bits, r0.leaf_bits + 100.0)

    def test_optimal_bjmm2_does_not_break_corridor(self):
        for n, q, R, m in CORRIDOR_POINTS:
            opt = optimize_representation_2level(n, q, R, m)
            self.assertGreater(opt.time_bits, 500.0)
            self.assertLess(opt.time_bits, opt.t15_mitm_bits)
            # Total gain vs T15 dimension estimate is bounded by factorial + split symmetry
            self.assertLess(opt.t15_mitm_bits - opt.time_bits, 50.0)

    def test_asymptotic_gain_bound_positive(self):
        expected = math.log2(math.comb(14, 7)) + math.log2(math.factorial(12) // math.factorial(5))
        self.assertAlmostEqual(asymptotic_gain_bound_bits(14, 5), round(expected, 2), places=2)
        self.assertGreater(asymptotic_gain_bound_bits(14, 5), 30.0)


class MemoryAndQuantumTests(unittest.TestCase):
    def test_schroeppel_shamir_halves_memory_exponent(self):
        s = memory_and_quantum_summary(7, 16, 14, 273)
        self.assertLess(s.schroeppel_shamir_mem, 0.6 * s.schroeppel_shamir_time)
        self.assertGreater(s.schroeppel_shamir_time, 500.0)

    def test_vow_bounded_memory_exceeds_unbounded_mitm(self):
        s = memory_and_quantum_summary(7, 16, 14, 273)
        self.assertGreater(s.vow_m64_time, s.vow_m80_time)
        self.assertGreater(s.vow_m80_time, s.mitm_sym_time)

    def test_quantum_grover_halves_kernel_cost(self):
        s = memory_and_quantum_summary(7, 16, 14, 273)
        self.assertAlmostEqual(s.kernel_grover, 0.5 * s.kernel_classical, places=1)
        self.assertGreater(s.kernel_grover, 128.0)
        # At m=311 (K=32 over GF(16)), classical Ker is 128 but Grover is 64
        s_top = memory_and_quantum_summary(7, 16, 16, 311)
        self.assertAlmostEqual(s_top.kernel_classical, 128.0, places=1)
        self.assertAlmostEqual(s_top.kernel_grover, 64.0, places=1)


class GeneratorAuditTests(unittest.TestCase):
    def test_exact_collinear_probability_small_case(self):
        # Over GF(2)^2, there are 3 nonzero lines; R=2 distinct probability is 2/3 -> collinear 1/3
        self.assertAlmostEqual(exact_collinear_prob_one_mode(2, 2, 2), 1.0 / 3.0, places=12)
        # Over GF(2)^2 with R=4 > 3 lines, collinearity is certain
        self.assertEqual(exact_collinear_prob_one_mode(2, 2, 4), 1.0)

    def test_exact_collinear_nonzero_for_large_field(self):
        p = exact_collinear_prob_one_mode(9, 251, 18)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 1e-15)

    def test_exact_duplicate_rank1_small_case(self):
        # n=2, q=2: S_1 = 27, lines = 27; R=2 -> duplicate prob = 1/27
        self.assertEqual(rank1_space_size(2, 2), 27)
        self.assertAlmostEqual(exact_duplicate_rank1_prob(2, 2, 2), 1.0 / 27.0, places=12)

    def test_zero_gauge_coord_matches_closed_form(self):
        # For n=7, q=16, R=14: ~83.6% of instances have at least one u_{a,0}=0 or v_{a,0}=0
        p = exact_zero_gauge_coord_prob(7, 16, 14)
        self.assertGreater(p, 0.83)
        self.assertLess(p, 0.84)

    def test_corridor_monte_carlo_reproducible(self):
        g1 = audit_generator_corridor(7, 16, 14, trials=20, seed=2026)
        g2 = audit_generator_corridor(7, 16, 14, trials=20, seed=2026)
        self.assertEqual(g1, g2)
        self.assertEqual(g1.mc_zero_tensors, 0)
        self.assertEqual(g1.mc_full_unfolding_rank, 20)
        self.assertGreater(g1.mc_gauge_zero_hits, 0)

    def test_report_sections_present(self):
        text = format_report(mc_trials=10, seed=2026)
        self.assertIn("BJMM-2", text)
        self.assertIn("vOW80", text)
        self.assertIn("Generator v0.1 degeneracy audit", text)


if __name__ == "__main__":
    unittest.main()
