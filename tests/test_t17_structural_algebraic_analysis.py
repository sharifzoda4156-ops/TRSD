import os
import shutil
import unittest

from experiments.t16_cubic_dreg import DEFAULT_Q, DEFAULT_SEED, evaluate_instance, make_instance
from experiments.t17_structural_algebraic_analysis import (
    bigraded_first_drop,
    build_polys_from_ay,
    cubic_pure_window,
    degree_layer_counts,
    format_analytical_report,
    gaussian_layer_reduce,
    make_ablation_models,
    mixed_semi_regular_dreg,
    run_singular_homog_probe,
    trigraded_first_drop,
)


class DegreeLayerTheoremTests(unittest.TestCase):
    def test_layer_capacities_sum_to_n_cubed(self):
        for n in range(2, 11):
            ly = degree_layer_counts(n, n**3)
            self.assertEqual(ly.d3_cap + ly.d2_cap + ly.d1_cap, n**3)
            self.assertEqual((ly.m3, ly.m2, ly.m1), (ly.d3_cap, ly.d2_cap, ly.d1_cap))

    def test_gaussian_layer_reduction_produces_exact_quadratic_and_linear_counts(self):
        # n=3: D_3 = 12, D_2 = 12, D_1 = 3
        for m, expected in [
            (12, {3: 12}),
            (18, {2: 6, 3: 12}),
            (24, {2: 12, 3: 12}),
            (27, {1: 3, 2: 12, 3: 12}),
        ]:
            _, _, sol, A, y = make_instance(3, 2, m, DEFAULT_Q, DEFAULT_SEED)
            red_a, red_y = gaussian_layer_reduce(A, y, DEFAULT_Q, 3)
            _, red_polys, degs = build_polys_from_ay(3, 2, red_a, red_y, DEFAULT_Q)
            hist = {d: degs.count(d) for d in sorted(set(degs))}
            self.assertEqual(hist, expected)
            # Solution set is preserved exactly
            self.assertEqual(evaluate_instance(red_polys, sol, DEFAULT_Q), [0] * m)

    def test_corridor_pure_cubic_window_starts_at_n8(self):
        # At n=7, R=14: dof=266 > D_3=252 -> pure cubic window is empty (at least 14 quadrics)
        w7 = cubic_pure_window(7, 14, 16, sec_bits=128, quantum=False)
        self.assertIsNone(w7["pure_cubic_window"])
        self.assertEqual(w7["min_quad_eqs_at_dof"], 14)

        # At n=8, R=16: dof=352 <= D_3=392 -> pure cubic window [352, 392] is non-empty
        w8 = cubic_pure_window(8, 16, 16, sec_bits=128, quantum=False)
        self.assertEqual(w8["pure_cubic_window"], (352, 392))
        self.assertEqual(w8["min_quad_eqs_at_dof"], 0)
        # Even under Grover-128 (K >= 64 -> m <= 448), [352, 392] remains intact
        w8q = cubic_pure_window(8, 16, 16, sec_bits=128, quantum=True)
        self.assertEqual(w8q["pure_cubic_window"], (352, 392))


class MultiGradedHilbertTests(unittest.TestCase):
    def test_trigraded_drop_matches_r1_measurements(self):
        # Known measured d_F4 for R=1: (3,1,7)->5, (4,1,14)->6, (4,1,20)->5
        self.assertEqual(trigraded_first_drop(2, 2, 3, 7).total_degree, 5)
        self.assertEqual(trigraded_first_drop(3, 3, 4, 14).total_degree, 6)
        self.assertEqual(trigraded_first_drop(3, 3, 4, 20).total_degree, 5)
        self.assertEqual(trigraded_first_drop(2, 2, 3, 12).total_degree, 3)

    def test_mixed_dreg_below_pure_cubic_when_m_exceeds_d3(self):
        ly = degree_layer_counts(3, 18)
        d_mix = mixed_semi_regular_dreg(14, {1: ly.m1, 2: ly.m2, 3: ly.m3})
        d_cub = mixed_semi_regular_dreg(14, {3: 18})
        self.assertEqual(d_mix, 10)
        self.assertEqual(d_cub, 12)

    def test_bigraded_drop_reduces_at_full_tensor(self):
        ly = degree_layer_counts(3, 27)
        bi = bigraded_first_drop(8, 6, ly.m1, ly.m2, ly.m3, max_d=20)
        self.assertIsNotNone(bi)
        self.assertEqual(bi.total_degree, 3)

    def test_ablation_models_share_planted_solution(self):
        models = make_ablation_models(3, 2, 16, DEFAULT_Q, DEFAULT_SEED)
        for label in ("M4_TRSD", "M3_blkTri", "M2_genTri"):
            names, polys, sol = models[label]
            self.assertEqual(len(names), 14)
            self.assertEqual(len(polys), 16)
            self.assertEqual(evaluate_instance(polys, sol, DEFAULT_Q), [0] * 16)

    def test_analytical_report_renders(self):
        text = format_analytical_report()
        self.assertIn("PureCubic(q128)", text)
        self.assertIn("d_tri", text)

    @unittest.skipUnless(os.environ.get("SINGULAR") or shutil.which("Singular"), "Singular not found")
    def test_singular_positive_dim_at_infinity(self):
        exe = os.environ.get("SINGULAR") or shutil.which("Singular")
        names, polys, _, _, _ = make_instance(2, 1, 6, DEFAULT_Q, DEFAULT_SEED)
        res = run_singular_homog_probe(exe, names, polys, DEFAULT_Q, timeout=15.0)
        self.assertTrue(res.get("ok"))
        self.assertEqual(res.get("dim"), "3")


if __name__ == "__main__":
    unittest.main()
