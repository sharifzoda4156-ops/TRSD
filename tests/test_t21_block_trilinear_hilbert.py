import os
import shutil
import unittest

from experiments.t16_cubic_dreg import DEFAULT_Q, DEFAULT_SEED, evaluate_instance, run_msolve
from experiments.t17_structural_algebraic_analysis import make_ablation_models
from experiments.t21_block_trilinear_hilbert import (
    block_monomial_count_111,
    block_monomial_count_112,
    block_monomial_count_211,
    f4_cost_sensitivity,
    generic_monomial_count_111,
    min_guesses_block_deg3_linearization,
    multidegree_macaulay_stats,
    r2_boundary_deg5_syzygies,
    substitute_planted_vars,
)


class BlockTrilinearAlgebraTests(unittest.TestCase):
    def test_closed_form_monomial_counts_match_macaulay_columns(self):
        for n, R, m in [(3, 2, 10), (3, 4, 12), (4, 2, 20)]:
            models = make_ablation_models(n, R, m, 101, DEFAULT_SEED)
            names, pls, _ = models["M4_TRSD"]
            u_m = [(x,) for x in names if x.startswith("u")]
            w_m = [(x,) for x in names if x.startswith("w")]
            _, cu, rku = multidegree_macaulay_stats(pls, u_m, 101)
            _, cw, rkw = multidegree_macaulay_stats(pls, w_m, 101)
            self.assertEqual(cu, block_monomial_count_211(n, R))
            self.assertEqual(cw, block_monomial_count_112(n, R))
            # Zero degree-4 syzygies at m <= D_3
            self.assertEqual(rku, m * len(u_m))
            self.assertEqual(rkw, m * len(w_m))
            self.assertEqual(generic_monomial_count_111(n, R), (R**2) * block_monomial_count_111(n, R))

    def test_r2_boundary_deg5_syzygy_theorem(self):
        # n=3, R=2, m=12=D_3 -> exactly 2 * C(2,2)^2 * 3 = 6 syzygies in M4, 0 in M3
        self.assertEqual(r2_boundary_deg5_syzygies(3), 6)
        self.assertEqual(r2_boundary_deg5_syzygies(4), 72)

        models_eq = make_ablation_models(3, 2, 12, 101, DEFAULT_SEED)
        names = models_eq["M4_TRSD"][0]
        uv_m = [(u, v) for u in names if u.startswith("u") for v in names if v.startswith("v")]
        nr4, _, rk4 = multidegree_macaulay_stats(models_eq["M4_TRSD"][1], uv_m, 101)
        nr3, _, rk3 = multidegree_macaulay_stats(models_eq["M3_blkTri"][1], uv_m, 101)
        self.assertEqual(nr4 - rk4, 6)
        self.assertEqual(nr3 - rk3, 0)

        # Strictly below boundary (m=10 < D_3=12) -> 0 syzygies in M4
        models_lt = make_ablation_models(3, 2, 10, 101, DEFAULT_SEED)
        nr_lt, _, rk_lt = multidegree_macaulay_stats(models_lt["M4_TRSD"][1], uv_m, 101)
        self.assertEqual(nr_lt - rk_lt, 0)

        # At R=3, m=12=D_3 -> 0 syzygies in degree 5
        models_r3 = make_ablation_models(3, 3, 12, 101, DEFAULT_SEED)
        names3 = models_r3["M4_TRSD"][0]
        uv3 = [(u, v) for u in names3 if u.startswith("u") for v in names3 if v.startswith("v")]
        nr_r3, _, rk_r3 = multidegree_macaulay_stats(models_r3["M4_TRSD"][1], uv3, 101)
        self.assertEqual(nr_r3 - rk_r3, 0)

    def test_hybrid_block_linearization_dp_corridor(self):
        b4 = min_guesses_block_deg3_linearization(4, 2, 36)
        self.assertEqual(b4.min_fixed_vars, 6)
        b8 = min_guesses_block_deg3_linearization(8, 16, 360)
        self.assertEqual(b8.min_fixed_vars, 195)
        self.assertGreater(b8.gf16_bits, 700.0)
        self.assertGreater(b8.gf251_bits, 1500.0)

    def test_f4_sensitivity_crosses_128_bits(self):
        rows = f4_cost_sensitivity(8, 16, degrees=(6, 7, 9))
        self.assertLess(rows[0]["dense_bits"], 128.0)
        self.assertGreater(rows[1]["dense_bits"], 128.0)
        self.assertGreater(rows[2]["wiedemann_bits"], 128.0)

    def test_substitute_planted_vars_preserves_zero(self):
        models = make_ablation_models(4, 2, 20, DEFAULT_Q, DEFAULT_SEED)
        names, polys, sol = models["M4_TRSD"]
        rn, rp = substitute_planted_vars(names, polys, sol, names[:6], DEFAULT_Q)
        self.assertEqual(len(rn), len(names) - 6)
        sub_sol = {k: sol[k] for k in rn}
        self.assertEqual(evaluate_instance(rp, sub_sol, DEFAULT_Q), [0] * 20)

    @unittest.skipUnless(os.environ.get("MSOLVE") or shutil.which("msolve"), "msolve not found")
    def test_msolve_pure_cubic_m4_matches_m3(self):
        exe = os.environ.get("MSOLVE") or shutil.which("msolve")
        models = make_ablation_models(4, 2, 36, DEFAULT_Q, DEFAULT_SEED)
        names = models["M4_TRSD"][0]
        fix = names[:6]
        d = {}
        for lbl in ("M4_TRSD", "M3_blkTri"):
            nms, pls, sol = models[lbl]
            rn, rp = substitute_planted_vars(nms, pls, sol, fix, DEFAULT_Q)
            info = run_msolve(exe, rn, rp, DEFAULT_Q, 15.0, 2)
            self.assertFalse(info["timed_out"])
            d[lbl] = info["d_f4"]
        self.assertEqual(d["M4_TRSD"], d["M3_blkTri"])


if __name__ == "__main__":
    unittest.main()
