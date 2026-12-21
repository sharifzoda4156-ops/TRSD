import os
import shutil
import unittest

from experiments.t16_cubic_dreg import evaluate_instance
from experiments.t16b_degree_drop import (
    first_divergence, make_dense_control, parse_dim_output, parse_hilbert_output,
    semiregular_series, singular_script, top_degree_polys,
)

SINGULAR = os.environ.get("SINGULAR") or shutil.which("Singular")


class T16bTest(unittest.TestCase):
    def test_semiregular_series_clipped(self):
        # one cubic in two variables never reaches a non-positive coefficient
        self.assertEqual(semiregular_series(2, 1, 3, 6), [1, 2, 3, 3, 3, 3, 3])
        # 4 variables, 6 cubics (n=2, R=1, m=6): 1, 4, 10, 14, 11, then non-positive
        self.assertEqual(semiregular_series(4, 6, 3, 6), [1, 4, 10, 14, 11, 0, 0])

    def test_first_divergence(self):
        self.assertEqual(first_divergence([1, 2, 3], [1, 2, 4]), 2)
        self.assertIsNone(first_divergence([1, 2, 3], [1, 2, 3]))

    def test_dense_control_has_planted_root_and_is_deterministic(self):
        names, polys, sol = make_dense_control(4, 5, 101, 3)
        self.assertEqual(len(names), 4)
        self.assertEqual(evaluate_instance(polys, sol, 101), [0] * 5)
        self.assertEqual(polys, make_dense_control(4, 5, 101, 3)[1])

    def test_top_degree_part_is_homogeneous_cubic(self):
        names, polys = top_degree_polys(2, 1, 3, 101, 1)
        self.assertEqual(names, ["u0_1", "v0_1", "w0_0", "w0_1"])
        for poly in polys:
            for term in poly.split("+"):
                self.assertEqual(len(term.split("*")), 4)  # coefficient + 3 variables

    def test_parsers(self):
        self.assertEqual(parse_hilbert_output("HF 0 1\nHF 1 4\nHF 2 10\n"), [1, 4, 10])
        self.assertEqual(parse_hilbert_output("HF 0 1\nHF 2 10\n"), [])
        self.assertEqual(parse_dim_output("DIM=0\nVDIM=2\n"), {"dim": 0, "vdim": 2})

    def test_singular_script_mentions_degbound(self):
        script = singular_script(["x", "y"], ["x*y"], 101, 5, "hilbert")
        self.assertIn("degBound = 5;", script)

    @unittest.skipUnless(SINGULAR, "Singular not found")
    def test_singular_smoke_zero_dimensional_gauge(self):
        from experiments.t16_cubic_dreg import make_instance
        from experiments.t16b_degree_drop import run_singular
        names, polys, _, _, _ = make_instance(2, 2, 8, 32003, 1)
        out, timed_out = run_singular(SINGULAR, singular_script(names, polys, 32003, None, "dim"), 120)
        self.assertFalse(timed_out)
        info = parse_dim_output(out)
        self.assertEqual(info["dim"], 0)
        self.assertEqual(info["vdim"], 2)  # R! copies from term permutations


if __name__ == "__main__":
    unittest.main()
