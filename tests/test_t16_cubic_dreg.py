import os
import shutil
import unittest

from experiments.t16_cubic_dreg import (
    bardet_dreg, evaluate_instance, make_instance, parse_f4_log, run_msolve,
)

SAMPLE_LOG = """deg     sel   pairs        mat          density            new data         time(rd) in sec (real|cpu)
------------------------------------------------------------------------------------------------------
  3      13      13      14 x 55        100.00%       13 new       0 zero         0.00 | 0.00         
  4      36      36     163 x 763         4.86%       33 new       3 zero         0.00 | 0.00         
  5     106     185     711 x 2687        2.23%        0 new      55 zero         0.00 | 0.02         
"""


class T16Test(unittest.TestCase):
    def test_bardet_known_values(self):
        self.assertEqual(bardet_dreg(1, 1), 3)
        self.assertEqual(bardet_dreg(14, 27), 9)
        self.assertIsNone(bardet_dreg(10, 3))

    def test_bardet_quadratic_square(self):
        # n quadrics in n variables: d_reg = n + 1
        self.assertEqual(bardet_dreg(4, 4, degree=2), 5)

    def test_planted_solution_satisfies_system(self):
        for n, rank, m in [(2, 1, 4), (3, 2, 14)]:
            names, polys, sol, _, _ = make_instance(n, rank, m, 32003, 7)
            self.assertEqual(len(names), rank * (3 * n - 2))
            self.assertEqual(evaluate_instance(polys, sol, 32003), [0] * m)

    def test_instance_is_deterministic(self):
        self.assertEqual(make_instance(3, 2, 14, 101, 5)[1], make_instance(3, 2, 14, 101, 5)[1])

    def test_parse_log(self):
        info = parse_f4_log(SAMPLE_LOG)
        self.assertEqual(info["rounds"], 3)
        self.assertEqual(info["d_f4"], 5)
        self.assertEqual(info["d_new"], 4)
        self.assertEqual((info["max_rows"], info["max_cols"]), (711, 2687))

    @unittest.skipUnless(os.environ.get("MSOLVE") or shutil.which("msolve"), "msolve not found")
    def test_msolve_smoke(self):
        exe = os.environ.get("MSOLVE") or shutil.which("msolve")
        names, polys, _, _, _ = make_instance(2, 1, 4, 32003, 1)
        info = run_msolve(exe, names, polys, 32003, 60, 1)
        self.assertFalse(info["timed_out"])
        self.assertIsNotNone(info["d_f4"])


if __name__ == "__main__":
    unittest.main()
