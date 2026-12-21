import unittest

from experiments.t45_euf_cma_bound import Params, bound, max_log_qH


class T45BoundTests(unittest.TestCase):
    def test_monotone_in_qH(self):
        a = bound(Params(log_qH=16, log_qA=16))["log_eps0"]
        b = bound(Params(log_qH=20, log_qA=20))["log_eps0"]
        self.assertLess(a, b)

    def test_nonvacuous_small_budget_and_vacuous_nist_budget(self):
        self.assertLess(bound(Params(log_qS=20, log_qH=20, log_qA=20))["log_eps0"], -4)
        self.assertEqual(bound(Params(log_qS=64, log_qH=64, log_qA=64))["log_eps0"], 0.0)

    def test_threshold(self):
        self.assertEqual(max_log_qH(log_qS=20.0), 21)


if __name__ == "__main__":
    unittest.main()
