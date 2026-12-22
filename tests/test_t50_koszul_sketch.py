import random
import unittest
from math import comb

from src import koszul_sketch_decoder as ksd
from src import tensor_sketch_decoder as tsd


class KoszulSketchTests(unittest.TestCase):
    def test_limits_below_two(self):
        # Lemma 3 of docs/T50.md: f(q, ell) < 2q/(q+1) < 2 for every q, ell.
        for q in range(3, 30):
            for ell in range(1, q - 1):
                self.assertLess(ksd.thresholds(q, ell), 2 * q / (q + 1))
        self.assertAlmostEqual(ksd.thresholds(5, 2), 1.4)

    def test_charpoly_and_eigen(self):
        rng = random.Random(1)
        p = 65521
        R = 7
        B = tsd.random_invertible(R, p, rng)
        lam = rng.sample(range(1, p), R)
        D = [[lam[i] if i == j else 0 for j in range(R)] for i in range(R)]
        X = tsd.matmul(tsd.matmul(B, D, p), tsd.inverse(B, p), p)
        pairs = ksd.eigen_pairs(X, p, rng)
        self.assertEqual(sorted(mu for mu, _ in pairs), sorted(lam))
        for mu, v in pairs:
            self.assertEqual(tsd.matvec(X, v, p), [mu * x % p for x in v])

    def test_decomposes_beyond_n(self):
        rng = random.Random(50)
        p, q, ell, n = 65521, 5, 2, 6
        R = 8  # floor(1.4 * 6) = 8 > n
        X, Y, Z, T = ksd.random_cp(q, n, R, p, rng)
        res = ksd.decompose(T, R, ell, p, rng)
        self.assertIsNotNone(res)
        self.assertEqual(ksd.cp_tensor(*res, p), T)

    def test_fails_above_limit(self):
        rng = random.Random(51)
        p, q, ell, n = 65521, 5, 2, 6
        R = 9
        _, _, _, T = ksd.random_cp(q, n, R, p, rng)
        st = {}
        self.assertIsNone(ksd.decompose(T, R, ell, p, rng, st))
        # Grassmann count: 6R + 3n - 10n = 12 > R
        self.assertEqual(st["cap_dim_B"], comb(4, 2) * R + 3 * n - comb(5, 2) * n)

    def test_end_to_end_decoder(self):
        rng = random.Random(52)
        p, n, q, ell, R = 65521, 6, 5, 2, 8
        key = tsd.keygen(n, R, q, p, rng)
        _, _, _, e = tsd.random_rank_r(n, R, p, rng)
        self.assertEqual(ksd.decode(key, tsd.syndrome(key["H"], e, p), rng, ell), e)


if __name__ == "__main__":
    unittest.main()
