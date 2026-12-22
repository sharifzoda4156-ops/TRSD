import random
import unittest
from fractions import Fraction
from itertools import product

from src import tensor_noise_trapdoor as tnt


class NoiseTrapdoorTests(unittest.TestCase):
    def test_bias_of_rank_one(self):
        # T = u (x) v (x) w: T(alpha, beta, .) = 0 iff <u,alpha> = 0 or <v,beta> = 0.
        p, n = 3, 3
        T = tnt.rank_one([1, 2, 0], [0, 1, 1], [2, 2, 1], p)
        self.assertEqual(tnt.bias(T, n, p), 1 - Fraction(p - 1, p) ** 2)

    def test_proposition_b_exact(self):
        # Exact check of Pr[<e,T> = 0] for rho = 1 by enumerating all (alpha, beta, gamma).
        rng = random.Random(5)
        p, n = 2, 2
        for _ in range(5):
            T = tnt.random_rank(n, 2, p, rng)
            if not any(T):
                continue
            zeros = 0
            for a in product(range(p), repeat=n):
                for b in product(range(p), repeat=n):
                    for c in product(range(p), repeat=n):
                        zeros += tnt.inner(T, tnt.rank_one(a, b, c, p), p) == 0
            self.assertEqual(Fraction(zeros, p ** (3 * n)),
                             tnt.zero_probability(tnt.bias(T, n, p), 1, p))

    def test_weak_key_attack_finds_slice_rank_one(self):
        rng = random.Random(7)
        pk = tnt.alek_keygen(5, 5 * 5 + 5 + 4, 2, rng)
        Tp = tnt.weak_key_attack(pk)
        self.assertIsNotNone(Tp)
        for row in pk["A"]:
            self.assertEqual(tnt.inner(row, Tp, 2), 0)
        self.assertLessEqual(tnt.flattening_rank(Tp, 5, 0, 2), 1)

    def test_irreducibility(self):
        self.assertTrue(tnt.is_irreducible([1, 0, 1], 3))   # x^2 + 1 over F_3
        self.assertFalse(tnt.is_irreducible([1, 0, 1], 5))  # x^2 + 1 = (x-2)(x+2) over F_5
        self.assertTrue(tnt.is_irreducible([1, 1, 0, 0, 1], 2))  # x^4 + x + 1

    def test_algebra_product(self):
        rng = random.Random(3)
        p, n = 251, 4
        f = tnt.find_irreducible(n, p, rng)
        a = tnt.random_rank(n, 1, p, rng)
        b = tnt.random_rank(n, 1, p, rng)
        x = tnt.random_rank(n, 3, p, rng)
        ab = tnt.algebra_mul(a, b, n, f, p)
        self.assertEqual(ab, tnt.algebra_mul(b, a, n, f, p))
        self.assertEqual(tnt.koszul_lower_bound(ab, n, p)[0], 1)
        xa = tnt.algebra_mul(x, a, n, f, p)
        for mode in range(3):
            self.assertEqual(tnt.flattening_rank(xa, n, mode, p), tnt.flattening_rank(x, n, mode, p))


if __name__ == "__main__":
    unittest.main()
