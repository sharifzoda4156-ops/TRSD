import random
import unittest

from src import t52_tools as t
from src import tensor_noise_trapdoor as tnt
from src import tensor_sketch_decoder as tsd


class T52Tests(unittest.TestCase):
    def test_twisted_product_preserves_rank_one_and_identity(self):
        rng = random.Random(11)
        n, p = 3, 7
        alg = t.CubeAlgebra(n, p, rng)
        a = tnt.random_rank(n, 1, p, rng)
        b = tnt.random_rank(n, 1, p, rng)
        ab = alg.twisted_mul(a, b)
        for m in range(3):
            self.assertLessEqual(t.mode_rank(ab, n, m, p), 1)
        h, y, r = ([rng.randrange(p) for _ in range(n ** 3)] for _ in range(3))
        self.assertEqual(alg.twisted_mul(alg.twisted_mul(h, y), r),
                         alg.twisted_mul(alg.twisted_mul(h, r), y))

    def test_unbalanced_product_is_degenerate(self):
        # Theorem D: two y-axes in one output factor => y -> mu(h, y) is not injective.
        rng = random.Random(12)
        n, p = 3, 5
        alg = t.CubeAlgebra(n, p, rng)
        h = [rng.randrange(p) for _ in range(n ** 3)]
        cols = []
        for idx in range(n ** 3):
            e = [0] * (n ** 3)
            e[idx] = 1
            cols.append(t.unbalanced_product(h, e, alg))
        self.assertLess(tsd.rank(cols, p), n ** 3)

    def test_d2_attack_random_linear_map(self):
        rng = random.Random(13)
        n = 5
        cols = [rng.getrandbits(n ** 3) for _ in range(n ** 3)]
        x = t.secret_with_mode_rank(n, 1, 2, rng)
        y = t.secret_with_mode_rank(n, 1, 2, rng)
        s = t.to_mask(x) ^ t.apply_linear_mask(cols, t.to_mask(y))
        res, _ = t.d2_attack_gf2(n, cols, s, 1, 1, 2, 2, rng, 5000)
        self.assertIsNotNone(res)
        self.assertEqual(res, (x, y))

    def test_layered_scheme_and_peeling(self):
        rng = random.Random(14)
        key = t.layered_keygen(5, [2, 2, 2], rng, extra=2)
        fl = t.peel_attack(key["P"], key["k"], 5, rng, level_trials=600)
        self.assertIsNotNone(fl)
        for _ in range(4):
            x = [rng.randrange(5) for _ in range(key["k"])]
            c = t.encrypt_layered(key, x)
            own = t.owner_decrypt(key, c)
            if own is None:
                continue
            self.assertEqual(own, x)
            self.assertEqual(t.attacker_decrypt(key["P"], fl, key["k"], 5, c), x)

    def test_linear_decomposition_attack(self):
        rng = random.Random(15)
        n, p = 3, 11
        f = tnt.find_irreducible(n, p, rng)
        tab = tnt._reduce_table(n, f, p)
        T0 = [rng.randrange(p) for _ in range(n ** 3)]
        gA = t.random_torus_element(n, f, p, tab, rng)
        gB = t.random_torus_element(n, f, p, tab, rng)
        TA, TB = tsd.matvec(gA, T0, p), tsd.matvec(gB, T0, p)
        key = tsd.matvec(gA, TB, p)
        self.assertEqual(key, tsd.matvec(gB, TA, p))
        samples = [t.random_torus_element(n, f, p, tab, rng) for _ in range(n ** 3 + 4)]
        self.assertEqual(t.linear_decomposition_attack(samples, T0, TA, TB, p), key)


if __name__ == "__main__":
    unittest.main()
