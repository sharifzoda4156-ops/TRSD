import random
import unittest

from experiments.t48_trapdoor_exploration import combinatorial_cost, maxminors_cost
from src.tensor_hqc_toy import (
    FlatteningKeyRecovery,
    Gabidulin,
    TensorAlgebra,
    TensorHQC,
    gf2_rank,
    is_irreducible,
)


class AlgebraTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(48)
        self.A = TensorAlgebra(5)

    def test_irreducible(self):
        self.assertTrue(is_irreducible(0b100101))  # x^5 + x^2 + 1
        self.assertFalse(is_irreducible(0b100001))  # x^5 + 1 = (x + 1)(...)

    def test_ring_axioms(self):
        A, rng = self.A, self.rng
        for _ in range(3):
            a, b, c = A.random(rng), A.random(rng), A.random(rng)
            self.assertEqual(A.mul(a, b), A.mul(b, a))
            self.assertEqual(A.mul(A.mul(a, b), c), A.mul(a, A.mul(b, c)))
            self.assertEqual(A.mul(a, A.add(b, c)), A.add(A.mul(a, b), A.mul(a, c)))
        one = A.rank_one(1, 1, 1)
        a = A.random(rng)
        self.assertEqual(A.mul(a, one), a)

    def test_rank_submultiplicative(self):
        A, rng = self.A, self.rng
        for _ in range(5):
            x, y = A.random_rank(2, rng), A.random_rank(1, rng)
            p = A.mul(x, y)
            for mode in (1, 2, 3):
                self.assertLessEqual(A.flat_rank(p, mode), 2)

    def test_views_roundtrip(self):
        A = self.A
        x = A.random(self.rng)
        self.assertEqual(A.from_bits(A.to_bits(x)), x)
        self.assertEqual(A.from_slices(A.slices(x)), x)
        # the bit layout follows pos(i, j, k) = (i n + j) n + k
        e = A.rank_one(1 << 2, 1 << 3, 1 << 4)
        self.assertEqual(A.to_bits(e), 1 << ((2 * 5 + 3) * 5 + 4))


class GabidulinTests(unittest.TestCase):
    def test_decodes_up_to_t(self):
        rng = random.Random(7)
        G = Gabidulin(6, 2, 36)
        for t in range(G.t + 1):
            m = [rng.getrandbits(36) for _ in range(2)]
            basis = [rng.getrandbits(36) for _ in range(t)]
            err = [0] * 6
            for i in range(6):
                for b in basis:
                    if rng.random() < 0.5:
                        err[i] ^= b
            r = [c ^ e for c, e in zip(G.encode(m), err)]
            self.assertLessEqual(gf2_rank(err), t)
            self.assertEqual(G.decode(r), m)


class SchemeTests(unittest.TestCase):
    def test_correctness_and_flattening_attack(self):
        rng = random.Random(2026)
        S = TensorHQC(6, 2, 1, 1, 0)
        pk, (x, y) = S.keygen(rng)
        m = S.random_message(rng)
        self.assertEqual(S.decrypt(y, S.encrypt(pk, m, rng)), m)
        atk = FlatteningKeyRecovery(S.A, pk[0])
        res = atk.run(pk[1], rng)
        self.assertIsNotNone(res)
        x2, y2, _ = res
        self.assertEqual(S.A.add(x2, S.A.mul(pk[0], y2)), pk[1])
        m2 = S.random_message(rng)
        self.assertEqual(S.decrypt(y2, S.encrypt(pk, m2, rng)), m2)

    def test_cost_models_are_finite(self):
        c, a = maxminors_cost(2 * 64, 64, 8, 2, 1.0)
        self.assertEqual(a, 0)
        self.assertLess(c, 64)
        self.assertGreater(combinatorial_cost(2 * 44 * 44, 44 * 44, 44, 6, 1.0), 128)


if __name__ == "__main__":
    unittest.main()
