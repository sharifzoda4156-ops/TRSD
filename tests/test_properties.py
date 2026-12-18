"""Small deterministic examples for T03 and T04."""
import unittest
from itertools import product
from random import Random

from src.trsd import expand, measure, matches
from experiments.check_fields import DATA, check

E, F, G = [1, 0], [0, 1], [1, 1]


def unfold(t, axis):
    """Two rows indexed by the chosen axis, other indices lexicographic."""
    return [[t[4*i + 2*j + k] for i, j, k in product(range(2), repeat=3)
             if (i, j, k)[axis] == row] for row in range(2)]


class Properties(unittest.TestCase):
    def test_prime_fields(self):
        for p in (2, 3, 5, 251):
            with self.subTest(p=p):
                check(p)

    def test_same_tensor_and_measurements(self):
        u, v, w = DATA["terms"][0]
        scaled = ([2*x % 5 for x in u], [3*x % 5 for x in v], w)
        for terms in (DATA["terms"][::-1], [scaled, DATA["terms"][1]]):
            t = expand(2, 5, terms)
            self.assertEqual(t, DATA["tensor"])
            self.assertEqual(measure(2, 5, DATA["rows"], t), DATA["y"])

    def test_axes(self):
        t = list(range(8))
        self.assertEqual(unfold(t, 0), [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(unfold(t, 1), [[0, 1, 4, 5], [2, 3, 6, 7]])
        self.assertEqual(unfold(t, 2), [[0, 2, 4, 6], [1, 3, 5, 7]])

    def test_axis_contractions(self):
        rng = Random(20261218)
        for p in (2, 3, 5, 251):
            for _ in range(12):
                terms = [[[rng.randrange(p) for _ in range(2)] for _ in range(3)]
                         for _ in range(3)]
                t = expand(2, p, terms)
                for d in range(3):
                    a, b = [j for j in range(3) if j != d]
                    expected = [[sum(s[d][i]*s[a][j]*s[b][k] for s in terms) % p
                                 for j, k in product(range(2), repeat=2)] for i in range(2)]
                    self.assertEqual(unfold(t, d), expected)

    def test_three_terms_can_have_rank_one(self):
        t = expand(2, 2, [(E, E, E), (E, F, E), (E, F, E)])
        for d in range(3):
            self.assertEqual(unfold(t, d), [[1, 0, 0, 0], [0]*4])

    def test_distinct_tensors_same_measurement(self):
        rows = [[1]+[0]*7]
        first, second = [(E, E, E)], [(E, E, G)]
        self.assertNotEqual(expand(2, 2, first), expand(2, 2, second))
        for terms in (first, second):
            self.assertTrue(matches(2, 2, 1, rows, [1], terms))

    def test_fixed_tensor_distinct_minimal_decompositions(self):
        identity = [[int(i == j) for j in range(8)] for i in range(8)]
        y = [1, 0, 0, 0, 0, 0, 1, 0]
        for terms in ([(E, E, E), (F, F, E)], [(E, G, E), (G, F, E)]):
            self.assertTrue(matches(2, 2, 2, identity, y, terms))
        self.assertEqual(unfold(y, 0), [[1, 0, 0, 0], [0, 0, 1, 0]])

    def test_invalid_factors(self):
        for u in ([1], [1, 5], [1, -1], [1, 0.0]):
            with self.assertRaises(ValueError):
                expand(2, 5, [(u, E, E)])

    def test_extension(self):
        from experiments.extension_example import example, mul
        for a in range(1, 16):
            self.assertEqual({mul(a, b) for b in range(16)}, set(range(16)))
        self.assertEqual(example(), ([1, 2, 2, 4, 9, 1, 1, 2], [1, 2, 14]))
