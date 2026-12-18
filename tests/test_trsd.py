import unittest
from itertools import product

from src.trsd import expand, matches, measure


class ForwardTests(unittest.TestCase):
    def test_axis_order(self):
        basis = [[1, 0], [0, 1]]
        for i, j, k in product(range(2), repeat=3):
            t = expand(2, 2, [(basis[i], basis[j], basis[k])])
            self.assertEqual(sum(t), 1)
            self.assertEqual(t[4*i + 2*j + k], 1)

    def test_cancellation(self):
        term = ([1], [1], [1])
        self.assertEqual(expand(1, 2, [term, term]), [0])
        self.assertTrue(matches(1, 2, 0, [[1]], [0], []))

    def test_witness(self):
        terms = [([2], [2], [2])]
        self.assertTrue(matches(1, 5, 1, [[2]], [1], terms))
        self.assertFalse(matches(1, 5, 1, [[2]], [2], terms))
        self.assertFalse(matches(1, 5, 0, [[2]], [1], terms))

    def test_field(self):
        for q in (0, 1, 4, 16, 25):
            with self.assertRaises(ValueError):
                expand(2, q, [])

    def test_bad_rows(self):
        for rows in ([], [[]], [[1, 0]], [[-1]], [[5]], [[True]]):
            with self.assertRaises(ValueError):
                measure(1, 5, rows, [1])

    def test_linearity(self):
        for q in (2, 3, 5):
            a = [i % q for i in range(8)]
            b = a[::-1]
            rows = [a, b, [1]*8]
            lhs = measure(2, q, rows, [(x+y) % q for x, y in zip(a, b)])
            rhs = [(x+y) % q for x, y in zip(measure(2, q, rows, a), measure(2, q, rows, b))]
            self.assertEqual(lhs, rhs)
