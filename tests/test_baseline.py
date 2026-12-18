"""Regression tests for the two constant controls."""
from itertools import product
import unittest

from experiments.baseline import trial
from src.trsd import matches, measure


class BaselineTests(unittest.TestCase):
    def test_all_binary_rows(self):
        e = [1, 0]
        for t, expected in (([0]*8, 256), ([0]*7+[1], 128)):
            empty = fixed = 0
            for row in product((0, 1), repeat=8):
                y = measure(2, 2, [row], t)
                empty += matches(2, 2, 2, [row], y, [])
                fixed += matches(2, 2, 2, [row], y, [(e, e, e)])
            self.assertEqual(empty, expected)
            self.assertEqual(fixed, 128)

    def test_replay(self):
        record = trial(4, 20, 104)
        self.assertEqual(record, trial(4, 20, 104))
        for key in ("empty", "fixed"):
            self.assertLessEqual(record["accepted_by_m"][16][key],
                                 record["accepted_by_m"][8][key])

    def test_extension_control(self):
        from experiments.control_fields import extension
        from experiments.extension_example import example
        rows = [[1]+[0]*7, [0]*7+[1], [1]*8]
        terms = [([2, 1], [9, 1], [1, 2])]
        self.assertEqual(extension(terms, rows, 2), example())
        self.assertEqual(extension(terms*2, rows, 2), ([0]*8, [0]*3))

    def test_control_replay(self):
        from experiments.control_fields import trial as other
        for q in (16, 251):
            record = other(4, q, 10, 11)
            self.assertEqual(record, other(4, q, 10, 11))
