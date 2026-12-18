"""Reconcile T05 with Shaw, Gordon and Havlicek, section 4.1."""
from math import comb
import unittest

from experiments.distribution import summary


class BinaryMultiplicity(unittest.TestCase):
    def test_orbit_counts(self):
        # For a fixed first triple, choose which factors change.
        # Each changed factor has two possible replacements.
        sizes = [1, 27, 54, 108]
        ranks = [0, 1, 2, 2]
        predicted = {}
        for d, (size, rank) in enumerate(zip(sizes, ranks)):
            pairs = 27 * comb(3, d) * 2**d
            weight, remainder = divmod(pairs, size)
            self.assertEqual(remainder, 0)
            predicted[rank, weight] = size
        rows = summary()["classes"]
        self.assertEqual(len(rows), len(predicted))
        self.assertEqual(predicted, {(r["rank"], r["pairs_per_tensor"]): r["tensors"]
                                     for r in rows})
