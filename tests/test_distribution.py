"""Cross-check the binary example with Cartesian supports and symmetric difference."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import unittest

from experiments.distribution import summary


class DistributionTests(unittest.TestCase):
    def test_supports(self):
        subsets = ((0,), (1,), (0, 1))
        boxes = {frozenset(product(*axes)) for axes in product(subsets, repeat=3)}
        counts = Counter(a ^ b for a, b in product(boxes, repeat=2))
        hist = Counter((0 if not s else 1 if s in boxes else 2, count)
                       for s, count in counts.items())
        data = summary()
        self.assertEqual(len(boxes), 27)
        self.assertEqual(len(counts), data["distinct_tensors"])
        self.assertEqual(hist, {(row["rank"], row["pairs_per_tensor"]): row["tensors"]
                                for row in data["classes"]})

    def test_exact_counts(self):
        data = summary()
        self.assertEqual(data["ordered_pairs"], 3**6)
        self.assertEqual(data["distinct_tensors"], 190)
        self.assertEqual(data["total_variation"], "698/2565")
        saved = Path(__file__).resolve().parents[1] / "results/distribution.json"
        self.assertEqual(json.loads(saved.read_text()), data)
