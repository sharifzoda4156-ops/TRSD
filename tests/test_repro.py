"""Independent checks for the forward-only T09–T11 audit."""
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import unittest

from experiments.repro import ROOT, exact, probabilities, sample, wilson, draw
from src.trsd import expand, measure, matches


class ForwardAudit(unittest.TestCase):
    def test_weighted_histogram_by_direct_enumeration(self):
        for q in (2, 3):
            vectors = [v for v in product(range(q), repeat=2) if any(v)]
            # Keep duplicates and use explicit indexing instead of expand().
            terms = [tuple(u[i]*v[j]*w[k] % q for i, j, k in product(range(2), repeat=3))
                     for u, v, w in product(vectors, repeat=3)]
            direct = Counter(tuple((x+y) % q for x, y in zip(a, b))
                             for a in terms for b in terms)
            weighted, ranks = exact(q)
            self.assertEqual(direct, weighted)
            self.assertEqual(set(ranks), set(direct) | set(terms) | {(0,)*8})
            self.assertEqual(sum(direct.values()), (q**2-1)**6)
            self.assertEqual(sum(k == 1 for k in ranks.values()), (q**2-1)**3//(q-1)**2)

    def test_collision_partition(self):
        for q in (2, 3):
            pairs, ranks = exact(q)
            for weights in (pairs, dict.fromkeys(ranks, 1)):
                p = probabilities(weights, ranks, q)
                self.assertEqual(p["same_output"], p["same_tensor"]+p["distinct_same_output"])
                self.assertEqual(p["rank0"]+p["rank1"]+p["rank2"], 1)
            self.assertEqual(p["same_tensor"], Fraction(1, len(ranks)))

    def test_one_row_exact(self):
        for q in (2, 3):
            # Two distinct tensors with one nonzero entry each.
            x, y = [1]+[0]*7, [0]*7+[1]
            hits = sum(measure(2,q,[row],x) == measure(2,q,[row],y)
                       for row in product(range(q), repeat=8))
            self.assertEqual(hits, q**7)

    def test_cancellation_and_symmetries(self):
        for q in (2, 3, 5, 251):
            u, v, w = [0,1], [1,1], [1,0]
            term = (u, v, w)
            neg = ([0,q-1], v, w)
            self.assertEqual(expand(2,q,[term,neg]), [0]*8)
            for c in range(1, q):
                inv = pow(c, -1, q)
                changed = ([0,c], [inv,inv], w)
                self.assertEqual(expand(2,q,[term,neg]), expand(2,q,[neg,changed]))
            self.assertTrue(matches(2,q,2,[[1]*8],[0],[term,neg]))
            self.assertFalse(matches(2,q,1,[[1]*8],[0],[term,neg]))

    def test_rejection(self):
        class Tape:
            values = iter([0,0]+[1,0]*6)
            def randrange(self, q):
                return next(self.values)
        self.assertEqual(draw(Tape(),3), (2,0,0,0,0,0,0,0))

    def test_seed_replay(self):
        _, ranks = exact(3)
        for law in ("factors", "uniform"):
            a = sample(3, ranks, law, 42, 64)
            self.assertEqual(a, sample(3, ranks, law, 42, 64))
            self.assertEqual(sum(a[f"rank{i}"] for i in range(3)), 64)
            self.assertEqual(a["same_output"], a["same_tensor"]+a["distinct_same_output"])

    def test_wilson(self):
        self.assertEqual(wilson(0, 100)[0], 0)
        self.assertEqual(wilson(100, 100)[1], 1)
        self.assertAlmostEqual(wilson(50, 100)[0], 0.40383153, places=7)
        with self.assertRaises(ValueError):
            wilson(1, 0)

    def test_archived_checksums_and_totals(self):
        base = ROOT/"results/t09_t11"
        meta = json.loads((base/"environment.json").read_text())
        for name, digest in meta["data_sha256"].items():
            self.assertEqual(sha256((base/name).read_bytes()).hexdigest(), digest)
        with (base/"runs.csv").open() as f:
            runs = list(csv.DictReader(f))
        self.assertEqual(len(runs), 16)
        with (base/"summary.csv").open() as f:
            for stat in csv.DictReader(f):
                group = [r for r in runs if (r["q"], r["law"]) == (stat["q"], stat["law"])]
                self.assertEqual(len(group), 4)
                self.assertEqual(sum(int(r[stat["event"]]) for r in group), int(stat["hits"]))
                self.assertEqual(sum(int(r["pairs"]) for r in group), int(stat["pairs"]))
