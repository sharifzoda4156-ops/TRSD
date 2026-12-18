"""Portable field checks. Optionally compare the reviewed input via T08_SOURCE."""
import hashlib
import itertools
import os
from pathlib import Path
import random
import unittest

SOURCE = os.environ.get("T08_SOURCE")
EXPECTED = "aad2981e4b6f26a5958243bb84dae19cfe53fe74a6b694435a245d4c12035831"


def reviewed(path):
    """Load only the two field classes and three sampling functions of a pinned file."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Unexpected SHA-256. No input code loaded.")
    lines = raw.decode("utf-8").splitlines()
    scope = {"random": random}
    exec(compile("\n".join(lines[13:117]), "<reviewed field and sample definitions>", "exec"), scope)
    return scope


def product(a, b, q):
    if q == 251:
        return (a*b) % q
    if q != 16:
        raise ValueError("Unsupported field")
    poly = 0
    for bit in range(4):
        if (b >> bit) & 1:
            poly ^= a << bit
    while poly.bit_length() >= 5:
        poly ^= 0b10011 << (poly.bit_length()-5)
    return poly


def plus(a, b, q):
    return a ^ b if q == 16 else (a+b) % q


class Reference(unittest.TestCase):
    def test_inverse_count(self):
        for q in (16, 251):
            for a in range(1, q):
                self.assertEqual(sum(product(a, b, q) == 1 for b in range(q)), 1)

    def test_polynomial(self):
        self.assertEqual(product(8, 2, 16), 3)
        self.assertEqual(product(2, 9, 16), 1)
        self.assertEqual(product(2, 126, 251), 1)

    def test_support(self):
        # Exhaustive miniature example over GF(2), dimension 3.
        vectors = set(itertools.product(range(2), repeat=3)) - {(0, 0, 0)}
        self.assertEqual(len(vectors), 7)
        self.assertEqual(sum(v[0] == 1 for v in vectors), 4)


@unittest.skipUnless(SOURCE, "Set T08_SOURCE to the reviewed original file")
class InputAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = reviewed(SOURCE)
        cls.fields = (cls.code["GF16"](), cls.code["GFPrime"](251))

    def test_field_operations(self):
        for f in self.fields:
            q = f.q
            with self.assertRaises(ZeroDivisionError):
                f.inv(0)
            for a in range(q):
                self.assertEqual(plus(a, f.neg(a), q), 0)
                if a:
                    inverse = f.inv(a)
                    self.assertTrue(0 < inverse < q)
                    self.assertEqual(product(a, inverse, q), 1)
                for b in range(q):
                    self.assertEqual(f.add(a, b), plus(a, b, q))
                    self.assertEqual(f.sub(a, b), a ^ b if q == 16 else (a-b) % q)
                    self.assertEqual(f.mul(a, b), product(a, b, q))

    def test_zero_rejection(self):
        class Stream:
            values = iter([0, 0, 0, 0, 1, 0])
            def randrange(self, q):
                return next(self.values)
        self.assertEqual(self.code["random_nonzero_vector"](3, self.fields[0], Stream()), [0, 1, 0])

    def test_forward_samples(self):
        for f in self.fields:
            for n in (4, 5):
                for seed in range(32):
                    rng = random.Random(seed)
                    terms = []
                    for _ in range(n+1):
                        factors = []
                        while len(factors) < 3:
                            v = [rng.randrange(f.q) for _ in range(n)]
                            if any(v):
                                factors.append(v)
                        terms.append(factors)
                    got = self.code["sample_planted_tensor"](n, n+1, f, random.Random(seed))
                    for i, j, k in itertools.product(range(n), repeat=3):
                        ref = 0
                        for u, v, w in terms:
                            ref = plus(ref, product(u[i], product(v[j], w[k], f.q), f.q), f.q)
                        self.assertEqual(got[i][j][k], ref)

    def test_uniform_indexing(self):
        for f in self.fields:
            for n in (4, 5):
                rng = random.Random(2026)
                cube = self.code["sample_uniform_tensor"](n, f, random.Random(2026))
                self.assertEqual([x for plane in cube for row in plane for x in row],
                                 [rng.randrange(f.q) for _ in range(n**3)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
