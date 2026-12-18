"""Compare the saved SageMath transcript to Python without invoking Sage."""
import unittest
from pathlib import Path

from experiments.check_fields import DATA, check
from experiments.extension_example import example


class SageRecord(unittest.TestCase):
    def test_record(self):
        path = Path(__file__).resolve().parents[1] / "results/sage-10.10.txt"
        lines = path.read_text().splitlines()
        self.assertEqual(len(lines), 8)
        self.assertEqual(lines[0], "SageMath 10.10")
        self.assertEqual(lines[-1], "OK")
        for q, line in zip((2, 3, 5, 16, 251), lines[1:6]):
            t, y = check(2 if q == 16 else q)
            self.assertEqual(line, f"{q} {tuple(t)} {tuple(y)}")
            if q == 5:
                self.assertEqual([t, y], [DATA["tensor"], DATA["y"]])

    def test_extension_basis(self):
        path = Path(__file__).resolve().parents[1] / "results/sage-10.10.txt"
        row, total = path.read_text().splitlines()[-2][1:].split(") ")
        bits = {"1": 1, "a": 2, "a^2": 4, "a^3": 8}
        def encode(poly):
            return sum(bits[term] for term in poly.split(" + "))
        t = [encode(poly) for poly in row.split(", ")]
        self.assertEqual((t, [t[0], t[-1], encode(total)]), example())
