"""Portable example encoding and regression checks."""
import csv
import json
from pathlib import Path
import unittest

from experiments.practicality import sample
from src.fixture import HEADER, MAGIC, decode, encode, verify

RESULTS = Path(__file__).resolve().parents[1] / "results"


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.obj = json.loads((RESULTS/"example.json").read_text())
        self.obj.pop("tensor")
        self.raw = bytes.fromhex((RESULTS/"t12/example.hex").read_text())

    def test_reference(self):
        self.assertEqual(self.raw, encode(**self.obj))
        self.assertEqual(decode(self.raw), self.obj)
        self.assertTrue(verify(self.raw))
        self.assertEqual(len(self.raw), 28)

    def test_hand_encoded_binary(self):
        # q=2, n=m=1, no factors. Row [1] and output [0] yield bits 10.
        raw = bytes.fromhex("54525331 02 0001 0001 0000 0000 80")
        self.assertEqual(encode(1,2,0,[[1]],[0],[]), raw)
        self.assertTrue(verify(raw))

    def test_bad_relation(self):
        self.obj["y"][0] = 4
        raw = encode(**self.obj)
        self.assertEqual(decode(raw), self.obj)
        self.assertFalse(verify(raw))

    def test_lengths_and_markers(self):
        for size in range(len(self.raw)):
            with self.assertRaises(ValueError):
                decode(self.raw[:size])
        for raw in [None, self.raw+b"\x00", b"XXXX"+self.raw[4:],
                    self.raw[:-1]+bytes([self.raw[-1] | 1])]:
            with self.assertRaises(ValueError):
                decode(raw)

    def test_invalid_element(self):
        # binary 11 is not a field element of GF(3).
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            decode(HEADER.pack(MAGIC,3,1,1,0,0)+b"\xc0")

    def test_header_limits(self):
        for fields in [(16,1,1,0,0), (3,0,1,0,0), (3,1,0,0,0),
                       (3,1,1,1,2), (3,65535,65535,0,0)]:
            with self.assertRaises(ValueError):
                decode(HEADER.pack(MAGIC,*fields))
        with self.assertRaisesRegex(ValueError, "element limit"):
            decode(HEADER.pack(MAGIC,2,100,1,0,0))

    def test_invalid_values(self):
        for changes in (dict(q=257), dict(q=True), dict(terms=None), dict(rows=[]),
                        dict(terms=[None]), dict(terms=[[[1],[1],[1]]]),
                        dict(rows=[[1]]), dict(y=[True,0,0]), dict(y=[5,0,0]),
                        dict(y=[0,-1,0]), dict(bound=1), dict(n=1.5)):
            with self.assertRaises(ValueError):
                encode(**(self.obj | changes))

    def test_all_bit_widths(self):
        for q in (2,3,5,11,17,37,67,251):
            for m in range(1, 9):
                obj = sample(2,q,m,2,100*q+m)
                blob = encode(**obj)
                self.assertEqual(decode(blob), obj)
                self.assertTrue(verify(blob))
                values = sum(obj["rows"], []) + obj["y"] + [
                    x for triple in obj["terms"] for v in triple for x in v]
                w = (q-1).bit_length()
                bits = "".join(format(x, f"0{w}b") for x in values)
                bits += "0" * (-len(bits) % 8)
                self.assertEqual(blob[HEADER.size:], int(bits,2).to_bytes(len(bits)//8,"big"))

    def test_recorded_sizes(self):
        with (RESULTS/"t12/sizes.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 9)
        for row in rows:
            obj = sample(*(int(row[key]) for key in ("n","q","m","R","seed")))
            bits = sum(int(row[key]) for key in ("A_bits","y_bits","terms_bits"))
            self.assertEqual(len(encode(**obj)), int(row["binary_bytes"]))
            self.assertEqual(int(row["binary_bytes"]), 13+(bits+7)//8)
            self.assertEqual(len(json.dumps(obj, separators=(",",":"))), int(row["compact_json_bytes"]))
