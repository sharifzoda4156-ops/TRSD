"""Known-answer tests for the T32 encoding and the underlying TZK2 APIs."""

import json
import os
import shutil
import unittest

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines, detect_cpu_features
from experiments.t34_vectors import CASES, VECTORS, bind, inputs
from src.trsd_zk_v2 import prove_trsd_v02_gf16_v2, verify_trsd_v02_gf16_v2


class T34Vectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(VECTORS.read_text(encoding="utf-8"))
        cls.args, cls.terms, cls.pk = inputs()

    def test_encoding(self):
        self.assertEqual(self.data["format"], "TRSD-SIG-v1/TZK2")
        self.assertEqual(self.data["fixture"], "example_v02_gf16.json#corridor_n8")
        self.assertEqual(len(self.pk), 212)
        self.assertEqual(self.data["pk"], self.pk.hex())
        self.assertEqual(len(self.data["vectors"]), len(CASES))
        for i, (name, pid, size, msg) in enumerate(CASES):
            row = self.data["vectors"][i]
            self.assertEqual((row["profile"], row["id"], row["message"]),
                             (name, pid, msg.hex()))
            self.assertEqual(row["salt"], bytes(range(i * 16, i * 16 + 16)).hex())
            self.assertEqual(row["bound"], bind(pid, self.pk, msg).hex())
            proof = bytes.fromhex(row["proof"])
            self.assertEqual(len(proof), size)
            self.assertEqual(proof[:21], b"TZK2" + bytes([pid]) + bytes.fromhex(row["salt"]))

    def test_python_rejects_bad_length(self):
        for row in self.data["vectors"]:
            proof = bytes.fromhex(row["proof"])
            for bad in (proof[:-1], proof + b"\x00"):
                self.assertFalse(verify_trsd_v02_gf16_v2(
                    *self.args, bytes.fromhex(row["bound"]), bad, c_engine=None
                ))

    def check_engine(self, engine, row, action):
        bound = bytes.fromhex(row["bound"])
        proof = bytes.fromhex(row["proof"])
        if action == "prove":
            actual = prove_trsd_v02_gf16_v2(
                *self.args, self.terms, bound, profile=row["profile"],
                salt=bytes.fromhex(row["salt"]), c_engine=engine
            )
            self.assertEqual(actual, proof)
        else:
            self.assertTrue(verify_trsd_v02_gf16_v2(
                *self.args, bound, proof, c_engine=engine
            ))

    @unittest.skipUnless(shutil.which("gcc"), "optional C99 engines need gcc")
    def test_c99(self):
        engines = build_tzk2_c_engines()
        self.assertIsNotNone(engines["c99-portable"])
        cpu = detect_cpu_features()
        if (cpu["arch"] in ("x86_64", "AMD64")
                and cpu["has_aes"] and cpu["has_pclmul"]):
            self.assertIsNotNone(engines["c99-aesni-pclmul"])
        for name, engine in engines.items():
            if engine is None:
                continue
            for row in self.data["vectors"]:
                with self.subTest(engine=name, profile=row["profile"]):
                    self.check_engine(engine, row, "prove")
                    self.check_engine(engine, row, "verify")
                    changed = bytes.fromhex(row["message"]) + b"\x00"
                    self.assertFalse(verify_trsd_v02_gf16_v2(
                        *self.args, bind(row["id"], self.pk, changed),
                        bytes.fromhex(row["proof"]), c_engine=engine
                    ))

    @unittest.skipUnless(
        os.getenv("TRSD_SLOW_PYTHON") == "1" or os.getenv("TRSD_T34_FULL") == "1",
        "slow pure-Python n=8 replay (set TRSD_SLOW_PYTHON=1 or TRSD_T34_FULL=1)",
    )
    def test_python_fast(self):
        self.check_engine(None, self.data["vectors"][0], "prove")
        self.check_engine(None, self.data["vectors"][0], "verify")

    @unittest.skipUnless(os.getenv("TRSD_T34_FULL") == "1", "slow Python replay")
    def test_python_small_and_compact(self):
        for row in self.data["vectors"][1:]:
            with self.subTest(profile=row["profile"]):
                self.check_engine(None, row, "prove")
                self.check_engine(None, row, "verify")
