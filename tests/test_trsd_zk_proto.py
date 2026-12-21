"""
Unit tests for T25: Direct Degree-3 Small-Field VOLEitH prototype (`src/trsd_zk_proto.py`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from src.trsd_v02 import GF16_MUL
from src.trsd_zk_proto import (
    GF16_TO_GF2_128,
    SHIFT_EMB,
    gf2_128_mul,
    parse_proof,
    prove_trsd_v02_gf16,
    verify_trsd_v02_gf16,
)


class TRSDZKPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parent.parent
        cls.gf16_doc = json.loads(
            (root / "results" / "example_v02_gf16.json").read_text(encoding="utf-8")
        )

    def test_gf2_128_windowed_mul_and_basis_rank(self) -> None:
        # Verify windowed multiplication matches embedding homomorphism for all 16x16 pairs
        for x in range(16):
            for y in range(16):
                self.assertEqual(
                    gf2_128_mul(GF16_TO_GF2_128[x], GF16_TO_GF2_128[y]),
                    GF16_TO_GF2_128[GF16_MUL[x][y]],
                )
        # Verify {alpha^r * Z^s : r < 4, s < 32} has GF(2)-rank 128 (bijective ZK mask encoding)
        pivots = {}
        for s in range(32):
            for r in range(4):
                x = SHIFT_EMB[s][1 << r]
                while x:
                    b = x.bit_length() - 1
                    if b in pivots:
                        x ^= pivots[b]
                    else:
                        pivots[b] = x
                        break
        self.assertEqual(len(pivots), 128)

    def test_small_fixture_completeness_and_determinism_both_profiles(self) -> None:
        e = self.gf16_doc["small_cross_check"]
        seed_a = bytes.fromhex(e["seed_a_hex"])
        msg = b"t25-small-test"
        salt = bytes(range(16))
        for prof in ("fast", "small"):
            p1 = prove_trsd_v02_gf16(
                e["n"], e["R"], e["m"], seed_a, e["y"], e["terms"], msg, profile=prof, salt=salt
            )
            p2 = prove_trsd_v02_gf16(
                e["n"], e["R"], e["m"], seed_a, e["y"], e["terms"], msg, profile=prof, salt=salt
            )
            self.assertEqual(p1, p2)
            self.assertTrue(verify_trsd_v02_gf16(e["n"], e["R"], e["m"], seed_a, e["y"], msg, p1))

    @unittest.skipUnless(os.getenv("TRSD_SLOW_PYTHON") == "1", "slow pure-Python n=8 TZK1 test")
    def test_corridor_n8_completeness_and_exact_sizes(self) -> None:
        c = self.gf16_doc["corridor_n8"]
        seed_a = bytes.fromhex(c["seed_a_hex"])
        msg = b"t25-corridor-n8"
        salt = bytes(range(16))

        p_fast = prove_trsd_v02_gf16(
            c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg, profile="fast", salt=salt
        )
        self.assertEqual(len(p_fast), 6233)
        self.assertTrue(verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, p_fast))
        info_fast = parse_proof(p_fast, c["n"], c["R"])
        self.assertEqual(info_fast["wit_bytes"], 192)

        p_small = prove_trsd_v02_gf16(
            c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg, profile="small", salt=salt
        )
        self.assertEqual(len(p_small), 4953)
        self.assertTrue(verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, p_small))

    @unittest.skipUnless(os.getenv("TRSD_SLOW_PYTHON") == "1", "slow pure-Python n=8 TZK1 test")
    def test_corridor_n8_tamper_and_invalid_witness_rejected(self) -> None:
        c = self.gf16_doc["corridor_n8"]
        seed_a = bytes.fromhex(c["seed_a_hex"])
        msg = b"t25-tamper"
        salt = bytes(range(16))
        proof = prove_trsd_v02_gf16(
            c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg, profile="fast", salt=salt
        )
        # Wrong message
        self.assertFalse(
            verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg + b"x", proof)
        )
        # Tampered public syndrome y
        bad_y = list(c["y"])
        bad_y[-1] ^= 2
        self.assertFalse(verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, bad_y, msg, proof))
        # Flip bytes across every section: header, witness d, corr, GGM opening
        for offset in (0, 20, 70, 130, 400, len(proof) - 1):
            mut = bytearray(proof)
            mut[offset] ^= 0x01
            self.assertFalse(
                verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, bytes(mut)),
                f"flip at offset {offset} should be rejected",
            )
        # Forgery attempt with invalid witness (1 coordinate flipped)
        bad_terms = [[list(v) for v in tr] for tr in c["terms"]]
        bad_terms[0][0][0] ^= 1
        forged = prove_trsd_v02_gf16(
            c["n"], c["R"], c["m"], seed_a, c["y"], bad_terms, msg, profile="fast", salt=salt
        )
        self.assertFalse(verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, forged))


if __name__ == "__main__":
    unittest.main()
