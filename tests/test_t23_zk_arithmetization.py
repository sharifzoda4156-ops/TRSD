"""
Unit tests for T23 (TRSD v0.2 ZK arithmetization and degree-3 QuickSilver identities).
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from experiments.t23_zk_arithmetization import (
    GF16_ALPHA_IN_GF2_128,
    GF16_TO_GF2_128,
    compute_arithmetization_table,
    format_report,
    gf2_128_mul,
    gf251_ext_add,
    gf251_ext_embed,
    gf251_ext_mul,
    verify_quicksilver_deg3_gf16,
    verify_quicksilver_deg3_gf251,
)
from src.trsd_v02 import GF16_MUL


class T23ZKArithmetizationTests(unittest.TestCase):
    def test_gf16_embedding_into_gf2_128_is_field_homomorphism(self) -> None:
        a = GF16_ALPHA_IN_GF2_128
        a2 = gf2_128_mul(a, a)
        a4 = gf2_128_mul(a2, a2)
        self.assertEqual(a4 ^ a ^ 1, 0)
        for x in range(16):
            for y in range(16):
                self.assertEqual(GF16_TO_GF2_128[x] ^ GF16_TO_GF2_128[y], GF16_TO_GF2_128[x ^ y])
                self.assertEqual(
                    gf2_128_mul(GF16_TO_GF2_128[x], GF16_TO_GF2_128[y]),
                    GF16_TO_GF2_128[GF16_MUL[x][y]],
                )

    def test_gf251_ext_ring_axioms(self) -> None:
        z = (0, 1) + (0,) * 15
        z2 = gf251_ext_mul(z, z)
        self.assertEqual(z2[2], 1)
        # Check Z^17 == -(Z + 14) mod 251 = 250*Z + 237
        p = gf251_ext_embed(1)
        for _ in range(17):
            p = gf251_ext_mul(p, z)
        expected = (237, 250) + (0,) * 15
        self.assertEqual(p, expected)
        # Distributivity check
        a = tuple((3 * i + 7) % 251 for i in range(17))
        b = tuple((5 * i + 11) % 251 for i in range(17))
        c = tuple((7 * i + 13) % 251 for i in range(17))
        self.assertEqual(
            gf251_ext_mul(a, gf251_ext_add(b, c)),
            gf251_ext_add(gf251_ext_mul(a, b), gf251_ext_mul(a, c)),
        )

    def test_strategy_ranking_s4_beats_s2_s3_s1(self) -> None:
        for q in (16, 251):
            rows = {r.strategy: r for r in compute_arithmetization_table(q, 8, 16, 360)}
            self.assertLess(
                rows["S4_direct_deg3_VOLEitH"].size_small_bytes,
                rows["S2_precommitMa_deg2_VOLEitH"].size_small_bytes,
            )
            self.assertLess(
                rows["S2_precommitMa_deg2_VOLEitH"].size_small_bytes,
                rows["S3_5pass_batched_MPCitH"].size_small_bytes,
            )
            self.assertLess(
                rows["S3_5pass_batched_MPCitH"].size_small_bytes,
                rows["S1_naive_VOLEitH"].size_small_bytes,
            )
            # S4 over GF(16) at n=8,R=16,m=360 stays under 5.5 KB in small profile
            if q == 16:
                self.assertLess(rows["S4_direct_deg3_VOLEitH"].size_small_bytes, 5500)

    def test_quicksilver_deg3_gf16_corridor_fixture(self) -> None:
        root = Path(__file__).resolve().parent.parent
        doc = json.loads((root / "results" / "example_v02_gf16.json").read_text(encoding="utf-8"))
        for key in ("small_cross_check", "corridor_n8"):
            entry = doc[key]
            honest = verify_quicksilver_deg3_gf16(
                entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
                seed=2026, tamper_witness=False,
            )
            tampered = verify_quicksilver_deg3_gf16(
                entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
                seed=2026, tamper_witness=True,
            )
            self.assertTrue(honest["s3_batch_ok"])
            self.assertTrue(honest["s4_quicksilver_deg3_ok"])
            self.assertFalse(tampered["s3_batch_ok"])
            self.assertFalse(tampered["s4_quicksilver_deg3_ok"])

    def test_quicksilver_deg3_gf251_small_fixture(self) -> None:
        root = Path(__file__).resolve().parent.parent
        doc = json.loads((root / "results" / "example_v02_gf251.json").read_text(encoding="utf-8"))
        entry = doc["small_cross_check"]
        honest = verify_quicksilver_deg3_gf251(
            entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
            seed=2026, tamper_witness=False,
        )
        tampered = verify_quicksilver_deg3_gf251(
            entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
            seed=2026, tamper_witness=True,
        )
        self.assertTrue(honest["s3_batch_ok"])
        self.assertTrue(honest["s4_quicksilver_deg3_ok"])
        self.assertFalse(tampered["s3_batch_ok"])
        self.assertFalse(tampered["s4_quicksilver_deg3_ok"])

    def test_report_renders(self) -> None:
        txt = format_report()
        self.assertIn("S4_direct_deg3_VOLEitH", txt)
        self.assertIn("GF(16) corridor n=8,R=16,m=360", txt)
        self.assertIn("GF(251) corridor n=8,R=16,m=360", txt)


if __name__ == "__main__":
    unittest.main()
