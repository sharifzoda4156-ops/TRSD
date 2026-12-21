"""
Unit tests for T27: compact profile, ZK uniformity audit, soundness bounds,
and optional C99 accelerator bit-for-bit equivalence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from experiments.t27_zk_audit_and_accel import (
    compile_c99_accelerators,
    profile_soundness_metrics,
    run_zk_uniformity_audit,
    verify_c99_mul_equivalence,
)
from src.trsd_zk_proto import (
    PROFILES_BY_NAME,
    load_c_accel,
    prove_trsd_v02_gf16,
    verify_trsd_v02_gf16,
)


class T27ZKAuditAndAccelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parent.parent
        cls.gf16_doc = json.loads(
            (root / "results" / "example_v02_gf16.json").read_text(encoding="utf-8")
        )

    def test_soundness_profiles_meet_rom_128_target(self) -> None:
        for name in ("fast", "small", "compact"):
            m = profile_soundness_metrics(PROFILES_BY_NAME[name])
            self.assertGreater(m["delta_rom_bits"], 128.0)
            self.assertGreater(m["combined_rom_bits"], 127.0)

    @unittest.skipUnless(os.getenv("TRSD_SLOW_PYTHON") == "1", "slow pure-Python n=8 compact TZK1 test")
    def test_compact_profile_corridor_completeness_size_and_tamper(self) -> None:
        c = self.gf16_doc["corridor_n8"]
        seed_a = bytes.fromhex(c["seed_a_hex"])
        msg = b"t27-compact-test"
        salt = bytes(range(16))
        proof = prove_trsd_v02_gf16(
            c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg, profile="compact", salt=salt
        )
        self.assertEqual(len(proof), 4569)
        self.assertTrue(verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, proof))
        # Tamper 1 bit -> rejected
        bad = bytearray(proof)
        bad[100] ^= 1
        self.assertFalse(verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, bytes(bad)))

    def test_zk_uniformity_audit_no_statistical_bias(self) -> None:
        zk = run_zk_uniformity_audit(num_proofs=80, seed=2026)
        for key, st in zk["fields"].items():
            self.assertLess(abs(st["ones_z"]), 4.0, f"{key} ones_z out of range: {st}")
            self.assertLess(abs(st["pair_agree_z"]), 4.0, f"{key} pair_agree_z out of range: {st}")

    def test_missing_c_accel_falls_back_cleanly(self) -> None:
        self.assertIsNone(load_c_accel("/nonexistent/path/libtrsd_gf128.so"))

    def test_c99_accelerators_bit_exact_when_gcc_available(self) -> None:
        c = self.gf16_doc["corridor_n8"]
        seed_a = bytes.fromhex(c["seed_a_hex"])
        msg = b"t27-c99-exact"
        salt = bytes(range(16))
        with tempfile.TemporaryDirectory(prefix="trsd_t27_ut_") as tmp:
            accels = compile_c99_accelerators(Path(tmp))
            available = [acc for acc in accels.values() if acc is not None]
            if not available:
                self.skipTest("gcc not available for optional C99 accelerator check")
            ref_proof = prove_trsd_v02_gf16(
                c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg, profile="fast", salt=salt
            )
            for acc in available:
                self.assertTrue(verify_c99_mul_equivalence(acc, trials=100, seed=2026))
                c_proof = prove_trsd_v02_gf16(
                    c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg,
                    profile="fast", salt=salt, accel=acc,
                )
                self.assertEqual(c_proof, ref_proof)
                self.assertTrue(
                    verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, c_proof, accel=acc)
                )


if __name__ == "__main__":
    unittest.main()
