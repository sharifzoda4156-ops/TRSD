"""Tests for T30: AES-128-CTR inside TZK2, full C99 constant-time engine, bit-exactness, and CT audit."""

from __future__ import annotations

import shutil
import unittest

from experiments.t29_tzk2_one_tree_bavc import load_gf16_fixtures
from experiments.t30_c99_aesni_ct_engine import (
    FIPS197_KATS,
    build_tzk2_c_engines,
    static_constant_time_audit,
)
from src.trsd_zk_v2 import (
    aes128_encrypt_block,
    load_tzk2_c_engine,
    prove_trsd_v02_gf16_v2,
    verify_trsd_v02_gf16_any,
    verify_trsd_v02_gf16_v2,
)


class T30C99AESNIConstantTimeTests(unittest.TestCase):
    def test_python_fips197_aes128_kats(self) -> None:
        for key_hex, pt_hex, exp_hex in FIPS197_KATS:
            got = aes128_encrypt_block(bytes.fromhex(key_hex), bytes.fromhex(pt_hex)).hex()
            self.assertEqual(got, exp_hex)

    def test_missing_shared_lib_falls_back_cleanly(self) -> None:
        self.assertIsNone(load_tzk2_c_engine("/nonexistent/libtrsd_tzk2_missing.so"))
        small = load_gf16_fixtures()["small_cross_check"]
        seed_s = bytes.fromhex(small["seed_a_hex"])
        msg = b"t30-fallback-check"
        salt = bytes(range(16))
        pf_py = prove_trsd_v02_gf16_v2(
            small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
            profile="tzk2-fast", salt=salt, c_engine=None,
        )
        self.assertTrue(
            verify_trsd_v02_gf16_v2(
                small["n"], small["R"], small["m"], seed_s, small["y"], msg, pf_py, c_engine=None
            )
        )

    def test_static_constant_time_audit_passes(self) -> None:
        audit = static_constant_time_audit()
        self.assertTrue(audit["all_passed"], f"CT static audit failed: {audit['checks']}")

    @unittest.skipIf(shutil.which("gcc") is None, "gcc not available for optional C99 TZK2 engine")
    def test_c99_portable_and_aesni_bit_exact_and_tamper(self) -> None:
        engines = build_tzk2_c_engines(force=False)
        eng_port = engines["c99-portable"]
        self.assertIsNotNone(eng_port)
        assert eng_port is not None
        active_engines = [eng_port]
        if engines["c99-aesni-pclmul"] is not None:
            active_engines.append(engines["c99-aesni-pclmul"])  # type: ignore[arg-type]

        # 1. FIPS 197 KATs in all compiled C99 backends
        for eng in active_engines:
            for key_hex, pt_hex, exp_hex in FIPS197_KATS:
                got = eng.aes128_encrypt_block(bytes.fromhex(key_hex), bytes.fromhex(pt_hex)).hex()
                self.assertEqual(got, exp_hex, f"FIPS 197 KAT failed on {eng.backend_name}")

        # 2. 3-way bit-for-bit proof identity on small_cross_check (4, 4, 36)
        fixtures = load_gf16_fixtures()
        small = fixtures["small_cross_check"]
        cor = fixtures["corridor_n8"]
        seed_s = bytes.fromhex(small["seed_a_hex"])
        seed_c = bytes.fromhex(cor["seed_a_hex"])
        salt = bytes(range(16))
        msg = b"t30-bit-exact-test"

        pf_s_py = prove_trsd_v02_gf16_v2(
            small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
            profile="tzk2-fast", salt=salt,
        )
        for eng in active_engines:
            pf_s_c = prove_trsd_v02_gf16_v2(
                small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
                profile="tzk2-fast", salt=salt, c_engine=eng,
            )
            self.assertEqual(pf_s_py, pf_s_c, f"small proof mismatch on {eng.backend_name}")
            self.assertTrue(
                verify_trsd_v02_gf16_any(
                    small["n"], small["R"], small["m"], seed_s, small["y"], msg, pf_s_py, c_engine=eng
                )
            )

        # 3. Full corridor (8, 16, 360) across ALL 3 profiles in C99 (+ cross-backend bit-exactness)
        for prof_name, expected_len in (
            ("tzk2-fast", 4841),
            ("tzk2-small", 4361),
            ("tzk2-compact", 3849),
        ):
            proofs = []
            for eng in active_engines:
                pf = prove_trsd_v02_gf16_v2(
                    cor["n"], cor["R"], cor["m"], seed_c, cor["y"], cor["terms"], msg,
                    profile=prof_name, salt=salt, c_engine=eng,
                )
                self.assertEqual(len(pf), expected_len)
                self.assertTrue(
                    verify_trsd_v02_gf16_v2(
                        cor["n"], cor["R"], cor["m"], seed_c, cor["y"], msg, pf, c_engine=eng
                    )
                )
                proofs.append(pf)
            for pf in proofs[1:]:
                self.assertEqual(proofs[0], pf, f"port != aesni on {prof_name}")

        # 4. Tamper & invalid-witness rejection in C99 verifier
        eng_fast = active_engines[-1]
        pf_cor = eng_fast.prove(
            cor["n"], cor["R"], cor["m"], seed_c, cor["y"], cor["terms"], msg,
            profile="tzk2-fast", salt=salt,
        )
        self.assertFalse(
            eng_fast.verify(cor["n"], cor["R"], cor["m"], seed_c, cor["y"], b"wrong-msg", pf_cor)
        )
        mut = bytearray(pf_cor)
        mut[95] ^= 0x01
        self.assertFalse(
            eng_fast.verify(cor["n"], cor["R"], cor["m"], seed_c, cor["y"], msg, bytes(mut))
        )
        bad_terms = [[list(v) for v in triple] for triple in cor["terms"]]
        bad_terms[0][0][0] ^= 1
        bad_pf = eng_fast.prove(
            cor["n"], cor["R"], cor["m"], seed_c, cor["y"], bad_terms, msg,
            profile="tzk2-fast", salt=salt,
        )
        self.assertFalse(
            eng_fast.verify(cor["n"], cor["R"], cor["m"], seed_c, cor["y"], msg, bad_pf)
        )


if __name__ == "__main__":
    unittest.main()
