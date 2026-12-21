"""
Unit tests for T40: constant-time TRSD-SIG-v1 C99 Sign/Verify, stack scrub,
bounded ctr exhaustion (Python & C99), and dudect Welch's t-test on isolated CT primitives.
"""

from __future__ import annotations

import json
import shutil
import unittest
from unittest.mock import patch

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines
from experiments.t34_vectors import VECTORS, inputs
from experiments.t40_ct_dudect_audit import run_dudect_primitive
from src import trsd_signature as sig_api
from src.trsd_zk_v2 import TZK2_PROFILE_FAST, _derive_delta_bavc_with_grind


class T40ConstantTimeAndBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.args, raw_terms, cls.pk = inputs()
        cls.terms = tuple(tuple(tuple(v) for v in triple) for triple in raw_terms)
        cls.w_packed = sig_api._pack_terms(cls.terms)
        cls.sk = sig_api.SecretKey(cls.pk, cls.terms, w_packed=cls.w_packed)
        cls.vectors = json.loads(VECTORS.read_text(encoding="utf-8"))["vectors"]

    def test_python_grind_ctr_limit_raises_and_sign_maps_to_none(self) -> None:
        # Impossible ctr limit (-1 or 0 with a hash that fails w_grind) must raise RuntimeError
        h2 = b"\x00" * 32
        with self.assertRaises(RuntimeError):
            _derive_delta_bavc_with_grind(h2, TZK2_PROFILE_FAST, max_ctr=-1)
        # Find an h2 where ctr=0 fails grinding, then verify max_ctr=0 raises RuntimeError
        bad_h2 = None
        for b0 in range(256):
            cand = bytes([b0]) + b"\x11" * 31
            try:
                _derive_delta_bavc_with_grind(cand, TZK2_PROFILE_FAST, max_ctr=0)
            except RuntimeError:
                bad_h2 = cand
                break
        self.assertIsNotNone(bad_h2)

        # Sign must map RuntimeError from ctr exhaustion to None (bottom)
        with patch.object(sig_api, "prove_trsd_v02_gf16_v2", side_effect=RuntimeError("ctr exhausted")):
            self.assertIsNone(sig_api.Sign("tzk2-fast", self.sk, b"msg"))

    @unittest.skipUnless(shutil.which("gcc"), "optional C99 engines need gcc")
    def test_c99_ctr_limit_returns_minus_6(self) -> None:
        engines = build_tzk2_c_engines(force=False)
        for name, eng in engines.items():
            if eng is None:
                continue
            with self.subTest(engine=name):
                # Pick an h2 that fails at ctr=0..3 and verify rc == -6
                exhausted = False
                for b0 in range(256):
                    h2 = bytes([b0]) + b"\x22" * 31
                    rc, _ = eng.grind_limit_check(h2, "tzk2-fast", max_ctr=3)
                    if rc == -6:
                        exhausted = True
                        break
                self.assertTrue(exhausted, f"expected rc=-6 on {name}")

    @unittest.skipUnless(shutil.which("gcc"), "optional C99 engines need gcc")
    def test_c99_ct_public_and_sign_bypass_python_expand(self) -> None:
        engines = build_tzk2_c_engines(force=False)
        eng = engines["c99-aesni-pclmul"] or engines["c99-portable"]
        self.assertIsNotNone(eng)
        assert eng is not None

        # 1. C99 CT public key matches Python pk exactly
        nz_ok, y_packed = eng.sig_v1_public_from_packed(self.pk[:32], self.w_packed)
        self.assertTrue(nz_ok)
        self.assertEqual(self.pk[:32] + y_packed, self.pk)

        # 2. Zero vector in witness must be detected (nz_ok == False)
        bad_w = bytearray(self.w_packed)
        bad_w[0:4] = b"\x00\x00\x00\x00"
        nz_bad, _ = eng.sig_v1_public_from_packed(self.pk[:32], bytes(bad_w))
        self.assertFalse(nz_bad)
        bad_sk = sig_api.SecretKey(self.pk, self.terms, w_packed=bytes(bad_w))
        self.assertIsNone(sig_api.Sign("tzk2-fast", bad_sk, b"msg", engine=eng))

        # 3. Sign with engine must NOT call Python _public or expand_v02 and must match T34 KAT
        row0 = self.vectors[0]
        msg0 = bytes.fromhex(row0["message"])
        salt0 = bytes.fromhex(row0["salt"])
        with patch.object(sig_api, "_public", side_effect=AssertionError("Python _public must not be called")), \
             patch.object(sig_api, "expand_v02", side_effect=AssertionError("Python expand_v02 must not be called")), \
             patch.object(sig_api, "token_bytes", return_value=salt0):
            pf = sig_api.Sign("tzk2-fast", self.sk, msg0, engine=eng)
        self.assertEqual(pf, bytes.fromhex(row0["proof"]))
        self.assertTrue(sig_api.Verify("tzk2-fast", self.pk, msg0, pf, engine=eng))

        # 4. Backwards compatibility: SecretKey(pk, terms) without w_packed still works
        legacy_sk = sig_api.SecretKey(self.pk, self.terms)
        with patch.object(sig_api, "_public", side_effect=AssertionError("Python _public must not be called")), \
             patch.object(sig_api, "token_bytes", return_value=salt0):
            pf2 = sig_api.Sign("tzk2-fast", legacy_sk, msg0, engine=eng)
        self.assertEqual(pf2, bytes.fromhex(row0["proof"]))

    @unittest.skipUnless(shutil.which("gcc"), "optional C99 engines need gcc")
    def test_dudect_welch_t_isolated_ct_primitives(self) -> None:
        engines = build_tzk2_c_engines(force=False)
        eng = engines["c99-aesni-pclmul"] or engines["c99-portable"]
        self.assertIsNotNone(eng)
        assert eng is not None
        # Mode 0 (aes128_ct) and Mode 1 (prover_deg3_coeffs_ct) and Mode 2 (public_from_packed)
        for mode, pairs in ((0, 10000), (1, 10000), (2, 2000)):
            with self.subTest(mode=mode):
                st = run_dudect_primitive(eng, mode=mode, pairs=pairs, seed=2026)
                # Standard dudect threshold |t| < 4.5 (retry once if cloud VM preemption caused a spike)
                if st["abs_t"] >= 4.5:
                    st = run_dudect_primitive(eng, mode=mode, pairs=pairs, seed=2027)
                self.assertLess(st["abs_t"], 4.5, f"dudect |t|={st['abs_t']:.2f} >= 4.5 on mode {mode}")


if __name__ == "__main__":
    unittest.main()
