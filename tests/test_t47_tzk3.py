"""T47: TZK3 (TZK2 + VOLE consistency check + PRF root seed) known answers and checks."""

import json
import random
import shutil
import unittest

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines
from experiments.t34_vectors import inputs
from experiments.t47_vectors import CASES, SK_PRF, VECTORS
from src import trsd_signature_v2 as S2
from src.trsd_signature_v2 import bound_v2
from src.trsd_zk_v2 import verify_trsd_v02_gf16_v2
from src.trsd_zk_v3 import (
    TZK3_PROFILE_FAST,
    VoleCheckHash,
    prove_trsd_v02_gf16_v3,
    tzk3_lengths,
    tzk3_proof_size,
    verify_trsd_v02_gf16_v3,
)


def _engines():
    if not shutil.which("gcc"):
        return {}
    return {k: v for k, v in build_tzk2_c_engines().items() if v is not None}


class T47Vectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(VECTORS.read_text(encoding="utf-8"))
        cls.args, cls.terms, cls.pk = inputs()

    def test_format_and_sizes(self):
        self.assertEqual(self.data["format"], "TRSD-SIG-v2/TZK3")
        self.assertEqual(self.data["pk"], self.pk.hex())
        self.assertEqual(self.data["sk_prf"], SK_PRF.hex())
        for i, (name, pid, size, msg) in enumerate(CASES):
            row = self.data["vectors"][i]
            proof = bytes.fromhex(row["proof"])
            self.assertEqual(len(proof), size)
            self.assertEqual(size, tzk3_proof_size(S2_PROFILE(name), 8, 16))
            self.assertEqual(proof[:21], b"TZK3" + bytes([pid]) + bytes.fromhex(row["salt"]))
            self.assertEqual(row["bound"], bound_v2(pid, self.pk, msg).hex())

    def test_python_verifies_and_rejects(self):
        row = self.data["vectors"][0]
        bound, proof = bytes.fromhex(row["bound"]), bytes.fromhex(row["proof"])
        self.assertTrue(verify_trsd_v02_gf16_v3(*self.args, bound, proof))
        self.assertFalse(verify_trsd_v02_gf16_v3(*self.args, bound + b"\x00", proof))
        # TZK3 proofs never pass the TZK2 verifier and vice versa.
        self.assertFalse(verify_trsd_v02_gf16_v2(*self.args, bound, proof))
        for index in (90, 106, 120, len(proof) - 1):  # u_tilde, d and commitments
            bad = bytearray(proof)
            bad[index] ^= 1
            self.assertFalse(verify_trsd_v02_gf16_v3(*self.args, bound, bytes(bad)))

    def test_python_prover_reproduces_fast_vector(self):
        row = self.data["vectors"][0]
        proof = prove_trsd_v02_gf16_v3(
            *self.args, self.terms, bytes.fromhex(row["bound"]), SK_PRF,
            profile=row["profile"], salt=bytes.fromhex(row["salt"]),
        )
        self.assertEqual(proof.hex(), row["proof"])

    @unittest.skipUnless(shutil.which("gcc"), "optional C99 engines need gcc")
    def test_c99_engines_match(self):
        engines = _engines()
        self.assertIn("c99-portable", engines)
        for name, engine in engines.items():
            for row in self.data["vectors"]:
                with self.subTest(engine=name, profile=row["profile"]):
                    bound = bytes.fromhex(row["bound"])
                    proof = prove_trsd_v02_gf16_v3(
                        *self.args, self.terms, bound, SK_PRF, profile=row["profile"],
                        salt=bytes.fromhex(row["salt"]), c_engine=engine,
                    )
                    self.assertEqual(proof.hex(), row["proof"])
                    self.assertTrue(verify_trsd_v02_gf16_v3(*self.args, bound, proof, c_engine=engine))
                    self.assertFalse(verify_trsd_v02_gf16_v3(
                        *self.args, bound + b"\x00", proof, c_engine=engine))
                    self.assertFalse(engine.verify(*self.args, bound, proof))

    @unittest.skipUnless(shutil.which("gcc"), "signing round trip uses the C99 engine")
    def test_signature_v2_round_trip(self):
        engine = _engines()["c99-portable"]
        pk, sk = S2.KeyGen("tzk3-fast")
        sig = S2.Sign("tzk3-fast", sk, b"T47", engine=engine)
        self.assertIsNotNone(sig)
        self.assertTrue(S2.Verify("tzk3-fast", pk, b"T47", sig, engine=engine))
        self.assertFalse(S2.Verify("tzk3-fast", pk, b"T48", sig, engine=engine))
        self.assertFalse(S2.Verify("tzk3-small", pk, b"T47", sig, engine=engine))


def S2_PROFILE(name):
    from src.trsd_zk_v3 import TZK3_PROFILES_BY_NAME

    return TZK3_PROFILES_BY_NAME[name]


class T47ConsistencyCheck(unittest.TestCase):
    """The check detects an inconsistent tree unless that tree's Delta block is guessed."""

    @classmethod
    def setUpClass(cls):
        cls.args, cls.terms, cls.pk = inputs()

    def test_hash_is_linear_with_identity_block(self):
        rng = random.Random(47)
        _, _, tape_bytes, main_bits = tzk3_lengths(8, 16)
        h = VoleCheckHash(bytes(32), main_bits)
        for _ in range(20):
            a, b = rng.getrandbits(8 * tape_bytes), rng.getrandbits(8 * tape_bytes)
            self.assertEqual(h(a ^ b), h(a) ^ h(b))
        self.assertEqual(h(1 << (main_bits + 5)), 1 << 5)

    def test_inconsistent_tree_passes_only_on_guessed_block(self):
        # Tree 8 (depth 10, Delta bits 88..97). The error touches only the hiding block r,
        # so the degree-3 check is unaffected and any rejection comes from the VOLE check.
        _, _, _, main_bits = tzk3_lengths(8, 16)
        err = 0xA5 << main_bits
        block = ((1 << 10) - 1) << 88
        bound = b"T47 inconsistent VOLE"
        common = dict(profile="tzk3-fast", salt=bytes(range(16)), _corr_error=(8, err))
        guessed = prove_trsd_v02_gf16_v3(
            *self.args, self.terms, bound, SK_PRF, _accept_delta=lambda d: d & block == 0, **common
        )
        self.assertTrue(verify_trsd_v02_gf16_v3(*self.args, bound, guessed))
        missed = prove_trsd_v02_gf16_v3(
            *self.args, self.terms, bound, SK_PRF, _accept_delta=lambda d: d & block != 0, **common
        )
        self.assertFalse(verify_trsd_v02_gf16_v3(*self.args, bound, missed))
        self.assertEqual(TZK3_PROFILE_FAST.depths[8], 10)


if __name__ == "__main__":
    unittest.main()
