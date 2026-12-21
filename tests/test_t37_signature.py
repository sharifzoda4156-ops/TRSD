"""T32 high-level API checks on synthetic inputs."""

import json
import shutil
import unittest
from unittest.mock import patch

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines
from experiments.t34_vectors import VECTORS, inputs
from src import trsd_signature as api


class SignatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(VECTORS.read_text())
        args, terms, cls.pk = inputs()
        vectors = [bytes(a | (b << 4) for a, b in zip(v[::2], v[1::2]))
                   for triple in terms for v in triple]
        # Include a rejected zero vector to check resampling.
        with patch.object(api, "token_bytes", side_effect=[args[3], bytes(4), *vectors]):
            cls.generated, cls.sk = api.KeyGen("tzk2-fast")

    def test_keygen_and_errors(self):
        self.assertEqual(self.generated, self.pk)
        p = "tzk2-fast"
        self.assertIsNone(api.KeyGen("unknown"))
        self.assertIsNone(api.Sign(p, api.SecretKey(self.pk, ()), b""))
        bad = api.SecretKey(bytes(212), self.sk.terms)
        self.assertIsNone(api.Sign(p, bad, b""))
        with patch.object(api, "token_bytes", side_effect=OSError):
            self.assertIsNone(api.KeyGen(p))
            self.assertIsNone(api.Sign(p, self.sk, b""))
        with patch.object(api, "prove_trsd_v02_gf16_v2", side_effect=RuntimeError):
            self.assertIsNone(api.Sign(p, self.sk, b""))
        with patch.object(api, "prove_trsd_v02_gf16_v2", return_value=b"invalid"):
            self.assertIsNone(api.Sign(p, self.sk, b""))

    def test_format_rejections(self):
        proof = bytes.fromhex(self.data["vectors"][0]["proof"])
        for bad in (proof[:-1], proof + b"x", b"TZK1" + proof[4:], bytearray(proof)):
            self.assertFalse(api.Verify("tzk2-fast", self.pk, b"", bad))
        for p in ("unknown", "tzk2-small"):
            self.assertFalse(api.Verify(p, self.pk, b"\x00\xff", proof))

    @unittest.skipUnless(shutil.which("gcc"), "optional C99 engines need gcc")
    def test_sign_and_verify_vectors(self):
        engines = build_tzk2_c_engines()
        engine = engines["c99-aesni-pclmul"] or engines["c99-portable"]
        self.assertIsNotNone(engine)
        for row in self.data["vectors"]:
            p, msg = row["profile"], bytes.fromhex(row["message"])
            with self.subTest(profile=p):
                with patch.object(api, "token_bytes", return_value=bytes.fromhex(row["salt"])) as rng:
                    proof = api.Sign(p, self.sk, msg, engine=engine)
                    rng.assert_called_once_with(16)
                self.assertEqual(proof, bytes.fromhex(row["proof"]))
                self.assertTrue(api.Verify(p, self.pk, msg, proof, engine=engine))
                self.assertFalse(api.Verify(p, self.pk, msg + b"x", proof, engine=engine))
