"""Tests for the T53 toy cipher SAMODEL-128 and its reduced-round attack."""

import random
import unittest

from experiments import t53_samodel_attacks as attacks
from experiments import t53_samodel_design as design
from src import samodel
from src.samodel import Samodel, ctr_crypt, decrypt_message, encrypt_message

# Known-answer vectors produced by this implementation (T53, frozen).
KAT = [
    ("00" * 32, "00" * 16, "8b37ab5a623f80867e9d18bec782b0b2"),
    (bytes(range(32)).hex(), bytes(range(16)).hex(), "7f2f7c1944771f64c4a08c07fccdfc34"),
    ("ff" * 32, "ff" * 16, "54c78f5bf50c43d6a05586cf2f91f7f8"),
]


class SamodelTests(unittest.TestCase):
    def test_kat(self):
        for key, pt, ct in KAT:
            c = Samodel(bytes.fromhex(key))
            self.assertEqual(c.encrypt_block(bytes.fromhex(pt)).hex(), ct)
            self.assertEqual(c.decrypt_block(bytes.fromhex(ct)).hex(), pt)

    def test_roundtrip_all_round_counts(self):
        rng = random.Random(2026)
        for r in range(1, samodel.ROUNDS + 1):
            c = Samodel(rng.randbytes(32), r)
            p = rng.randbytes(16)
            self.assertEqual(c.decrypt_block(c.encrypt_block(p)), p)

    def test_sbox_properties(self):
        s = samodel.SBOX
        self.assertEqual(sorted(s), list(range(16)))
        self.assertEqual(design.ddt_max(s), 4)
        self.assertEqual(design.lat_max(s), 8)
        self.assertEqual(design.degree(s), 3)
        self.assertFalse(any(s[x] == x for x in range(16)))

    def test_bitsliced_sbox_matches_table(self):
        rng = random.Random(1)
        a, b, c, d = (rng.getrandbits(32) for _ in range(4))
        out = samodel._sub(a, b, c, d)
        for j in range(32):
            x = sum(((w >> j) & 1) << i for i, w in enumerate((a, b, c, d)))
            y = sum(((w >> j) & 1) << i for i, w in enumerate(out))
            self.assertEqual(y, samodel.SBOX[x])

    def test_design_search_reproduces_constants(self):
        _, s = design.search_sbox()
        self.assertEqual(tuple(s), samodel.SBOX)
        rot, fwd, bwd = design.search_rotations()
        self.assertEqual(rot, samodel.ROTATIONS)
        self.assertEqual((fwd, bwd), (3, 4))

    def test_ctr_and_messages(self):
        key = bytes(range(32))
        nonce = bytes(12)
        msg = "Привет, Самодел!".encode("utf-8") * 3
        ct = ctr_crypt(key, nonce, msg)
        self.assertNotEqual(ct, msg)
        self.assertEqual(ctr_crypt(key, nonce, ct), msg)
        self.assertEqual(decrypt_message(key, encrypt_message(key, msg)), msg)

    def test_bad_sizes(self):
        with self.assertRaises(ValueError):
            Samodel(bytes(16))
        with self.assertRaises(ValueError):
            Samodel(bytes(32)).encrypt_block(bytes(15))

    def test_schedule_inversion(self):
        key = bytes(range(32))
        c = Samodel(key, 4)
        self.assertEqual(attacks.invert_schedule(c.round_keys[3], c.round_keys[4], 4), key)

    def test_four_round_key_recovery(self):
        rng = random.Random(2026)
        key = rng.randbytes(32)
        res = attacks.attack_4_rounds(Samodel(key, 4), rng)
        self.assertEqual(res["key"], key)


if __name__ == "__main__":
    unittest.main()
