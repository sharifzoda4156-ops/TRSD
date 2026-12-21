"""Tests for T29: TZK2 Interleaved One-Tree BAVC, strict QROM >= 128b, and TZK1 compatibility."""

from __future__ import annotations

import unittest

from experiments.t29_tzk2_one_tree_bavc import (
    check_t26_backward_compat,
    load_gf16_fixtures,
)
from src.trsd_zk_v2 import (
    TZK2_PROFILE_COMPACT,
    TZK2_PROFILE_FAST,
    TZK2_PROFILE_SMALL,
    bavc_leaf_pos,
    bavc_pos_to_rep_leaf,
    parse_proof_v2,
    prove_trsd_v02_gf16_v2,
    verify_trsd_v02_gf16_any,
    verify_trsd_v02_gf16_v2,
)


class T29TZK2OneTreeBAVCTests(unittest.TestCase):
    def test_soundness_strict_rom_and_qrom_ge_128_all_profiles(self) -> None:
        expected_sizes = {
            "tzk2-fast": 4841,
            "tzk2-small": 4361,
            "tzk2-compact": 3849,
        }
        for prof in (TZK2_PROFILE_FAST, TZK2_PROFILE_SMALL, TZK2_PROFILE_COMPACT):
            sb = prof.soundness_bits()
            self.assertGreaterEqual(sb["round1_gamma_bits"], 128.0)
            self.assertGreaterEqual(sb["round2_delta_rom_bits"], 130.0)
            self.assertGreaterEqual(sb["round2_delta_qrom_bits"], 128.0)
            self.assertGreaterEqual(sb["min_rom_bits"], 128.0)
            self.assertGreaterEqual(sb["min_qrom_bits"], 128.0)
            self.assertEqual(prof.proof_size_bytes(8, 16), expected_sizes[prof.name])

    def test_interleaved_bavc_bijection(self) -> None:
        for prof in (TZK2_PROFILE_FAST, TZK2_PROFILE_SMALL):
            seen = set()
            for i, d in enumerate(prof.depths):
                for j in range(1 << d):
                    pos = bavc_leaf_pos(prof, i, j)
                    self.assertNotIn(pos, seen)
                    seen.add(pos)
                    self.assertEqual(bavc_pos_to_rep_leaf(prof, pos), (i, j))
            self.assertEqual(len(seen), prof.total_leaves)
        # Spot-check compact bijection endpoints and midpoint
        for i in range(TZK2_PROFILE_COMPACT.tau):
            for j in (0, 1, 32767, 32768, 65535):
                pos = bavc_leaf_pos(TZK2_PROFILE_COMPACT, i, j)
                self.assertEqual(bavc_pos_to_rep_leaf(TZK2_PROFILE_COMPACT, pos), (i, j))

    def test_corridor_tzk2_fast_and_small_roundtrip_and_tamper(self) -> None:
        cor = load_gf16_fixtures()["corridor_n8"]
        seed_a = bytes.fromhex(cor["seed_a_hex"])
        msg = b"t29-corridor-test"
        salt = bytes(range(16))

        for prof_name, expected_len in (("tzk2-fast", 4841), ("tzk2-small", 4361)):
            proof = prove_trsd_v02_gf16_v2(
                cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
                profile=prof_name, salt=salt,
            )
            self.assertEqual(len(proof), expected_len)
            self.assertTrue(
                verify_trsd_v02_gf16_v2(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, proof)
            )
            self.assertTrue(
                verify_trsd_v02_gf16_any(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, proof)
            )
            # Deterministic for fixed salt
            proof2 = prove_trsd_v02_gf16_v2(
                cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
                profile=prof_name, salt=salt,
            )
            self.assertEqual(proof, proof2)

            # Tamper checks: wrong message, wrong y, bit flip in header/d/corrs/bavc/hid_com
            self.assertFalse(
                verify_trsd_v02_gf16_v2(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], b"other", proof)
            )
            bad_y = list(cor["y"])
            bad_y[0] ^= 1
            self.assertFalse(
                verify_trsd_v02_gf16_v2(cor["n"], cor["R"], cor["m"], seed_a, bad_y, msg, proof)
            )
            parsed = parse_proof_v2(proof, cor["n"], cor["R"])
            offsets = [
                10,                                              # header (salt)
                int(parsed["header_bytes"]) + 5,                 # d_bytes
                int(parsed["header_bytes"]) + int(parsed["wit_bytes"]) + 7,  # corrs
                len(proof) - int(parsed["hid_coms_len"]) - 20,   # bavc_nodes
                len(proof) - 5,                                  # hid_coms
            ]
            for off in offsets:
                mut = bytearray(proof)
                mut[off] ^= 0x01
                self.assertFalse(
                    verify_trsd_v02_gf16_v2(
                        cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, bytes(mut)
                    )
                )

    def test_invalid_witness_and_nonzero_padding_rejected(self) -> None:
        small = load_gf16_fixtures()["small_cross_check"]
        seed_a = bytes.fromhex(small["seed_a_hex"])
        msg = b"t29-small-test"
        salt = b"\x5a" * 16

        # Invalid witness must be rejected by verifier
        bad_terms = [
            [list(v) for v in triple] for triple in small["terms"]
        ]
        bad_terms[0][0][0] ^= 1
        bad_proof = prove_trsd_v02_gf16_v2(
            small["n"], small["R"], small["m"], seed_a, small["y"], bad_terms, msg,
            profile="tzk2-fast", salt=salt,
        )
        self.assertFalse(
            verify_trsd_v02_gf16_v2(
                small["n"], small["R"], small["m"], seed_a, small["y"], msg, bad_proof
            )
        )

        # Valid proof with tampered padding byte (if unused slot exists) must fail
        good_proof = prove_trsd_v02_gf16_v2(
            small["n"], small["R"], small["m"], seed_a, small["y"], small["terms"], msg,
            profile="tzk2-fast", salt=salt,
        )
        self.assertTrue(
            verify_trsd_v02_gf16_v2(
                small["n"], small["R"], small["m"], seed_a, small["y"], msg, good_proof
            )
        )
        parsed = parse_proof_v2(good_proof, small["n"], small["R"])
        bavc_end = len(good_proof) - int(parsed["hid_coms_len"])
        if good_proof[bavc_end - 1] == 0:
            mut = bytearray(good_proof)
            mut[bavc_end - 1] = 1
            self.assertFalse(
                verify_trsd_v02_gf16_v2(
                    small["n"], small["R"], small["m"], seed_a, small["y"], msg, bytes(mut)
                )
            )

    def test_backward_compatibility_with_t26_tzk1_challenges(self) -> None:
        compat = check_t26_backward_compat()
        self.assertEqual(compat["total_challenges"], 9)
        self.assertEqual(compat["tzk1_checked"], 7)
        self.assertEqual(compat["tzk1_ok"], 7)


if __name__ == "__main__":
    unittest.main()
