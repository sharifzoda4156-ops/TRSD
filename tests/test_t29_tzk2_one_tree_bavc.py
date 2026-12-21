"""Tests for T29: TZK2 Interleaved One-Tree BAVC, strict QROM >= 128b, and TZK1 compatibility."""

from __future__ import annotations

import os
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
        fixtures = load_gf16_fixtures()
        cor = fixtures["corridor_n8"]
        small = fixtures["small_cross_check"]
        seed_a = bytes.fromhex(cor["seed_a_hex"])
        msg = b"t29-corridor-test"
        salt = bytes(range(16))

        if os.getenv("TRSD_SLOW_PYTHON") == "1":
            # Full corridor (8, 16, 360) end-to-end roundtrip on tzk2-fast (4,841 B) in pure Python stdlib
            proof = prove_trsd_v02_gf16_v2(
                cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
                profile="tzk2-fast", salt=salt,
            )
            self.assertEqual(len(proof), 4841)
            self.assertTrue(
                verify_trsd_v02_gf16_v2(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, proof)
            )
            # Fast header tamper check on corridor proof (wrong ctr fails grinding immediately)
            bad_ctr = bytearray(proof)
            bad_ctr[24] ^= 0x01
            self.assertFalse(
                verify_trsd_v02_gf16_any(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, bytes(bad_ctr))
            )

        # Determinism + full multi-section tamper checks on small_cross_check (fast in pure Python)
        seed_s = bytes.fromhex(small["seed_a_hex"])
        proof_s = prove_trsd_v02_gf16_v2(
            small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
            profile="tzk2-fast", salt=salt,
        )
        self.assertTrue(
            verify_trsd_v02_gf16_any(small["n"], small["R"], small["m"], seed_s, small["y"], msg, proof_s)
        )
        proof_s2 = prove_trsd_v02_gf16_v2(
            small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
            profile="tzk2-fast", salt=salt,
        )
        self.assertEqual(proof_s, proof_s2)

        self.assertFalse(
            verify_trsd_v02_gf16_v2(small["n"], small["R"], small["m"], seed_s, small["y"], b"other", proof_s)
        )
        bad_y = list(small["y"])
        bad_y[0] ^= 1
        self.assertFalse(
            verify_trsd_v02_gf16_v2(small["n"], small["R"], small["m"], seed_s, bad_y, msg, proof_s)
        )
        parsed = parse_proof_v2(proof_s, small["n"], small["R"])
        offsets = [
            10,                                                          # header (salt)
            int(parsed["header_bytes"]) + 5,                             # d_bytes
            int(parsed["header_bytes"]) + int(parsed["wit_bytes"]) + 7,  # corrs
            len(proof_s) - int(parsed["hid_coms_len"]) - 20,             # bavc_nodes
            len(proof_s) - 5,                                            # hid_coms
        ]
        for off in offsets:
            mut = bytearray(proof_s)
            mut[off] ^= 0x01
            self.assertFalse(
                verify_trsd_v02_gf16_v2(
                    small["n"], small["R"], small["m"], seed_s, small["y"], msg, bytes(mut)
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
