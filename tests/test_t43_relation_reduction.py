"""
Unit tests for T43: Witness Padding / Equivalence Lemma (R_{<=R} -> R_{nz})
closing Obligation 1 of T33 QROM EUF-CMA.
"""

from __future__ import annotations

import random
import shutil
import unittest

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines
from experiments.t43_relation_reduction import pad_witness_to_nonzero
from src import trsd_signature as sig_api
from src.trsd_v02 import expand_v02, measure_from_seed_v02


class T43RelationReductionTests(unittest.TestCase):
    def _rand_nonzero_vec(self, rng: random.Random, n: int = 8) -> tuple[int, ...]:
        while True:
            v = tuple(rng.randrange(16) for _ in range(n))
            if any(v):
                return v

    def test_all_degenerate_counts_1_to_15_preserve_tensor_and_yield_48_nonzero(self) -> None:
        rng = random.Random(2026)
        n, R = 8, 16
        zero_vec = (0,) * n

        # Test every count z in 0..15 of degenerate triples (and varied zero-vector positions)
        for z in range(R):
            terms = [
                (
                    self._rand_nonzero_vec(rng, n),
                    self._rand_nonzero_vec(rng, n),
                    self._rand_nonzero_vec(rng, n),
                )
                for _ in range(R)
            ]
            # Zero out z triples in different ways: u=0, v=0, w=0, or all three zero
            deg_indices = rng.sample(range(R), z)
            for pos, idx in enumerate(deg_indices):
                u, v, w = terms[idx]
                mode = pos % 4
                if mode == 0:
                    terms[idx] = (zero_vec, v, w)
                elif mode == 1:
                    terms[idx] = (u, zero_vec, w)
                elif mode == 2:
                    terms[idx] = (u, v, zero_vec)
                else:
                    terms[idx] = (zero_vec, zero_vec, zero_vec)

            t_orig = expand_v02(n, 16, terms)
            padded = pad_witness_to_nonzero(terms, n=n, R=R)

            self.assertTrue(sig_api._valid_terms(padded), f"failed 48-nonzero check for z={z}")
            self.assertEqual(expand_v02(n, 16, padded), t_orig, f"tensor mismatch for z={z}")

    def test_all_degenerate_witness_raises(self) -> None:
        zero_triple = ((0,) * 8, (0,) * 8, (0,) * 8)
        with self.assertRaises(ValueError):
            pad_witness_to_nonzero([zero_triple] * 16, n=8, R=16)

    def test_padded_witness_works_as_valid_trsd_sig_v1_secret_key(self) -> None:
        rng = random.Random(2026043)
        seed_a = bytes(rng.randrange(256) for _ in range(32))
        n, R, m = 8, 16, 360
        zero_vec = (0,) * n

        # Construct a heavily degenerate witness with 11 degenerate triples (odd count)
        terms = [
            (
                self._rand_nonzero_vec(rng, n),
                self._rand_nonzero_vec(rng, n),
                self._rand_nonzero_vec(rng, n),
            )
            for _ in range(R)
        ]
        for idx in range(11):
            terms[idx] = (zero_vec, terms[idx][1], terms[idx][2])

        t_orig = expand_v02(n, 16, terms)
        y = measure_from_seed_v02(n, 16, m, seed_a, t_orig)
        self.assertTrue(any(y), "syndrome y must be nonzero")

        padded = pad_witness_to_nonzero(terms, n=n, R=R)
        pk = seed_a + bytes(a | (b << 4) for a, b in zip(y[::2], y[1::2]))
        sk = sig_api.SecretKey(pk, padded, w_packed=sig_api._pack_terms(padded))

        # Verify padded witness produces identical pk and signs/verifies under TRSD-SIG-v1
        self.assertEqual(sig_api._public(seed_a, padded), pk)
        if shutil.which("gcc"):
            engs = build_tzk2_c_engines(force=False)
            eng = engs["c99-aesni-pclmul"] or engs["c99-portable"]
            self.assertIsNotNone(eng)
            sig = sig_api.Sign("tzk2-fast", sk, b"t43-padded-witness-test", engine=eng)
            self.assertIsNotNone(sig)
            self.assertTrue(sig_api.Verify("tzk2-fast", pk, b"t43-padded-witness-test", sig, engine=eng))


if __name__ == "__main__":
    unittest.main()
