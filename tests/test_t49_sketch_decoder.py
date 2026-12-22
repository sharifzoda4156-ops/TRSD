import random
import unittest

from src import tensor_sketch_decoder as tsd


class SketchDecoderTests(unittest.TestCase):
    def test_decodes_rank_n(self):
        rng = random.Random(49)
        n, R, p = 5, 5, 251
        key = tsd.keygen(n, R, 2, p, rng)
        ok = 0
        for _ in range(6):
            _, _, _, e = tsd.random_rank_r(n, R, p, rng)
            ok += tsd.decode(key, tsd.syndrome(key["H"], e, p), rng) == e
        self.assertGreaterEqual(ok, 4)

    def test_rank_above_n_is_rejected(self):
        rng = random.Random(50)
        n, R, p = 5, 6, 251
        key = tsd.keygen(n, R, 2, p, rng)
        _, _, _, e = tsd.random_rank_r(n, R, p, rng)
        self.assertIsNone(tsd.decode(key, tsd.syndrome(key["H"], e, p), rng))

    def test_masked_structure_is_found_and_used(self):
        rng = random.Random(51)
        n, R, p = 5, 5, 251
        key = tsd.keygen(n, R, 2, p, rng)
        H_pub, _ = tsd.mask_public(key, rng)
        X = tsd.find_full_mode_sketch(n, H_pub, p)
        self.assertEqual(len(X), 2)
        C, targets = tsd.attacker_rows(n, H_pub, X, p)
        ok = 0
        for _ in range(4):
            _, _, _, e = tsd.random_rank_r(n, R, p, rng)
            s_pub = tsd.syndrome(H_pub, e, p)
            syn = tsd.matvec(C, s_pub, p) + s_pub
            ok += tsd.decode(key, syn, rng, sketch_basis=X, rows=targets + H_pub) == e
        self.assertGreaterEqual(ok, 3)

    def test_random_public_matrix_has_no_full_mode_sketch(self):
        rng = random.Random(52)
        n, p = 5, 251
        H = tsd.random_matrix(70, n ** 3, p, rng)
        self.assertEqual(tsd.find_full_mode_sketch(n, H, p), [])


if __name__ == "__main__":
    unittest.main()
