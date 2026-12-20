"""Unit tests for experiments/t13_hybrid_support_minors.py."""

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t13_hybrid_support_minors import (
    best_hybrid_koszul_estimate,
    guess_rank1_terms_bits,
    koszul_spec,
    rank1_space_size,
    sm_linearization_degree,
    witness_dof,
)


class TestT13HybridSupportMinors(unittest.TestCase):
    def test_koszul_specs(self):
        s4 = koszul_spec(4)
        self.assertEqual((s4.p, s4.nrows, s4.ncols, s4.step, s4.r_kosz_max), (1, 16, 24, 3, 5))
        s5 = koszul_spec(5)
        self.assertEqual((s5.p, s5.nrows, s5.ncols, s5.step, s5.r_kosz_max), (2, 50, 50, 6, 8))
        s7 = koszul_spec(7)
        self.assertEqual((s7.p, s7.nrows, s7.ncols, s7.step, s7.r_kosz_max), (3, 245, 245, 20, 12))
        s8 = koszul_spec(8)
        self.assertEqual((s8.p, s8.nrows, s8.ncols, s8.step, s8.r_kosz_max), (3, 448, 560, 35, 12))

    def test_rank1_space_size_exact_small(self):
        # Для n=2, q=2: ненулевых векторов 3, делитель (2-1)^2 = 1 -> 3^3 = 27 (совпадает с T10!)
        self.assertEqual(rank1_space_size(2, 2), 27)
        # Для n=2, q=3: ненулевых векторов 8, делитель (3-1)^2 = 4 -> 512 / 4 = 128 (совпадает с T10!)
        self.assertEqual(rank1_space_size(2, 3), 128)

    def test_guess_rank1_monotonicity(self):
        self.assertEqual(guess_rank1_terms_bits(7, 251, 14, 0), 0.0)
        b1 = guess_rank1_terms_bits(7, 251, 14, 1)
        b2 = guess_rank1_terms_bits(7, 251, 14, 2)
        self.assertGreater(b1, 140.0)
        self.assertGreater(b2, 2.0 * b1 - 1.0)

    def test_sm_linearization_b1_example(self):
        # Маленькая MinRank задача: 16x24, r=15, K_eff=8 -> A_1 = 16*C(24,16), C_1 = C(24,15)*9
        # A_1 / C_1 = 16 * (9 / 16) / 9 = 1.0 -> линеаризуется ровно при b=1!
        res = sm_linearization_degree(16, 24, 8, 15, max_b=4)
        self.assertIsNotNone(res)
        b, C_b = res
        self.assertEqual(b, 1)
        self.assertEqual(C_b, math.comb(24, 15) * 9)

    def test_corridor_exceeds_128_bits_for_koszul_hybrid(self):
        # В рабочем коридоре n=7, R=14, m=273 гибридная оценка Koszul+SM превышает 128 бит
        # как над GF(16), так и над GF(251) (только по стоимости угадывания k=2 слагаемых).
        for q in (16, 251):
            res = best_hybrid_koszul_estimate(7, 14, 273, q)
            self.assertGreaterEqual(res.k_terms, 2)
            self.assertGreater(res.guess_k_bits, 140.0)
            self.assertGreater(res.total_bits, 200.0)

    def test_witness_dof_below_ambient_in_corridor(self):
        for n in (7, 8, 9, 10):
            R = 2 * n
            self.assertLess(witness_dof(n, R), n**3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
