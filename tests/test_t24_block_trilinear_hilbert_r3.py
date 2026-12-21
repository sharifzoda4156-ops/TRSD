"""
Unit tests for T24 (block-trilinear Hilbert analysis for R >= 3, d >= 6).
"""

from __future__ import annotations

import os
import unittest

from experiments.t17_structural_algebraic_analysis import make_ablation_models
from experiments.t21_block_trilinear_hilbert import (
    block_monomial_count_111,
    block_monomial_count_112,
    block_monomial_count_211,
)
from experiments.t24_block_trilinear_hilbert_r3 import (
    block_trilinear_columns,
    first_block_trilinear_semiregular_deg,
    format_report,
    koszul_expected_rows,
    measure_deg6_222_syzygies,
    r3_boundary_deg6_syzygies,
    run_singular_hilb,
)


class T24BlockTrilinearHilbertR3Tests(unittest.TestCase):
    def test_factored_column_formula_matches_t21_and_deg6(self) -> None:
        for n in (3, 4, 8):
            for R in (2, 3, 16):
                self.assertEqual(block_trilinear_columns(n, R, 1, 1, 1), block_monomial_count_111(n, R))
                self.assertEqual(block_trilinear_columns(n, R, 2, 1, 1), block_monomial_count_211(n, R))
                self.assertEqual(block_trilinear_columns(n, R, 1, 1, 2), block_monomial_count_112(n, R))
        # Exact degree-6 (2,2,2) checks verified against sparse Macaulay matrices
        self.assertEqual(block_trilinear_columns(3, 3, 2, 2, 2), 8280)
        self.assertEqual(block_trilinear_columns(3, 4, 2, 2, 2), 28836)

    def test_preprint_theorem2_literal_formula_matches_block_trilinear_columns(self) -> None:
        """T39: Literal evaluation of Theorem 2 / Eq. (7) in the EN/RU preprints."""
        import math

        def f_d(s: int, R: int, k: int, d: int) -> int:
            acc = 0
            for j in range(k + 1):
                top = s + (R - k + j) * d - 1
                ways = math.comb(top, s) if top >= s else 0
                acc += ((-1) ** (k - j)) * math.comb(k, j) * ways
            return acc

        def c_blktri_preprint(n: int, R: int, a: int, b: int, c: int) -> int:
            return sum(
                ((-1) ** (k - 1))
                * math.comb(R, k)
                * f_d(a, R, k, n - 1)
                * f_d(b, R, k, n - 1)
                * f_d(c, R, k, n)
                for k in range(1, min(R, a, b, c) + 1)
            )

        # Anchor values stated explicitly in Theorem 2 / Eq. (7)
        self.assertEqual(c_blktri_preprint(3, 3, 1, 1, 1), 36)
        self.assertEqual(c_blktri_preprint(3, 3, 2, 2, 2), 8280)
        self.assertEqual(c_blktri_preprint(3, 4, 2, 2, 2), 28836)

        for n in (2, 3, 4, 8):
            for R in (1, 2, 3, 4, 16):
                for a, b, c in ((1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 2, 2), (3, 2, 1)):
                    self.assertEqual(
                        c_blktri_preprint(n, R, a, b, c),
                        block_trilinear_columns(n, R, a, b, c),
                    )

    def test_r3_deg6_cross_block_syzygy_theorem(self) -> None:
        # At boundary m = D_3 = 12 for n=3, R=3: M4_TRSD has exactly 18 non-trivial syzygies; M3 has 0.
        self.assertEqual(r3_boundary_deg6_syzygies(3), 18)
        at_bnd = measure_deg6_222_syzygies(3, 3, 12, q=32003, seed=2026)
        self.assertEqual(at_bnd["M4_TRSD"]["nontriv_syz"], 18)
        self.assertEqual(at_bnd["M3_blkTri"]["nontriv_syz"], 0)

        # Strictly below boundary (m = 10 < D_3): both M4_TRSD and M3_blkTri have 0 non-trivial syzygies.
        below = measure_deg6_222_syzygies(3, 3, 10, q=32003, seed=2026)
        self.assertEqual(below["M4_TRSD"]["nontriv_syz"], 0)
        self.assertEqual(below["M3_blkTri"]["nontriv_syz"], 0)
        self.assertEqual(below["M4_TRSD"]["rank"], below["M3_blkTri"]["rank"])

    def test_corridor_no_block_trilinear_semiregular_drop_up_to_d24(self) -> None:
        # Small overdetermined cases do drop (e.g. n=3, R=2, m=12 drops at d=8)
        d32 = first_block_trilinear_semiregular_deg(3, 2, 12, max_d=12)
        self.assertIsNotNone(d32)
        self.assertEqual(d32[0], 8)
        # v0.2 corridor points have no drop for d <= 24 and row/col ratio < 0.12 at d=21
        for n, R, m in [(8, 16, 360), (8, 16, 392), (9, 18, 459)]:
            self.assertIsNone(first_block_trilinear_semiregular_deg(n, R, m, max_d=24))
        ratio_21 = koszul_expected_rows(8, 16, 360, 7, 7, 7) / block_trilinear_columns(8, 16, 7, 7, 7)
        self.assertLess(ratio_21, 0.12)

    def test_report_renders_fast(self) -> None:
        txt = format_report(include_r4=False, singular_bin=None)
        self.assertIn("T24: Block-Trilinear Hilbert Analysis", txt)
        self.assertIn("8280", txt)

    def test_singular_complete_intersection_below_codim(self) -> None:
        singular_bin = os.environ.get("SINGULAR")
        if not singular_bin:
            self.skipTest("SINGULAR not set")
        # For n=3, R=2, codim of u=0 is R*(n-1)=4, so m=3 and m=4 have hilb1 = (1 - t^3)^m
        for n, R, m, expected in [
            (2, 2, 2, [1, 0, 0, -2, 0, 0, 1, 0]),
            (2, 3, 2, [1, 0, 0, -2, 0, 0, 1, 0]),
            (3, 2, 3, [1, 0, 0, -3, 0, 0, 3, 0, 0, -1, 0]),
        ]:
            models = make_ablation_models(n, R, m, q=32003, seed=2026)
            for label in ("M4_TRSD", "M3_blkTri"):
                names, polys, _ = models[label]
                sh = run_singular_hilb(singular_bin, names, polys)
                self.assertEqual(sh["hilb1"], expected)


if __name__ == "__main__":
    unittest.main()
