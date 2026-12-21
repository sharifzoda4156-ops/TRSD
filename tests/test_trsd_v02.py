import json
import unittest

from experiments.example_v02 import benchmark_corridor, build_public_fixture_record, deterministic_seed_a
from src.trsd import expand as expand_v01, measure as measure_v01
from src.trsd_v02 import (
    GF16_INV,
    GF16_MUL,
    check_corridor_v02,
    decode_trs2,
    encode_trs2,
    expand_matrix_a_v02,
    expand_v02,
    field_add,
    field_inv,
    field_mul,
    matches_v02,
    measure_from_seed_v02,
    measure_v02,
    sample_instance_v02,
    verify_trs2,
)


class GF16FieldAxiomsTests(unittest.TestCase):
    def test_gf16_field_laws(self):
        # Commutativity, identity, inverse, distributivity over all 16 elements
        for a in range(16):
            self.assertEqual(field_add(a, 0, 16), a)
            self.assertEqual(field_add(a, a, 16), 0)
            self.assertEqual(field_mul(a, 1, 16), a)
            self.assertEqual(field_mul(a, 0, 16), 0)
            if a != 0:
                inv = field_inv(a, 16)
                self.assertEqual(field_mul(a, inv, 16), 1)
                self.assertEqual(GF16_INV[a], inv)
            for b in range(16):
                self.assertEqual(GF16_MUL[a][b], GF16_MUL[b][a])
                for c in range(16):
                    lhs = field_mul(a, field_add(b, c, 16), 16)
                    rhs = field_add(field_mul(a, b, 16), field_mul(a, c, 16), 16)
                    self.assertEqual(lhs, rhs)

    def test_gf16_matches_docs_convention(self):
        # docs/mathematical_properties.md: modulus x^4 + x + 1, x=2, x^-1 = x^3 + 1 = 9
        self.assertEqual(field_inv(2, 16), 9)
        self.assertEqual(field_mul(2, 9, 16), 1)
        # Example in docs/mathematical_properties.md: (x,1),(x^-1,1),(1,x)
        terms = [[[2, 1], [9, 1], [1, 2]]]
        tensor = expand_v02(2, 16, terms)
        # rows: first element, last element, sum of all elements
        rows = [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ]
        y = measure_v02(2, 16, rows, tensor)
        # Expected: (1, x=2, x^2 + x^-1 + x + 1 = 4 ^ 9 ^ 2 ^ 1 = 14)
        self.assertEqual(y, [1, 2, 14])

    def test_rejects_unsupported_composite_fields(self):
        for bad_q in (0, 1, 4, 6, 9, 15, 25):
            with self.assertRaises(ValueError):
                expand_v02(2, bad_q, [])


class CompatibilityAndInvariantsTests(unittest.TestCase):
    def test_exact_match_with_v01_example_json(self):
        with open("results/example.json") as fh:
            ex = json.load(fh)
        t_v01 = expand_v01(ex["n"], ex["q"], ex["terms"])
        t_v02 = expand_v02(ex["n"], ex["q"], ex["terms"])
        self.assertEqual(t_v02, t_v01)
        y_v01 = measure_v01(ex["n"], ex["q"], ex["rows"], t_v01)
        y_v02 = measure_v02(ex["n"], ex["q"], ex["rows"], t_v02)
        self.assertEqual(y_v02, y_v01)
        self.assertEqual(y_v02, ex["y"])

    def test_saved_open_v02_fixtures_verify(self):
        for path in ("results/example_v02_gf16.json", "results/example_v02_gf251.json"):
            with open(path) as fh:
                data = json.load(fh)
            for key in ("small_cross_check", "corridor_n8"):
                rec = data[key]
                blob = bytes.fromhex(rec["trs2_hex"])
                self.assertEqual(len(blob), rec["trs2_bytes"])
                self.assertTrue(verify_trs2(blob))

    def test_permutation_and_reciprocal_scaling_invariance(self):
        for q, scale in ((16, 7), (251, 37)):
            inv_s = field_inv(scale, q)
            seed_a = deterministic_seed_a(f"inv-test-{q}")
            terms, tensor, y = sample_instance_v02(3, q, 4, 5, seed_a, witness_seed=99)
            # Permutation
            perm_terms = list(reversed(terms))
            self.assertEqual(expand_v02(3, q, perm_terms), tensor)
            self.assertTrue(matches_v02(3, q, 4, 5, seed_a, y, perm_terms))
            # Reciprocal scaling on term 0: (s*u, s^-1*v, w)
            scaled_terms = [list(map(list, tr)) for tr in terms]
            scaled_terms[0][0] = [field_mul(x, scale, q) for x in scaled_terms[0][0]]
            scaled_terms[0][1] = [field_mul(x, inv_s, q) for x in scaled_terms[0][1]]
            self.assertEqual(expand_v02(3, q, scaled_terms), tensor)
            self.assertTrue(matches_v02(3, q, 4, 5, seed_a, y, scaled_terms))

    def test_streaming_xof_matches_materialized_matrix(self):
        for q in (2, 16, 251, 32003):
            seed_a = deterministic_seed_a(f"xof-match-{q}")
            terms, tensor, y_stream = sample_instance_v02(3, q, 2, 7, seed_a, witness_seed=123)
            rows = expand_matrix_a_v02(3, q, 7, seed_a)
            y_dense = measure_v02(3, q, rows, tensor)
            self.assertEqual(y_stream, y_dense)
            self.assertEqual(measure_from_seed_v02(3, q, 7, seed_a, tensor), y_dense)
            # Determinism
            self.assertEqual(expand_matrix_a_v02(3, q, 7, seed_a), rows)


class CorridorValidatorAndTRS2Tests(unittest.TestCase):
    def test_corridor_rejects_n7_and_accepts_n8_pure_cubic(self):
        c7 = check_corridor_v02(7, 16, 14, 273)
        self.assertFalse(c7.valid)
        self.assertTrue(any("D_3=252" in v for v in c7.violations))

        c8_ok = check_corridor_v02(8, 16, 16, 360)
        self.assertTrue(c8_ok.valid)
        self.assertEqual(c8_ok.violations, ())

        c8_above_d3 = check_corridor_v02(8, 16, 16, 400)
        self.assertFalse(c8_above_d3.valid)
        self.assertTrue(any("D_3=392" in v for v in c8_above_d3.violations))

        c8_251 = check_corridor_v02(8, 251, 16, 360)
        self.assertTrue(c8_251.valid)

        # T39: boundary m == D_3 = 392 is allowed by default (m <= D_3) and rejected when strict_d3=True (m < D_3)
        c8_bnd_default = check_corridor_v02(8, 16, 16, 392)
        self.assertTrue(c8_bnd_default.valid)
        c8_bnd_strict = check_corridor_v02(8, 16, 16, 392, strict_d3=True)
        self.assertFalse(c8_bnd_strict.valid)
        self.assertTrue(any("strict_d3=True" in v for v in c8_bnd_strict.violations))
        c8_360_strict = check_corridor_v02(8, 16, 16, 360, strict_d3=True)
        self.assertTrue(c8_360_strict.valid)

    def test_trs2_roundtrip_and_tamper_detection(self):
        for q in (16, 251):
            rec = build_public_fixture_record(8, q, 16, 360, f"trs2-test-{q}", witness_seed=77)
            blob = bytes.fromhex(rec["trs2_hex"])
            self.assertTrue(verify_trs2(blob))
            decoded = decode_trs2(blob)
            self.assertEqual(decoded["y"], rec["y"])
            self.assertEqual(decoded["terms"], rec["terms"])
            # Flip a bit in y payload -> verify returns False
            tampered = bytearray(blob)
            tampered[46] ^= 0x01
            self.assertFalse(verify_trs2(bytes(tampered)))
            # Truncated -> ValueError
            with self.assertRaises(ValueError):
                decode_trs2(blob[:-1])
            # Wrong magic -> ValueError
            bad_magic = b"TRS1" + blob[4:]
            with self.assertRaises(ValueError):
                decode_trs2(bad_magic)

    def test_corridor_benchmark_runs(self):
        text, rows = benchmark_corridor(repeats=1)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["valid"] for r in rows))
        self.assertIn("TRS2B", text)


if __name__ == "__main__":
    unittest.main()
