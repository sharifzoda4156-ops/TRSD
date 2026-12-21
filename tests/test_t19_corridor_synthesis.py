import unittest

from experiments.t19_corridor_synthesis import (
    SYNTHESIS_POINTS,
    evaluate_candidate,
    format_synthesis_report,
    revised_v02_window,
)


class T19CorridorSynthesisTests(unittest.TestCase):
    def test_n7_fails_pure_cubic_criterion(self):
        self.assertIsNone(revised_v02_window(7, 14, 16, sec_bits=128, quantum_kernel=True))
        self.assertIsNone(revised_v02_window(7, 14, 251, sec_bits=128, quantum_kernel=True))
        c = evaluate_candidate(16, 7, 14, 273)
        self.assertFalse(c.pure_cubic)
        self.assertEqual(c.m2_quadrics, 21)

    def test_n8_opens_revised_v02_pure_cubic_window(self):
        w16 = revised_v02_window(8, 16, 16, sec_bits=128, quantum_kernel=True)
        w251 = revised_v02_window(8, 16, 251, sec_bits=128, quantum_kernel=True)
        self.assertEqual(w16, (352, 392))
        self.assertEqual(w251, (352, 392))

        c = evaluate_candidate(16, 8, 16, 360)
        self.assertTrue(c.pure_cubic)
        self.assertEqual(c.m2_quadrics, 0)
        self.assertGreater(c.min_classical_bits, 500.0)
        self.assertGreater(c.min_quantum_bits, 256.0)
        # Seeded instance (32B seed + 360 nibbles = 180B) = 212B
        self.assertEqual(c.seed_instance_bytes, 212)
        self.assertEqual(c.witness_bytes, 192)

    def test_all_revised_points_exceed_thresholds(self):
        for q, n, R, m in SYNTHESIS_POINTS:
            c = evaluate_candidate(q, n, R, m)
            self.assertGreater(c.min_classical_bits, 250.0)
            self.assertGreater(c.min_quantum_bits, 128.0)
            if n >= 8:
                self.assertTrue(c.pure_cubic)

    def test_below_koszul_threshold_rejected(self):
        # At n=8, r_kosz_max = 12; R=12 must be rejected
        self.assertIsNone(revised_v02_window(8, 12, 16))

    def test_synthesis_report_renders(self):
        text = format_synthesis_report()
        self.assertIn("T19: Unified TRSD Corridor Synthesis", text)
        self.assertIn("GF(251) v0.2 window", text)


if __name__ == "__main__":
    unittest.main()
