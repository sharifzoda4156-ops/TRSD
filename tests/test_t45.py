import shutil
import unittest

from experiments import t45_parameter_selection as ps


class ParameterSelectionTests(unittest.TestCase):
    def test_bardet_degree_small_known(self):
        # (1-z^3)^m/(1-z)^N for N=1: coefficients 1,1,1,0 at m=1 -> first non-positive at d=3
        self.assertEqual(ps.bardet_degree(1, 1), 3)

    def test_candidate_rule_inside_window(self):
        for n in range(8, 16):
            R, m = ps.candidate_for_n(n)
            self.assertEqual(R, 2 * n)
            self.assertLess(m, (n - 1) ** 2 * n)

    def test_chosen_point_exceeds_256_bits_in_models(self):
        r = ps.evaluate(16, 8, 16, 360)
        self.assertGreater(r.overall, 256)
        self.assertGreater(r.gen_bits, r.str_bits)

    def test_report_mentions_non_conservative_calibration(self):
        text = ps.report()
        self.assertIn("OVER-estimates", text)
        self.assertIn("NOT a proven lower", text)


@unittest.skipUnless(shutil.which("valgrind") and shutil.which("gcc"), "needs gcc and valgrind")
class CtgrindTests(unittest.TestCase):
    def test_keygen_clean_and_mutant_detected(self):
        import tempfile
        from pathlib import Path
        from experiments import t45_sidechannel_audit as au

        tmp = Path(tempfile.mkdtemp())
        data = tmp / "in.bin"
        au.make_input(data)
        exe = tmp / "h"
        ok, err = au.build("gcc", "-O2", exe, au.C_DIR)
        self.assertTrue(ok, err)
        rc, nerr, _, _ = au.run_ctgrind(exe, "keygen", 11, data, 600)
        self.assertEqual((rc, nerr), (0, 0))
        old, new = au.MUTANTS["M3 early exit on secret byte (public_from_packed)"]
        mdir = tmp / "m"
        mdir.mkdir()
        (mdir / "trsd_tzk2.c").write_text(au.SRC.read_text().replace(old, new, 1))
        (mdir / "t45_ctgrind_harness.c").write_text(au.HARNESS.read_text())
        ok, err = au.build("gcc", "-O2", mdir / "h", mdir)
        self.assertTrue(ok, err)
        rc, nerr, _, _ = au.run_ctgrind(mdir / "h", "keygen", 11, data, 600)
        self.assertGreater(nerr, 0)


if __name__ == "__main__":
    unittest.main()
