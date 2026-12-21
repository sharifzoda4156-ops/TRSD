"""
Unit tests for T26: TRSD v0.2 blind challenge ladder and solution verifier.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from experiments.t26_challenge_ladder import (
    ChallengeSpec,
    build_challenge,
    demonstrate_any_witness_vs_original_tensor,
    verify_challenge_integrity,
    verify_challenge_solution,
)


class T26ChallengeLadderTests(unittest.TestCase):
    def test_published_blind_challenges_all_verify_and_contain_no_witness(self) -> None:
        chal_dir = Path(__file__).resolve().parent.parent / "results" / "t26_challenges"
        manifest = json.loads((chal_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["challenges"]), 9)
        for item in manifest["challenges"]:
            chal = json.loads((chal_dir / item["file"]).read_text(encoding="utf-8"))
            # Ensure no secret witness or secret seed leaked into public challenge JSON
            self.assertNotIn("terms", chal)
            self.assertNotIn("witness_seed", chal)
            self.assertTrue(chal["blind_os_entropy"])
            res = verify_challenge_integrity(chal)
            self.assertTrue(res["ok"], f"{item['level_id']} failed: {res}")
            if chal["q"] == 16:
                self.assertTrue(res["tzk1_ok"])
            else:
                self.assertIsNone(res["tzk1_ok"])

    def test_solution_verifier_distinguishes_any_witness_vs_original_tensor(self) -> None:
        demo = demonstrate_any_witness_vs_original_tensor(seed=2026)
        self.assertTrue(demo["orig_check"]["witness_valid"])
        self.assertTrue(demo["orig_check"]["matches_planted_tensor"])
        self.assertIsNotNone(demo["alt_check"])
        self.assertTrue(demo["alt_check"]["witness_valid"])
        self.assertFalse(demo["alt_check"]["matches_planted_tensor"])

    def test_tampered_challenge_and_bad_solution_rejected(self) -> None:
        spec = ChallengeSpec("unit_n3_gf16", 16, 3, 3, 12, "toy", True)
        chal, planted = build_challenge(spec, blind=False, deterministic_seed=42)
        assert planted is not None
        self.assertTrue(verify_challenge_integrity(chal)["ok"])
        self.assertTrue(verify_challenge_solution(chal, planted)["matches_planted_tensor"])

        # Tamper syndrome y -> TZK1 existence proof fails
        bad_chal = dict(chal)
        bad_y = list(chal["y"])
        bad_y[0] ^= 1
        bad_chal["y"] = bad_y
        self.assertFalse(verify_challenge_integrity(bad_chal)["ok"])

        # Tamper candidate witness -> solution verifier rejects
        bad_terms = [[list(v) for v in tr] for tr in planted]
        bad_terms[0][0][0] ^= 1
        self.assertFalse(verify_challenge_solution(chal, bad_terms)["witness_valid"])


if __name__ == "__main__":
    unittest.main()
