import os
import unittest

from experiments.euf_cma_game import Challenger, play


class GameTests(unittest.TestCase):
    def test_honest_signature_on_queried_message_does_not_win(self):
        ch = Challenger("tzk2-fast")
        s = ch.sign(b"x")
        self.assertIsNotNone(s)
        self.assertFalse(ch.finish((b"x", s)))  # M* из Q
        self.assertTrue(__import__("src.trsd_signature", fromlist=["Verify"]).Verify("tzk2-fast", ch.pk, b"x", s))

    @unittest.skipUnless(os.environ.get("TRSD_SLOW_PYTHON") == "1", "slow pure-Python game")
    def test_no_adversary_wins(self):
        self.assertEqual(sum(r["wins"] for r in play("tzk2-fast", 1, 1)), 0)


if __name__ == "__main__":
    unittest.main()
