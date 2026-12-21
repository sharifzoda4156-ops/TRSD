import random
import unittest

import src.trsd_zk_v2 as Z
from experiments.t45_hvzk_simulator import ProgrammedChal, simulate
from src.trsd_signature import KeyGen


class T45SimulatorTests(unittest.TestCase):
    def test_simulator_without_witness_passes_verifier_under_programming(self):
        pk, _sk = KeyGen("tzk2-fast")
        seed, packed = pk[:32], pk[32:]
        y = [v for b in packed for v in (b & 15, b >> 4)]
        msg = b"T45 message"
        proof, table = simulate(8, 16, 360, seed, y, msg, "tzk2-fast", random.Random(2026))
        self.assertEqual(len(proof), 4841)
        # без программирования CHAL реальный верификатор отклоняет
        self.assertFalse(Z.verify_trsd_v02_gf16_v2(8, 16, 360, seed, y, msg, proof))
        with ProgrammedChal(table):
            self.assertTrue(Z.verify_trsd_v02_gf16_v2(8, 16, 360, seed, y, msg, proof))
            # привязка к сообщению сохраняется
            self.assertFalse(Z.verify_trsd_v02_gf16_v2(8, 16, 360, seed, y, msg + b"x", proof))


if __name__ == "__main__":
    unittest.main()
