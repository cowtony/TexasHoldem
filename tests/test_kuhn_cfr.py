import unittest

from labs.kuhn_cfr import solve_kuhn_cfr


class KuhnCFRTest(unittest.TestCase):
    def test_converges_to_exact_nash_equilibrium(self):
        ev, nodes = solve_kuhn_cfr(iterations=5000)
        # Analytical Nash Equilibrium value for player 1 is -1/18 (-0.05556).
        self.assertAlmostEqual(ev, -1.0 / 18.0, delta=0.01)
        # Player 2 facing a bet with Q must call exact 1/3.
        q_call = nodes["Q:b"].average_strategy()[1]
        self.assertAlmostEqual(q_call, 1.0 / 3.0, delta=0.03)
        # Player 2 with J after a check must bluff exact 1/3.
        j_bluff = nodes["J:p"].average_strategy()[1]
        self.assertAlmostEqual(j_bluff, 1.0 / 3.0, delta=0.03)
        # K never folds facing a bet.
        self.assertGreater(nodes["K:b"].average_strategy()[1], 0.98)
