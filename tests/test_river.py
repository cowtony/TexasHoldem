from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from labs.river import (
    Agent, BLUFF, FOLD, HUMAN, bluff_ev, call_ev, load_profile, save_profile,
    settle, train,
)


class RiverTest(unittest.TestCase):
    def test_same_hand_different_opponents(self):
        bot = Agent()
        for _ in range(10):
            settle(0, 1, False, True, False, {0: bot, 1: Agent()})
            settle(0, HUMAN, False, True, True, {0: bot})
        self.assertGreater(bot.bet_rate(1, False), 0.8)
        self.assertLess(bot.bet_rate(HUMAN, False), 0.2)
        self.assertEqual(bot.probability(2, FOLD), 0.5)

    def test_no_peeking(self):
        bot = Agent()
        for strong in (True, False):
            settle(HUMAN, 0, strong, True, False, {0: bot})
            settle(HUMAN, 0, strong, False, False, {0: bot})
        self.assertEqual(sum(bot.seen), 0)
        before = bot.call_rate(HUMAN)
        settle(HUMAN, 0, False, True, True, {0: bot})
        self.assertGreater(bot.call_rate(HUMAN), before)
        self.assertEqual(bot.seen[2 * HUMAN + BLUFF], 1)

    def test_payoffs_and_thresholds(self):
        for strong in (True, False):
            agents = [Agent(), Agent()]
            sign = 1 if strong else -1
            self.assertEqual(settle(0, 1, strong, False, False, agents), 50 * sign)
            self.assertEqual(settle(0, 1, strong, True, False, agents), 50)
            self.assertEqual(settle(0, 1, strong, True, True, agents), 150 * sign)
        self.assertEqual(bluff_ev(0.5), 0)
        self.assertAlmostEqual(call_ev(1 / 3), 0)

    def test_local_profile_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            bot = load_profile(path)
            bot.observe(HUMAN, FOLD, True)
            bot.observe(HUMAN, BLUFF, False)
            bot.observe(1, FOLD, True)
            save_profile(bot, path)
            restored = load_profile(path)
            self.assertEqual(restored.report(HUMAN), bot.report(HUMAN))
            self.assertEqual(restored.seen[2], 0)

    def test_three_agent_training(self):
        with redirect_stdout(StringIO()):
            agents, chips = train(100, 42)
        self.assertEqual(sum(chips), 0)
        for agent in agents:
            self.assertGreater(sum(agent.seen), 0)
            self.assertEqual(agent.seen[2 * HUMAN:], [0, 0])
