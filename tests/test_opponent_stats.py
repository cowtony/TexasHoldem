from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from poker_ai.engine.holdem import ACTION_BET_75, ACTION_CHECK_CALL, ACTION_FOLD, HeadsUpHoldemEnv
from poker_ai.training.opponent_stats import OpponentProfile


class OpponentStatsTest(unittest.TestCase):
    def test_profile_tracks_style_and_persists(self):
        prof = OpponentProfile(name="tester", decay=0.85)
        env = HeadsUpHoldemEnv(seed=1)
        # Simulate opponent (seat 1) folding to preflop raise 10 times.
        for h in range(10):
            env.reset(button=0)
            env.step(ACTION_BET_75)
            env.step(ACTION_FOLD)
            prof.record_hand(env.history, opp_seat=1, result=env.result, bb=env.bb)
        self.assertEqual(prof.hands, 10)
        self.assertGreater(prof.stats["fold_to_bet"]["ema"], 0.65)
        self.assertLess(prof.stats["vpip"]["ema"], 0.25)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "tester.json"
            prof.save(p)
            restored = OpponentProfile.load(p, name="tester")
            self.assertEqual(restored.hands, 10)
            self.assertAlmostEqual(restored.stats["fold_to_bet"]["ema"], prof.stats["fold_to_bet"]["ema"])
