import unittest

from poker_ai.models.poker_net import PokerNet
from poker_ai.training.opponents import make_baseline_pool
from poker_ai.training.rollout import (
    SnapshotOpponent,
    collect_hands,
    collect_ppo_hands,
    collect_selfplay_hands,
    evaluate_policy,
)


class TrainingInfraTest(unittest.TestCase):
    def test_baseline_pool_collect_and_eval(self):
        model = PokerNet(emb_dim=8, hidden_dim=32)
        for bot in make_baseline_pool():
            transitions, bb100 = collect_hands(model, bot, bot.opponent_id, num_hands=10, seed=7)
            self.assertGreater(len(transitions), 0)
            self.assertIsInstance(bb100, float)
            eval_score = evaluate_policy(model, bot, bot.opponent_id, num_hands=10, seed=11)
            self.assertIsInstance(eval_score, float)

    def test_ppo_rollout_and_snapshot_opponent(self):
        model = PokerNet(emb_dim=8, hidden_dim=32)
        snap = SnapshotOpponent(model, "self_v0", opponent_id=20)
        tr, bb100 = collect_ppo_hands(model, snap, snap.opponent_id, num_hands=12, seed=19)
        self.assertGreater(len(tr), 0)
        self.assertIsInstance(bb100, float)
        for item in tr:
            self.assertLessEqual(item.old_log_prob, 0.0)

    def test_stack_depth_randomization_covers_multiple_tiers(self):
        model = PokerNet(emb_dim=8, hidden_dim=32)
        snap = SnapshotOpponent(model, "self_v0", opponent_id=20)
        tr, _ = collect_ppo_hands(
            model, snap, snap.opponent_id, num_hands=40, seed=99, randomize_stacks=True
        )
        stack_vals = {round(t.encoded_obs.dense[4], 3) for t in tr}
        self.assertGreaterEqual(len(stack_vals), 4)

    def test_mirror_selfplay_collects_both_seats(self):
        model = PokerNet(emb_dim=8, hidden_dim=32)
        tr = collect_selfplay_hands(model, num_hands=20, opponent_id=0, seed=13, randomize_stacks=True)
        self.assertGreaterEqual(len(tr), 20)
        positions = {t.encoded_obs.slot_fids["position"] for t in tr}
        self.assertEqual(positions, {0, 1})
