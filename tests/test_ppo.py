import unittest
import torch

from poker_ai.engine.holdem import HeadsUpHoldemEnv, NUM_ACTIONS
from poker_ai.features.state_encoder import encode_observation
from poker_ai.models.poker_net import PokerNet, batch_encoded_observations
from poker_ai.training.ppo_selfplay import ppo_minibatch_loss, ppo_update
from poker_ai.training.rollout import PPOTransition


class PPOTest(unittest.TestCase):
    def test_ppo_clip_brake_zeroes_overshot_policy_grad(self):
        torch.manual_seed(7)
        env = HeadsUpHoldemEnv(seed=7)
        enc = encode_observation(env.reset(button=0, player_ids=(0, 10)))
        act = next(a for a in range(NUM_ACTIONS) if enc.legal_mask[a])
        fids, dense, mask = batch_encoded_observations([enc])

        model = PokerNet(emb_dim=8, hidden_dim=32)
        with torch.no_grad():
            ml, _ = model(fids, dense, mask)
            cur_lp = torch.distributions.Categorical(logits=ml).log_prob(torch.tensor([act]))
        old_lp = cur_lp - torch.log(torch.tensor([1.5]))  # ratio = 1.5 > 1.2
        model.zero_grad()
        loss, metrics = ppo_minibatch_loss(
            model,
            fids,
            dense,
            mask,
            torch.tensor([act]),
            old_lp,
            torch.tensor([2.0]),
            torch.tensor([0.0]),
            clip_eps=0.2,
            value_coef=0.0,
            entropy_coef=0.0,
        )
        loss.backward()
        self.assertAlmostEqual(metrics["policy_loss"], -2.4, places=4)
        self.assertAlmostEqual(metrics["clip_frac"], 1.0, places=5)
        p_grad = model.policy_head.weight.grad
        self.assertTrue(p_grad is None or float(p_grad.abs().sum().item()) < 1e-6)

    def test_ppo_update_runs_multiple_epochs(self):
        torch.manual_seed(3)
        env = HeadsUpHoldemEnv(seed=3)
        enc = encode_observation(env.reset(button=1, player_ids=(0, 11)))
        act = next(a for a in range(NUM_ACTIONS) if enc.legal_mask[a])
        model = PokerNet(emb_dim=8, hidden_dim=32)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        before = model.policy_head.weight.detach().clone()
        batch = [
            PPOTransition(enc, act, -1.5, 0.0, 8.0),
            PPOTransition(enc, act, -1.5, 0.0, -4.0),
        ] * 4
        metrics = ppo_update(model, opt, batch, epochs=2, minibatch_size=4)
        self.assertIn("clip_frac", metrics)
        self.assertFalse(torch.allclose(before, model.policy_head.weight.detach()))
