from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from poker_ai.engine.holdem import HeadsUpHoldemEnv, NUM_ACTIONS
from poker_ai.features.state_encoder import encode_observation
from poker_ai.models.poker_net import PokerNet, batch_encoded_observations


class PokerNetTest(unittest.TestCase):
    def test_forward_mask_and_all_illegal_guard(self):
        env = HeadsUpHoldemEnv(seed=11)
        obs = env.reset(button=0)
        enc = encode_observation(obs)
        fids, dense, mask = batch_encoded_observations([enc])

        model = PokerNet(emb_dim=16, hidden_dim=64)
        logits, val = model(fids, dense, mask)
        self.assertEqual(tuple(logits.shape), (1, NUM_ACTIONS))
        self.assertEqual(tuple(val.shape), (1,))

        probs = torch.softmax(logits, dim=-1)
        if (~mask).any():
            self.assertLess(probs[~mask].max().item(), 1e-7)

        bad_mask = torch.zeros_like(mask)
        with self.assertRaises(ValueError):
            model(fids, dense, bad_mask)

    def test_checkpoint_roundtrip_and_schema_guard(self):
        env = HeadsUpHoldemEnv(seed=19)
        enc = encode_observation(env.reset(button=1))
        fids, dense, mask = batch_encoded_observations([enc])

        model = PokerNet(emb_dim=8, hidden_dim=32)
        with torch.no_grad():
            before_logits, before_val = model(fids, dense, mask)

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            model.save_checkpoint(ckpt, metadata={"step": 100})
            restored, meta = PokerNet.load_checkpoint(ckpt)
            self.assertEqual(meta["step"], 100)
            with torch.no_grad():
                after_logits, after_val = restored(fids, dense, mask)
            self.assertTrue(torch.allclose(before_logits, after_logits))
            self.assertTrue(torch.allclose(before_val, after_val))

            # Tamper schema and confirm loader rejects incompatible checkpoint.
            payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            payload["feature_schema"]["num_actions"] = 99
            torch.save(payload, ckpt)
            with self.assertRaises(ValueError):
                PokerNet.load_checkpoint(ckpt)
