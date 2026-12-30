from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
from poker_ai.features.multi_state_encoder import (
    EncodedMultiObservation,
    batch_multi_observations,
    encode_multi_observation,
)
from labs.multi_poker_net import MultiPokerNet


class MultiPokerNetTest(unittest.TestCase):
    def test_embedding_bag_and_checkpoint_roundtrip(self):
        env = MultiPlayerHoldemEnv(num_players=6, seed=11)
        enc = encode_multi_observation(env.reset(button=0, player_ids=(10, 11, 12, 13, 14, 15)))
        model = MultiPokerNet(emb_dim=8, hidden_dim=32)

        e1 = EncodedMultiObservation(enc.single_fids, (11,), enc.dense, enc.legal_mask)
        e2 = EncodedMultiObservation(enc.single_fids, (12,), enc.dense, enc.legal_mask)
        e12 = EncodedMultiObservation(enc.single_fids, (11, 12), enc.dense, enc.legal_mask)
        _, flat_o, offs, _, _ = batch_multi_observations([e1, e2, e12])
        with torch.no_grad():
            out = model.opp_bag(flat_o, offs)
        self.assertTrue(torch.allclose(out[2], 0.5 * (out[0] + out[1]), atol=1e-5))

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.pt"
            model.save_checkpoint(p, metadata={"tag": "6max"})
            restored, meta = MultiPokerNet.load_checkpoint(p)
            self.assertEqual(meta["tag"], "6max")
            a1, p1, v1 = model.select_action(enc, deterministic=True)
            a2, p2, v2 = restored.select_action(enc, deterministic=True)
            self.assertEqual(a1, a2)
            self.assertAlmostEqual(v1, v2, places=5)
