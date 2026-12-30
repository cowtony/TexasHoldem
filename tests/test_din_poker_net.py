from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
from poker_ai.features.multi_state_encoder import (
    EncodedMultiObservation,
    MAX_OPPS,
    OPP_STATE_FOLDED,
    OPP_STATE_LAST_AGGRESSOR,
    OPP_STATE_WAITING,
    batch_attention_observations,
    encode_multi_observation,
)
from poker_ai.models.din_poker_net import (
    DINOpponentAdapter,
    DINPokerNet,
    online_adapt_din_step,
)


class DINPokerNetTest(unittest.TestCase):
    def test_attention_mask_invariance_and_checkpoint(self):
        torch.manual_seed(5)
        env = MultiPlayerHoldemEnv(num_players=10, seed=5)
        enc = encode_multi_observation(env.reset(button=0, player_ids=tuple(10 + i for i in range(10))))
        model = DINPokerNet(emb_dim=8, hidden_dim=32)

        pad_n = MAX_OPPS - 2
        e1 = EncodedMultiObservation(
            enc.single_fids, (11, 12), enc.dense, enc.legal_mask,
            opp_seat_ids=(11, 12) + tuple(13 + i for i in range(pad_n)),
            opp_seat_states=(OPP_STATE_LAST_AGGRESSOR, OPP_STATE_WAITING) + (OPP_STATE_FOLDED,) * pad_n,
            opp_valid_mask=(True, True) + (False,) * pad_n,
        )
        e2 = EncodedMultiObservation(
            enc.single_fids, (11, 12), enc.dense, enc.legal_mask,
            opp_seat_ids=(11, 12) + tuple(50 + i for i in range(pad_n)),
            opp_seat_states=(OPP_STATE_LAST_AGGRESSOR, OPP_STATE_WAITING) + (OPP_STATE_LAST_AGGRESSOR,) * pad_n,
            opp_valid_mask=(True, True) + (False,) * pad_n,
        )
        with torch.no_grad():
            l1, v1, a1 = model.forward_with_attention(*batch_attention_observations([e1]))
            l2, v2, _ = model.forward_with_attention(*batch_attention_observations([e2]))
        self.assertLess(float(a1[0, 2:].max().item()), 1e-7)
        self.assertTrue(torch.allclose(l1, l2, atol=1e-5))
        self.assertTrue(torch.allclose(v1, v2, atol=1e-5))

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "din.pt"
            model.save_checkpoint(p, metadata={"step": 10})
            restored, meta = DINPokerNet.load_checkpoint(p)
            self.assertEqual(meta["step"], 10)
            act1, _, val1, w1 = model.select_action_with_attention(enc, deterministic=True)
            act2, _, val2, w2 = restored.select_action_with_attention(enc, deterministic=True)
            self.assertEqual(act1, act2)
            self.assertAlmostEqual(val1, val2, places=5)
            self.assertEqual(len(w1), MAX_OPPS)

    def test_attention_gated_lora_zero_init_isolation_and_online_adapt(self):
        torch.manual_seed(11)
        base = DINPokerNet(emb_dim=16, hidden_dim=64)
        base.eval()
        adapter = DINOpponentAdapter(base, target_opp_id=1, init_opp_id=0)

        # 1. Exact parameter freeze & count (16 + 64*6+6 + 64*1+1 = 471 trainable params)
        self.assertEqual(sum(p.numel() for p in adapter.trainable_parameters()), 471)
        base_before = [p.detach().clone() for p in base.parameters()]

        # 2. Hand-0 zero-init identity with base model when human seat=1 uses #0 prior
        env6 = MultiPlayerHoldemEnv(num_players=6, seed=3)
        obs_live = env6.reset(button=0, player_ids=(1, 0, 0, 0, 0, 0))  # UTG=3 sees human(0) live!
        enc_live = encode_multi_observation(obs_live)
        bt_live = batch_attention_observations([enc_live])
        with torch.no_grad():
            ad_l, anc_l, ad_v, _, gate_live = adapter.forward_with_details(*bt_live)
        self.assertTrue(torch.allclose(ad_l, anc_l, atol=1e-5))
        self.assertGreater(float(gate_live[0].item()), 0.0)

        # 3. Strict gate isolation: inject huge LoRA delta, then fold human -> w_human MUST be 0.0!
        with torch.no_grad():
            adapter.policy_delta.weight.fill_(2.5)
            adapter.policy_delta.bias.fill_(1.5)
            adapter.value_delta.weight.fill_(1.0)
        pad_n = MAX_OPPS - 2
        enc_human_folded = EncodedMultiObservation(
            enc_live.single_fids, (0,), enc_live.dense, enc_live.legal_mask,
            opp_seat_ids=(1, 0) + (0,) * pad_n,
            opp_seat_states=(OPP_STATE_FOLDED, OPP_STATE_WAITING) + (OPP_STATE_FOLDED,) * pad_n,
            opp_valid_mask=(False, True) + (False,) * pad_n,
        )
        bt_folded = batch_attention_observations([enc_human_folded])
        with torch.no_grad():
            ad_f, anc_f, _, _, gate_f = adapter.forward_with_details(*bt_folded)
        self.assertAlmostEqual(float(gate_f[0].item()), 0.0, places=7)
        self.assertTrue(torch.allclose(ad_f, anc_f, atol=1e-5))

        # 4. 2-player Heads-Up equivalence: gate MUST be strictly 1.0 when human is the only opponent!
        env2 = MultiPlayerHoldemEnv(num_players=2, seed=4)
        obs2 = env2.reset(button=0, player_ids=(0, 1))
        enc2 = encode_multi_observation(obs2)
        with torch.no_grad():
            ad_2, anc_2, _, _, gate_2 = adapter.forward_with_details(*batch_attention_observations([enc2]))
        self.assertAlmostEqual(float(gate_2[0].item()), 1.0, places=5)
        self.assertFalse(torch.allclose(ad_2, anc_2, atol=1e-3))

        # 5. Online adaptation updates ONLY the 471 adapter params and round-trips cleanly.
        adapter2 = DINOpponentAdapter(base, target_opp_id=1, init_opp_id=0)
        opt = torch.optim.Adam(adapter2.trainable_parameters(), lr=1e-2)
        legal_act = next(i for i, ok in enumerate(enc_live.legal_mask) if ok)
        transitions = [(enc_live, legal_act, -1.0, 8.0, 0.0), (enc2, 1, -0.8, -5.0, 0.0)]
        metrics = online_adapt_din_step(adapter2, opt, transitions)
        self.assertGreaterEqual(metrics["kl"], 0.0)
        self.assertGreater(adapter2.delta_norm(), 0.0)
        for p_old, p_now in zip(base_before, base.parameters()):
            self.assertTrue(torch.equal(p_old, p_now))

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "din_lora.pt"
            adapter2.save_adapter(p, metadata={"hands": 5})
            adapter3 = DINOpponentAdapter(base, target_opp_id=1, init_opp_id=0)
            meta = adapter3.load_adapter(p)
            self.assertEqual(meta["hands"], 5)
            with torch.no_grad():
                l2, _, v2, _, _ = adapter2.forward_with_details(*bt_live)
                l3, _, v3, _, _ = adapter3.forward_with_details(*bt_live)
            self.assertTrue(torch.allclose(l2, l3, atol=1e-6))
            self.assertTrue(torch.allclose(v2, v3, atol=1e-6))
