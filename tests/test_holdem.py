import random
import unittest
import torch

from poker_ai.engine.cards import parse_cards
from poker_ai.engine.holdem import (
    ACTION_ALL_IN,
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    FLOP,
    HeadsUpHoldemEnv,
    NUM_ACTIONS,
    PREFLOP,
    RIVER,
    TURN,
)
from poker_ai.features.state_encoder import (
    DENSE_DIM,
    SLOT_NAMES,
    SLOT_VOCAB_SIZES,
    TOTAL_SPARSE_VOCAB,
    encode_observation,
)
from poker_ai.models.poker_net import PokerNet, batch_encoded_observations


def _custom_deck(p0_str, p1_str, board_str):
    """Build a 52-card deck so pop() deals p0, p1, then board in exact order."""
    p0 = parse_cards(p0_str)
    p1 = parse_cards(p1_str)
    board = parse_cards(board_str)
    used = list(p0) + list(p1) + list(board)
    rest = [c for c in range(52) if c not in used]
    # deck.pop() pops from the end.
    return rest + list(reversed(used))


class HoldemEnvTest(unittest.TestCase):
    def test_hu_blinds_and_preflop_bb_option(self):
        env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=7)
        obs = env.reset(button=0)
        # Heads-Up: button=0 posts SB(1) and acts first preflop.
        self.assertEqual(obs.player, 0)
        self.assertTrue(obs.is_button)
        self.assertEqual(obs.to_call, 1)
        self.assertEqual(obs.pot, 3)
        self.assertTrue(obs.legal_mask[ACTION_FOLD])

        # Button limps -> BB gets option to check or raise (cannot fold for free).
        obs, done, res = env.step(ACTION_CHECK_CALL)
        self.assertFalse(done)
        self.assertEqual(obs.player, 1)
        self.assertEqual(obs.street, PREFLOP)
        self.assertEqual(obs.to_call, 0)
        self.assertFalse(obs.legal_mask[ACTION_FOLD])

        # BB checks -> advance to Flop, BB acts first postflop.
        obs, done, res = env.step(ACTION_CHECK_CALL)
        self.assertFalse(done)
        self.assertEqual(obs.street, FLOP)
        self.assertEqual(obs.player, 1)
        self.assertEqual(len(obs.board), 3)

    def test_unequal_all_in_refund_and_showdown(self):
        deck = _custom_deck("As Ah", "Ks Kh", "2c 7d 9h Jc 4s")
        env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=1)
        obs = env.reset(button=0, stacks=(200, 60), deck=deck)
        # Button shoves 200 (199 more); BB has 58 left and calls all-in.
        obs, done, _ = env.step(ACTION_ALL_IN)
        self.assertFalse(done)
        self.assertEqual(obs.player, 1)
        # Opponent is all-in, so BB can only fold or call.
        self.assertEqual(obs.legal_mask, (True, True, False, False, False, False))
        obs, done, res = env.step(ACTION_CHECK_CALL)
        self.assertTrue(done)
        self.assertTrue(res.showdown)
        self.assertEqual(res.winner, 0)
        self.assertEqual(res.deltas, (60, -60))
        self.assertEqual(env.stacks, [260, 0])

    def test_split_pot_exact_conservation(self):
        deck = _custom_deck("2c 3d", "4h 5c", "As Ks Qs Js Ts")
        env = HeadsUpHoldemEnv(starting_stack=100, sb=1, bb=2, seed=2)
        env.reset(button=0, deck=deck)
        env.step(ACTION_ALL_IN)
        _, done, res = env.step(ACTION_CHECK_CALL)
        self.assertTrue(done)
        self.assertEqual(res.winner, -1)
        self.assertEqual(res.deltas, (0, 0))
        self.assertEqual(env.stacks, [100, 100])

    def test_random_500_hands_invariants_and_zero_leakage(self):
        rng = random.Random(123)
        env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=456)
        for hand_idx in range(500):
            s0 = rng.randint(10, 300)
            s1 = rng.randint(10, 300)
            obs = env.reset(button=hand_idx % 2, stacks=(s0, s1), player_ids=(10, 20))
            steps = 0
            while not env.done:
                self.assertEqual(env.stacks[0] + env.stacks[1] + env.pot, s0 + s1)
                self.assertEqual(len(obs.hole_cards), 2)
                # Observation must not expose opponent cards or deck.
                self.assertFalse(hasattr(obs, "opp_hole_cards"))
                self.assertFalse(hasattr(obs, "deck"))
                if obs.to_call == 0:
                    self.assertFalse(obs.legal_mask[ACTION_FOLD])
                legal_actions = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
                self.assertTrue(legal_actions)
                # Encoder always produces valid FIDs and bounded dense features.
                enc = encode_observation(obs)
                self.assertEqual(len(enc.global_fids), len(SLOT_NAMES))
                self.assertEqual(len(enc.dense), DENSE_DIM)
                for name, val in enc.slot_fids.items():
                    self.assertTrue(0 <= val < SLOT_VOCAB_SIZES[name])
                for gfid in enc.global_fids:
                    self.assertTrue(0 <= gfid < TOTAL_SPARSE_VOCAB)
                for d in enc.dense:
                    self.assertTrue(0.0 <= d <= 1.0)

                action = rng.choice(legal_actions)
                obs, _, _ = env.step(action)
                steps += 1
                self.assertLess(steps, 40)
            self.assertEqual(sum(env.result.deltas), 0)
            self.assertEqual(env.stacks[0] + env.stacks[1], s0 + s1)

    def test_suit_isomorphism_in_state_encoder(self):
        env_a = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=1)
        env_b = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=1)
        deck_a = _custom_deck("As Ks", "9c 8c", "Qs 7s 2d 3h 5c")
        deck_b = _custom_deck("Ah Kh", "9d 8d", "Qh 7h 2c 3s 5d")

        env_a.reset(button=0, deck=deck_a, player_ids=(0, 5))
        env_b.reset(button=0, deck=deck_b, player_ids=(0, 5))
        # Both limp preflop and check to reach Flop with identical pot/stacks.
        for action in (ACTION_CHECK_CALL, ACTION_CHECK_CALL, ACTION_BET_75):
            obs_a, _, _ = env_a.step(action)
            obs_b, _, _ = env_b.step(action)

        enc_a = encode_observation(obs_a)
        enc_b = encode_observation(obs_b)
        self.assertEqual(enc_a.slot_fids, enc_b.slot_fids)
        self.assertEqual(enc_a.global_fids, enc_b.global_fids)
        self.assertEqual(enc_a.dense, enc_b.dense)
        # Confirm nut flush draw was actually detected!
        self.assertEqual(enc_a.slot_fids["draw"], 4)
        self.assertEqual(enc_a.slot_fids["board_texture"], 3)

    def test_counterfactual_zero_leakage_invariance(self):
        """Swapping opponent private cards & undealt future deck must leave AI output identical."""
        torch.manual_seed(0)
        model = PokerNet(emb_dim=16, hidden_dim=64)

        # Preflop: AI holds Kc 9d; swap opponent hole cards (As Ah vs 7s 2d) and entire future board.
        e1 = HeadsUpHoldemEnv(seed=1)
        e1.reset(button=0, player_ids=(1, 0), deck=_custom_deck("As Ah", "Kc 9d", "6c Td Qh 4c 2s"))
        obs1, _, _ = e1.step(ACTION_BET_75)

        e2 = HeadsUpHoldemEnv(seed=999)
        e2.reset(button=0, player_ids=(1, 0), deck=_custom_deck("7s 2d", "Kc 9d", "Js 8s 3s 5h 9h"))
        obs2, _, _ = e2.step(ACTION_BET_75)

        self.assertEqual(obs1, obs2)
        enc1, enc2 = encode_observation(obs1), encode_observation(obs2)
        self.assertEqual(enc1, enc2)
        with torch.no_grad():
            l1, v1 = model(*batch_encoded_observations([enc1]))
            l2, v2 = model(*batch_encoded_observations([enc2]))
        self.assertTrue(torch.equal(l1, l2))
        self.assertTrue(torch.equal(v1, v2))

        # Flop: same dealt flop (6c Td Qh), swap opponent hole cards & undealt Turn/River cards.
        f1 = HeadsUpHoldemEnv(seed=2)
        f1.reset(button=0, player_ids=(1, 0), deck=_custom_deck("As Ah", "Kc 9d", "6c Td Qh 4c 2s"))
        f2 = HeadsUpHoldemEnv(seed=3)
        f2.reset(button=0, player_ids=(1, 0), deck=_custom_deck("7s 2d", "Kc 9d", "6c Td Qh Ks 9s"))
        for act in (ACTION_CHECK_CALL, ACTION_CHECK_CALL):
            o1, _, _ = f1.step(act)
            o2, _, _ = f2.step(act)
        self.assertEqual(o1, o2)
        with torch.no_grad():
            fl1, fv1 = model(*batch_encoded_observations([encode_observation(o1)]))
            fl2, fv2 = model(*batch_encoded_observations([encode_observation(o2)]))
        self.assertTrue(torch.equal(fl1, fl2))
        self.assertTrue(torch.equal(fv1, fv2))
