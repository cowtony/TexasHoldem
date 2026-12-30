import random
import unittest

from poker_ai.engine.cards import parse_cards
from poker_ai.engine.holdem import (
    ACTION_ALL_IN,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    FLOP,
    NUM_ACTIONS,
    PREFLOP,
)
from poker_ai.engine.multi_holdem import (
    MultiPlayerHoldemEnv,
    POS_BB,
    POS_BTN,
    POS_CO,
    POS_HJ,
    POS_LJ,
    POS_MP,
    POS_SB,
    POS_UTG,
    POS_UTG1,
    POS_UTG2,
)
from poker_ai.features.multi_state_encoder import (
    MULTI_DENSE_DIM,
    MULTI_SINGLE_VOCAB,
    OPP_VOCAB_SIZE,
    batch_multi_observations,
    encode_multi_observation,
)


def _multi_deck(hands_list, board_str):
    used = []
    for h in hands_list:
        used.extend(parse_cards(h))
    used.extend(parse_cards(board_str))
    rest = [c for c in range(52) if c not in used]
    return rest + list(reversed(used))


class MultiHoldemTest(unittest.TestCase):
    def test_six_max_blinds_positions_and_turn_order(self):
        env = MultiPlayerHoldemEnv(num_players=6, starting_stack=200, sb=1, bb=2, seed=1)
        obs = env.reset(button=0, player_ids=(10, 11, 12, 13, 14, 15))
        # button=0 -> SB=1, BB=2, UTG=3 acts FIRST preflop!
        self.assertEqual(obs.seat, 3)
        self.assertEqual(obs.position_id, POS_UTG)
        self.assertEqual(env.observe(0).position_id, POS_BTN)
        self.assertEqual(env.observe(1).position_id, POS_SB)
        self.assertEqual(env.observe(2).position_id, POS_BB)
        self.assertEqual(env.observe(4).position_id, POS_HJ)
        self.assertEqual(env.observe(5).position_id, POS_CO)
        self.assertEqual(len(obs.active_opponent_ids), 5)

        # UTG(3), HJ(4), CO(5) fold; BTN(0) & SB(1) call; BB(2) checks -> Flop, SB(1) acts first!
        for act in (ACTION_FOLD, ACTION_FOLD, ACTION_FOLD, ACTION_CHECK_CALL, ACTION_CHECK_CALL, ACTION_CHECK_CALL):
            obs, done, _ = env.step(act)
        self.assertFalse(done)
        self.assertEqual(obs.street, FLOP)
        self.assertEqual(obs.seat, 1)  # SB acts first postflop
        self.assertEqual(obs.num_active_players, 3)
        self.assertEqual(obs.active_opponent_ids, (10, 12))  # Only BTN(10) and BB(12) remain!

    def test_three_way_unequal_all_in_side_pots(self):
        # Seat 0 (short, 30): AA (strongest, wins main pot 30*3=90 -> net +60)
        # Seat 1 (medium, 80): KK (beats seat 2, wins side pot 1: 50*2=100 -> net +20)
        # Seat 2 (deep, 150): QQ (loses main & side pot 1, gets uncalled 70 refunded -> net -80)
        deck = _multi_deck(["As Ah", "Ks Kh", "Qs Qh"], "2c 7d 9h Jc 4s")
        env = MultiPlayerHoldemEnv(num_players=3, starting_stack=200, sb=1, bb=2, seed=2)
        obs = env.reset(button=0, stacks=(30, 80, 150), deck=deck)
        # In 3-max button=0: SB=1, BB=2, UTG=0 acts first preflop!
        self.assertEqual(obs.seat, 0)
        env.step(ACTION_ALL_IN)        # Seat 0 shoves 30
        env.step(ACTION_ALL_IN)        # Seat 1 shoves 80
        _, done, res = env.step(ACTION_CHECK_CALL)  # Seat 2 calls 80 (70 left uninvested)
        self.assertTrue(done)
        self.assertTrue(res.showdown)
        self.assertEqual(res.deltas, (60, 20, -80))
        self.assertEqual(env.stacks, [90, 100, 70])
        self.assertEqual(sum(res.deltas), 0)

    def test_three_way_split_pot_with_odd_chip_rule(self):
        # Board plays Royal Flush; 3 players tie a 10-chip odd pot (10 = 3+3+3 + 1 odd chip to SB seat 1).
        deck = _multi_deck(["2c 3d", "4h 5c", "6d 7h"], "As Ks Qs Js Ts")
        env = MultiPlayerHoldemEnv(num_players=3, starting_stack=100, sb=1, bb=2, seed=3)
        env.reset(button=0, stacks=(3, 4, 3), deck=deck)
        # Seat 0 shoves 3, Seat 1 shoves 4 (1 uncalled -> refunded!), Seat 2 calls 3 -> contested 9!
        # Let's make an exact 10-chip contested pot via 4th seat folding with 1 chip!
        deck4 = _multi_deck(["2c 3d", "4h 5c", "6d 7h", "8c 9d"], "As Ks Qs Js Ts")
        env4 = MultiPlayerHoldemEnv(num_players=4, starting_stack=100, sb=1, bb=2, seed=4)
        # button=0 -> SB=1 (posts 1), BB=2 (posts 2), UTG=3 acts first
        env4.reset(button=0, stacks=(50, 50, 50, 50), deck=deck4)
        env4.step(ACTION_CHECK_CALL)  # seat 3 limps 2
        env4.step(ACTION_CHECK_CALL)  # seat 0 limps 2
        env4.step(ACTION_FOLD)        # SB(1) folds leaving dead 1 chip -> pot = 1 + 2 + 2 + 2 = 7!
        env4.step(ACTION_CHECK_CALL)  # BB(2) checks -> Flop
        # Check down Flop, Turn, River among seats 2, 3, 0 -> 7 chips split 3 ways: 3, 2, 2 (odd chip to seat 2!).
        while not env4.done:
            env4.step(ACTION_CHECK_CALL)
        self.assertEqual(sum(env4.result.deltas), 0)
        self.assertEqual(env4.stacks, [50, 49, 51, 50])

    def test_random_300_multiway_hands_conservation_and_encoder(self):
        rng = random.Random(2026)
        for n_players in (2, 3, 6, 9, 10):
            env = MultiPlayerHoldemEnv(num_players=n_players, starting_stack=200, sb=1, bb=2, seed=n_players * 17)
            pids = tuple(10 + i for i in range(n_players))
            for h in range(60):
                stacks = tuple(rng.randint(15, 250) for _ in range(n_players))
                obs = env.reset(button=h % n_players, stacks=stacks, player_ids=pids)
                steps = 0
                while not env.done:
                    self.assertEqual(sum(env.stacks) + env.pot, sum(stacks))
                    self.assertFalse(hasattr(obs, "deck"))
                    self.assertFalse(hasattr(obs, "opp_hole_cards"))
                    enc = encode_multi_observation(obs)
                    self.assertEqual(len(enc.single_fids), 10)
                    self.assertEqual(len(enc.dense), MULTI_DENSE_DIM)
                    self.assertTrue(1 <= len(enc.opp_ids) <= n_players - 1)
                    for fid in enc.single_fids:
                        self.assertTrue(0 <= fid < MULTI_SINGLE_VOCAB)
                    for oid in enc.opp_ids:
                        self.assertTrue(0 <= oid < OPP_VOCAB_SIZE)
                    fids, flat_o, offs, dense, mask = batch_multi_observations([enc])
                    self.assertEqual(tuple(fids.shape), (1, 10))
                    self.assertEqual(tuple(offs.shape), (1,))
                    self.assertEqual(int(flat_o.numel()), len(enc.opp_ids))

                    legal = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
                    obs, _, _ = env.step(rng.choice(legal))
                    steps += 1
                    self.assertLess(steps, 120)
                self.assertEqual(sum(env.result.deltas), 0)
                self.assertEqual(sum(env.stacks), sum(stacks))

    def test_ten_max_full_ring_positions_and_turn_order(self):
        env = MultiPlayerHoldemEnv(num_players=10, starting_stack=200, sb=1, bb=2, seed=10)
        obs = env.reset(button=0, player_ids=tuple(range(10)))
        self.assertEqual(obs.seat, 3)  # UTG acts first preflop
        expected = [POS_BTN, POS_SB, POS_BB, POS_UTG, POS_UTG1, POS_UTG2, POS_MP, POS_LJ, POS_HJ, POS_CO]
        for s, exp_pos in enumerate(expected):
            self.assertEqual(env.observe(s).position_id, exp_pos)
        self.assertEqual(len(obs.active_opponent_ids), 9)

    def test_custom_half_pot_and_arbitrary_bet_sizing(self):
        env = MultiPlayerHoldemEnv(num_players=2, starting_stack=200, sb=1, bb=2, seed=7)
        obs = env.reset(button=0, stacks=(200, 200))
        # Limp -> BB checks -> Flop pot = 4, stacks = (198, 198)
        env.step(ACTION_CHECK_CALL)
        obs, done, _ = env.step(ACTION_CHECK_CALL)
        self.assertFalse(done)
        self.assertEqual(obs.street, FLOP)
        # Build a larger pot via custom bet: bet 50% (2 chips) or custom 13 chips
        bounds = env.bet_bounds(obs.seat)
        self.assertIsNotNone(bounds)
        self.assertIn(50, [p["pct"] for p in bounds["presets"]])
        self.assertIn(100, [p["pct"] for p in bounds["presets"]])
        with self.assertRaises(ValueError):
            env.step_custom_bet(1)  # Below min bet (bb=2)
        obs2, done2, _ = env.step_custom_bet(13)  # Arbitrary custom bet!
        self.assertFalse(done2)
        self.assertEqual(obs2.to_call, 13)
        self.assertEqual(obs2.pot, 17)
        self.assertEqual(sum(env.stacks) + env.pot, 400)
        # Opponent raises to exact 37 (add 37 -> inc = 24 >= 13)
        obs3, done3, _ = env.step_custom_bet(37)
        self.assertFalse(done3)
        self.assertEqual(obs3.to_call, 24)
        self.assertEqual(sum(env.stacks) + env.pot, 400)

    def test_uncalled_bet_refund_not_marked_as_winner(self):
        # Seat 0 (30 chips): AA (wins main pot 90 -> net +60)
        # Seat 1 (200 chips): QQ (calls 30, then folds to Seat 2's raise to 80 -> net -30)
        # Seat 2 (200 chips): KK (raises to 80; loses main pot to AA, uncalled 50 refunded -> net -30, NOT a winner!)
        deck = _multi_deck(["As Ah", "Qs Qh", "Ks Kh"], "2c 7d 9h Jc 4s")
        env = MultiPlayerHoldemEnv(num_players=3, starting_stack=200, sb=1, bb=2, seed=9)
        env.reset(button=0, stacks=(30, 200, 200), deck=deck)
        env.step(ACTION_ALL_IN)        # Seat 0 shoves 30
        env.step(ACTION_CHECK_CALL)    # Seat 1 calls 30
        env.step_custom_bet(78)        # Seat 2 (BB, already posted 2) raises to 80 total
        _, done, res = env.step(ACTION_FOLD)  # Seat 1 folds -> showdown between Seat 0 (30) and Seat 2 (80)
        self.assertTrue(done)
        self.assertTrue(res.showdown)
        self.assertEqual(res.winners, (0,))
        self.assertEqual(len(res.side_pots), 1)
        self.assertEqual(res.deltas, (60, -30, -30))
        self.assertEqual(sum(res.deltas), 0)

    def test_incomplete_short_allin_does_not_reopen_raising_for_acted_players(self):
        # 4-player Flop:
        #   Seat 1 (SB, 200): bets 10 -> full bet (last_raise_size=10)
        #   Seat 2 (BB, 200): calls 10
        #   Seat 3 (CO, 15 total -> 13 left on flop): shoves 13 (incomplete raise: +3 < 10!)
        #   Seat 0 (BTN, 200, NOT acted yet): CAN still raise! If Seat 0 just calls 13:
        #   Seat 1 & Seat 2 (already acted): can ONLY Fold or Call 3 (NO raising / NO all-in!).
        deck = _multi_deck(["As Kd", "Qc Jh", "9s 9d", "8c 8h"], "2c 5d 7h 3s 4d")
        env = MultiPlayerHoldemEnv(num_players=4, starting_stack=200, sb=1, bb=2, seed=12)
        env.reset(button=0, stacks=(200, 200, 200, 15), deck=deck)
        # Preflop: Seat 3(CO) calls 2, Seat 0(BTN) calls 2, Seat 1(SB) calls 1, Seat 2(BB) checks -> Flop
        for _ in range(4):
            obs, _, _ = env.step(ACTION_CHECK_CALL)
        self.assertEqual(obs.street, FLOP)
        self.assertEqual(obs.seat, 1)
        env.step_custom_bet(10)              # Seat 1 bets 10
        env.step(ACTION_CHECK_CALL)          # Seat 2 calls 10
        obs_btn, _, _ = env.step(ACTION_ALL_IN)  # Seat 3 shoves remaining 13 (+3 < 10 incomplete raise!)
        # Seat 0 (BTN) has NOT acted yet -> raising IS legal!
        self.assertEqual(obs_btn.seat, 0)
        self.assertIsNotNone(env.bet_bounds(0))
        self.assertTrue(obs_btn.legal_mask[ACTION_ALL_IN])
        # Seat 0 chooses to just Call 13 -> back to Seat 1 who ALREADY acted!
        obs_sb, _, _ = env.step(ACTION_CHECK_CALL)
        self.assertEqual(obs_sb.seat, 1)
        self.assertEqual(obs_sb.to_call, 3)
        self.assertIsNone(env.bet_bounds(1))
        self.assertEqual(obs_sb.legal_mask, (True, True, False, False, False, False))
        # Seat 1 calls 3 -> Seat 2 also ALREADY acted, so ONLY Fold or Call 3!
        obs_bb, _, _ = env.step(ACTION_CHECK_CALL)
        self.assertEqual(obs_bb.seat, 2)
        self.assertIsNone(env.bet_bounds(2))
        self.assertEqual(obs_bb.legal_mask, (True, True, False, False, False, False))
