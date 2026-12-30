"""RecSys-style multi-slot sparse FID + dense feature encoder for Hold'em Observations.

Shared verbatim between training and serving to eliminate train/serving skew.
All card/board features are strictly suit-isomorphic (e.g. As Ks on Qs 7s 2d
produces the exact same FIDs and dense values as Ah Kh on Qh 7h 2c).
"""

from collections import Counter
from dataclasses import dataclass

from poker_ai.engine.cards import (
    FLUSH,
    FOUR_OF_A_KIND,
    FULL_HOUSE,
    HIGH_CARD,
    ONE_PAIR,
    PREFLOP_KEY_TO_ID,
    STRAIGHT,
    STRAIGHT_FLUSH,
    THREE_OF_A_KIND,
    TWO_PAIR,
    canonical_preflop_key,
    evaluate_hand,
    rank_of,
    suit_of,
)
from poker_ai.engine.holdem import (
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_150,
    ACTION_ALL_IN,
    PREFLOP,
    RIVER,
)


RAISE_ACTIONS = {ACTION_BET_33, ACTION_BET_75, ACTION_BET_150, ACTION_ALL_IN}

# Ordered slot schema: (slot_name, vocab_size).
SLOT_SPEC = (
    ("preflop_hand", 169),       # 169 suit-invariant starting hands
    ("street", 4),               # 0=Preflop, 1=Flop, 2=Turn, 3=River
    ("position", 2),             # 0=BB/OOP, 1=BTN/SB/IP
    ("made_hand", 13),           # Refined made-hand strength bucket
    ("draw", 6),                 # Flush / straight / combo draw structure
    ("board_texture", 8),        # Dry / wet / paired / monotone board texture
    ("spr_bucket", 5),           # Effective stack-to-pot ratio bucket
    ("pot_bb_bucket", 5),        # Pot size measured in big blinds
    ("facing_bet_bucket", 6),    # Opponent bet size relative to pot
    ("aggression_bucket", 7),    # Street/hand betting sequence pattern
    ("opponent_id", 64),         # Opponent identity slot for personalized exploitation
)

SLOT_NAMES = tuple(name for name, _ in SLOT_SPEC)
SLOT_VOCAB_SIZES = dict(SLOT_SPEC)


def _build_slot_offsets():
    offsets = {}
    cursor = 0
    for name, size in SLOT_SPEC:
        offsets[name] = cursor
        cursor += size
    return offsets, cursor


SLOT_OFFSETS, TOTAL_SPARSE_VOCAB = _build_slot_offsets()

DENSE_FEATURE_NAMES = (
    "pot_odds",
    "bet_to_pot",
    "spr_scaled",
    "pot_bb_scaled",
    "my_stack_bb_scaled",
    "opp_stack_bb_scaled",
    "raises_this_street_scaled",
    "hand_strength_norm",
)
DENSE_DIM = len(DENSE_FEATURE_NAMES)


@dataclass(frozen=True)
class EncodedObservation:
    slot_fids: dict      # {slot_name: local_id}
    global_fids: tuple   # length len(SLOT_SPEC), IDs in [0, TOTAL_SPARSE_VOCAB)
    dense: tuple         # length DENSE_DIM, floats in [0, 1]
    legal_mask: tuple    # length 6, bools


def _made_hand_bucket(hole_cards, board):
    if not board:
        return 0
    score = evaluate_hand(hole_cards + board)
    cat = score[0]
    if cat == HIGH_CARD:
        return 1
    if cat == ONE_PAIR:
        pair_rank = score[1]
        board_ranks = sorted((rank_of(c) for c in board), reverse=True)
        hole_ranks = sorted((rank_of(c) for c in hole_cards), reverse=True)
        if hole_ranks[0] == hole_ranks[1] and pair_rank > board_ranks[0]:
            return 6  # Overpair
        if pair_rank >= board_ranks[0]:
            # Top pair: distinguish strong kicker (J+ or Ace) vs weak kicker.
            kicker = hole_ranks[1] if hole_ranks[0] == pair_rank else hole_ranks[0]
            return 5 if kicker >= 9 else 4
        if len(board_ranks) >= 2 and pair_rank >= board_ranks[1]:
            return 3  # Middle pair
        return 2      # Underpair / low pair
    if cat == TWO_PAIR:
        return 7
    if cat == THREE_OF_A_KIND:
        return 8
    if cat == STRAIGHT:
        return 9
    if cat == FLUSH:
        return 10
    if cat == FULL_HOUSE:
        return 11
    return 12  # Quads or Straight Flush


def _draw_bucket(hole_cards, board):
    # No draws preflop or on the river (no cards left to deal).
    if len(board) not in (3, 4):
        return 0
    all_cards = hole_cards + board
    score = evaluate_hand(all_cards)

    # Flush draw: 4 cards of the same suit, not already a made flush.
    flush_draw = 0
    if score[0] < FLUSH:
        suit_counts = Counter(suit_of(c) for c in all_cards)
        for s, cnt in suit_counts.items():
            if cnt == 4 and any(suit_of(c) == s for c in hole_cards):
                hole_s_ranks = [rank_of(c) for c in hole_cards if suit_of(c) == s]
                board_has_ace_s = any(suit_of(c) == s and rank_of(c) == 12 for c in board)
                is_nut = (12 in hole_s_ranks) or (board_has_ace_s and 11 in hole_s_ranks)
                flush_draw = 2 if is_nut else 1
                break

    # Straight draw: count how many unseen ranks would complete a 5-card straight.
    straight_draw = 0
    if score[0] < STRAIGHT:
        present = {rank_of(c) for c in all_cards}
        completing_ranks = 0
        for r in range(13):
            if r in present:
                continue
            cand = present | {r}
            # Check standard 5-rank windows plus wheel A-2-3-4-5.
            has_st = ({12, 0, 1, 2, 3} <= cand) or any(
                all((lo + d) in cand for d in range(5)) for lo in range(9)
            )
            if has_st:
                completing_ranks += 1
        if completing_ranks >= 2:
            straight_draw = 2  # Open-ended / double-belly-buster (8+ outs)
        elif completing_ranks == 1:
            straight_draw = 1  # Gutshot (4 outs)

    if flush_draw > 0 and straight_draw > 0:
        return 5  # Combo draw
    if flush_draw == 2:
        return 4  # Nut flush draw
    if flush_draw == 1:
        return 3  # Non-nut flush draw
    if straight_draw == 2:
        return 2  # Open-ended straight draw
    if straight_draw == 1:
        return 1  # Gutshot
    return 0


def _board_texture_bucket(board):
    if not board:
        return 0
    ranks = sorted(rank_of(c) for c in board)
    suit_counts = Counter(suit_of(c) for c in board)
    max_suit = max(suit_counts.values())
    is_paired = len(set(ranks)) < len(ranks)
    if is_paired:
        return 7 if max_suit >= 2 else 6
    if max_suit >= 3:
        return 5  # Monotone / flush-possible
    # Connected if any 3 distinct board ranks fit within a 5-rank window (including wheel).
    uniq = set(ranks)
    connected = len(uniq & {12, 0, 1, 2, 3}) >= 3 or any(
        sum(1 for d in range(5) if (lo + d) in uniq) >= 3 for lo in range(9)
    )
    if max_suit == 2:
        return 4 if connected else 3
    return 2 if connected else 1


def _bucket_spr(spr):
    if spr < 1.0:
        return 0
    if spr < 2.5:
        return 1
    if spr < 6.0:
        return 2
    if spr < 12.0:
        return 3
    return 4


def _bucket_pot_bb(pot_bb):
    if pot_bb < 5.0:
        return 0
    if pot_bb < 12.0:
        return 1
    if pot_bb < 25.0:
        return 2
    if pot_bb < 60.0:
        return 3
    return 4


def _bucket_facing_bet(obs):
    if obs.to_call == 0:
        return 0
    if obs.opp_stack == 0:
        return 5
    base_pot = max(1.0, float(obs.pot - obs.to_call))
    ratio = obs.to_call / base_pot
    if ratio <= 0.40:
        return 1
    if ratio <= 0.85:
        return 2
    if ratio <= 1.35:
        return 3
    return 4


def _bucket_aggression(obs):
    street_records = [r for r in obs.history if r.street == obs.street]
    street_raises = sum(1 for r in street_records if r.action in RAISE_ACTIONS)
    total_raises = sum(1 for r in obs.history if r.action in RAISE_ACTIONS)
    if not street_records:
        return 5 if total_raises >= 2 else 0
    if street_raises == 0:
        return 1 if obs.to_call == 0 else 6
    if street_raises == 1:
        return 2
    if street_raises == 2:
        return 3
    return 4


def _hand_strength_norm(hole_cards, board):
    """Fast deterministic, suit-isomorphic strength proxy in [0, 1]."""
    if not board:
        r1, r2 = sorted((rank_of(c) for c in hole_cards), reverse=True)
        suited = suit_of(hole_cards[0]) == suit_of(hole_cards[1])
        # Smooth normalized preflop strength heuristic (AA ~ 1.0, 72o ~ 0.1).
        base = (r1 * 1.4 + r2 * 0.8) / (12 * 2.2)
        if r1 == r2:
            base = min(1.0, 0.48 + (r1 / 12.0) * 0.52)
        else:
            gap_penalty = min(r1 - r2 - 1, 4) * 0.035
            base = base + (0.06 if suited else 0.0) - gap_penalty
        return max(0.0, min(1.0, base))

    score = evaluate_hand(hole_cards + board)
    cat = score[0]
    sub = score[1] / 12.0
    return max(0.0, min(1.0, (cat + 0.85 * sub) / 9.0))


def encode_observation(obs):
    """Convert a player-local Observation into sparse FIDs + dense floats + legal mask."""
    eff_stack = float(min(obs.my_stack, obs.opp_stack))
    pot = max(1.0, float(obs.pot))
    bb = max(1.0, float(obs.bb))
    spr = eff_stack / pot
    pot_bb = obs.pot / bb

    preflop_id = PREFLOP_KEY_TO_ID[canonical_preflop_key(obs.hole_cards)]
    street_raises = sum(
        1 for r in obs.history if r.street == obs.street and r.action in RAISE_ACTIONS
    )

    slot_fids = {
        "preflop_hand": preflop_id,
        "street": obs.street,
        "position": 1 if obs.is_button else 0,
        "made_hand": _made_hand_bucket(obs.hole_cards, obs.board),
        "draw": _draw_bucket(obs.hole_cards, obs.board),
        "board_texture": _board_texture_bucket(obs.board),
        "spr_bucket": _bucket_spr(spr),
        "pot_bb_bucket": _bucket_pot_bb(pot_bb),
        "facing_bet_bucket": _bucket_facing_bet(obs),
        "aggression_bucket": _bucket_aggression(obs),
        "opponent_id": int(obs.opponent_id) % SLOT_VOCAB_SIZES["opponent_id"],
    }
    global_fids = tuple(SLOT_OFFSETS[name] + slot_fids[name] for name in SLOT_NAMES)

    pot_odds = (obs.to_call / (obs.pot + obs.to_call)) if obs.to_call > 0 else 0.0
    base_pot = max(1.0, float(obs.pot - obs.to_call))
    bet_to_pot = min(obs.to_call / base_pot, 3.0) / 3.0 if obs.to_call > 0 else 0.0

    dense = (
        pot_odds,
        bet_to_pot,
        min(spr, 20.0) / 20.0,
        min(pot_bb, 100.0) / 100.0,
        min(obs.my_stack / bb, 200.0) / 200.0,
        min(obs.opp_stack / bb, 200.0) / 200.0,
        min(street_raises, 4) / 4.0,
        _hand_strength_norm(obs.hole_cards, obs.board),
    )

    return EncodedObservation(
        slot_fids=slot_fids,
        global_fids=global_fids,
        dense=dense,
        legal_mask=obs.legal_mask,
    )
