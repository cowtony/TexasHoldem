"""Multi-player (2..10 seats) Sparse + Variable-Length Opponent Attention + Dense encoder.

Produces:
  - `single_fids`: 10 single-value global FIDs in `[0, MULTI_SINGLE_VOCAB)`
  - `opp_ids`: variable-length tuple (1..9) of active opponent IDs for `nn.EmbeddingBag`
  - `opp_seat_ids / opp_seat_states / opp_valid_mask`: padded 9-slot clockwise opponent arrays for DIN Attention
  - `dense`: 9 normalized floats in `[0, 1]`
  - `legal_mask`: 6 bools
"""

from dataclasses import dataclass
import torch

from poker_ai.engine.cards import PREFLOP_KEY_TO_ID, canonical_preflop_key
from poker_ai.features.state_encoder import (
    RAISE_ACTIONS,
    _board_texture_bucket,
    _bucket_pot_bb,
    _bucket_spr,
    _draw_bucket,
    _hand_strength_norm,
    _made_hand_bucket,
)


OPP_VOCAB_SIZE = 64
MAX_OPPS = 9

# Per-opponent live status inside the current hand (for DIN Target Attention keys/values).
OPP_STATE_FOLDED = 0
OPP_STATE_WAITING = 1
OPP_STATE_PASSIVE = 2        # Checked or called on current street
OPP_STATE_RAISED_EARLIER = 3 # Raised on an earlier street
OPP_STATE_LAST_AGGRESSOR = 4 # Most recent bettor/raiser in the hand
OPP_STATE_ALL_IN = 5         # Live and all-in
OPP_STATE_VOCAB = 6

MULTI_SINGLE_SLOT_SPEC = (
    ("preflop_hand", 169),
    ("street", 4),
    ("position", 10),           # SB, BB, UTG, UTG+1, UTG+2, MP, LJ, HJ, CO, BTN
    ("made_hand", 13),
    ("draw", 6),
    ("board_texture", 8),
    ("spr_bucket", 5),
    ("pot_bb_bucket", 5),
    ("facing_bet_bucket", 6),
    ("players_in_pot", 9),      # 2..10 active players -> 0..8
)

MULTI_SINGLE_SLOT_NAMES = tuple(name for name, _ in MULTI_SINGLE_SLOT_SPEC)
MULTI_SINGLE_VOCAB_SIZES = dict(MULTI_SINGLE_SLOT_SPEC)


def _build_offsets():
    offsets = {}
    cursor = 0
    for name, size in MULTI_SINGLE_SLOT_SPEC:
        offsets[name] = cursor
        cursor += size
    return offsets, cursor


MULTI_SLOT_OFFSETS, MULTI_SINGLE_VOCAB = _build_offsets()

MULTI_DENSE_NAMES = (
    "pot_odds",
    "bet_to_pot",
    "spr_scaled",
    "pot_bb_scaled",
    "my_stack_bb_scaled",
    "eff_opp_stack_bb_scaled",
    "raises_this_street_scaled",
    "hand_strength_norm",
    "active_opponents_scaled",  # (num_active_players - 1) / 9.0
)
MULTI_DENSE_DIM = len(MULTI_DENSE_NAMES)


@dataclass(frozen=True)
class EncodedMultiObservation:
    single_fids: tuple          # length 10, ints in [0, MULTI_SINGLE_VOCAB)
    opp_ids: tuple              # variable length 1..9, ints in [0, OPP_VOCAB_SIZE)
    dense: tuple                # length 9, floats in [0, 1]
    legal_mask: tuple           # length 6, bools
    # Padded 9-seat opponent arrays for DIN Target Attention (clockwise from hero seat):
    opp_seat_ids: tuple = (0,) * MAX_OPPS
    opp_seat_states: tuple = (0,) * MAX_OPPS
    opp_valid_mask: tuple = (True,) + (False,) * (MAX_OPPS - 1)


def _bucket_facing_bet_multi(obs):
    if obs.to_call == 0:
        return 0
    if obs.max_opp_stack == 0:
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


def _build_opponent_attention_slots(obs):
    """Build clockwise padded 9-opponent `(ids, states, valid_mask)` for DIN Attention."""
    n = obs.num_players
    hero = obs.seat

    last_aggressor = None
    raised_earlier = set()
    acted_current = set()
    for rec in obs.history:
        if rec.action in RAISE_ACTIONS:
            last_aggressor = rec.player
            if rec.street < obs.street:
                raised_earlier.add(rec.player)
        if rec.street == obs.street:
            acted_current.add(rec.player)

    # Map non-folded seats clockwise from hero into slots 0..n-2; pad remaining up to MAX_OPPS (9).
    opp_seats = [(hero + offset) % n for offset in range(1, n)]
    # Map active_opponent_ids back to live non-folded seats in seat-index order.
    live_opps_in_order = [s for s in range(n) if s != hero and not obs.all_folded[s]]
    seat_to_oid = dict(zip(live_opps_in_order, obs.active_opponent_ids))

    ids = []
    states = []
    valid = []
    for s in opp_seats:
        if obs.all_folded[s]:
            ids.append(0)
            states.append(OPP_STATE_FOLDED)
            valid.append(False)
        else:
            ids.append(int(seat_to_oid.get(s, 0)) % OPP_VOCAB_SIZE)
            if obs.all_stacks[s] == 0:
                st = OPP_STATE_ALL_IN
            elif s == last_aggressor:
                st = OPP_STATE_LAST_AGGRESSOR
            elif s in raised_earlier:
                st = OPP_STATE_RAISED_EARLIER
            elif s in acted_current:
                st = OPP_STATE_PASSIVE
            else:
                st = OPP_STATE_WAITING
            states.append(st)
            valid.append(True)

    while len(ids) < MAX_OPPS:
        ids.append(0)
        states.append(OPP_STATE_FOLDED)
        valid.append(False)

    # Safety fallback: guarantee at least one valid slot so softmax never divides by 0.
    if not any(valid):
        valid[0] = True
        states[0] = OPP_STATE_WAITING

    return tuple(ids), tuple(states), tuple(valid)


def encode_multi_observation(obs):
    """Convert a `MultiObservation` into fixed single FIDs + variable-length `opp_ids` + dense."""
    eff_stack = float(min(obs.my_stack, obs.max_opp_stack))
    pot = max(1.0, float(obs.pot))
    bb = max(1.0, float(obs.bb))
    spr = eff_stack / pot
    pot_bb = obs.pot / bb

    preflop_id = PREFLOP_KEY_TO_ID[canonical_preflop_key(obs.hole_cards)]
    street_raises = sum(
        1 for r in obs.history if r.street == obs.street and r.action in RAISE_ACTIONS
    )
    players_bucket = max(0, min(MAX_OPPS - 1, int(obs.num_active_players) - 2))

    local = {
        "preflop_hand": preflop_id,
        "street": obs.street,
        "position": obs.position_id,
        "made_hand": _made_hand_bucket(obs.hole_cards, obs.board),
        "draw": _draw_bucket(obs.hole_cards, obs.board),
        "board_texture": _board_texture_bucket(obs.board),
        "spr_bucket": _bucket_spr(spr),
        "pot_bb_bucket": _bucket_pot_bb(pot_bb),
        "facing_bet_bucket": _bucket_facing_bet_multi(obs),
        "players_in_pot": players_bucket,
    }
    single_fids = tuple(MULTI_SLOT_OFFSETS[k] + local[k] for k in MULTI_SINGLE_SLOT_NAMES)
    opp_ids = tuple(int(oid) % OPP_VOCAB_SIZE for oid in obs.active_opponent_ids) or (0,)
    opp_seat_ids, opp_seat_states, opp_valid_mask = _build_opponent_attention_slots(obs)

    pot_odds = (obs.to_call / (obs.pot + obs.to_call)) if obs.to_call > 0 else 0.0
    base_pot = max(1.0, float(obs.pot - obs.to_call))
    bet_to_pot = min(obs.to_call / base_pot, 3.0) / 3.0 if obs.to_call > 0 else 0.0

    dense = (
        pot_odds,
        bet_to_pot,
        min(spr, 20.0) / 20.0,
        min(pot_bb, 100.0) / 100.0,
        min(obs.my_stack / bb, 200.0) / 200.0,
        min(obs.max_opp_stack / bb, 200.0) / 200.0,
        min(street_raises, 4) / 4.0,
        _hand_strength_norm(obs.hole_cards, obs.board),
        min(max(obs.num_active_players - 1, 0), MAX_OPPS) / float(MAX_OPPS),
    )
    return EncodedMultiObservation(
        single_fids=single_fids,
        opp_ids=opp_ids,
        dense=dense,
        legal_mask=obs.legal_mask,
        opp_seat_ids=opp_seat_ids,
        opp_seat_states=opp_seat_states,
        opp_valid_mask=opp_valid_mask,
    )


def batch_multi_observations(encoded_list, device="cpu"):
    """Pack a batch of `EncodedMultiObservation` into PyTorch tensors including EmbeddingBag offsets.

    Returns `(single_fids [B, 10], opp_flat_ids [TotalOpps], opp_offsets [B], dense [B, 9], mask [B, 6])`.
    """
    if not encoded_list:
        raise ValueError("encoded_list must be non-empty")
    single_fids = torch.tensor([e.single_fids for e in encoded_list], dtype=torch.long, device=device)
    flat_opps = []
    offsets = []
    for e in encoded_list:
        offsets.append(len(flat_opps))
        flat_opps.extend(e.opp_ids)
    opp_flat_ids = torch.tensor(flat_opps, dtype=torch.long, device=device)
    opp_offsets = torch.tensor(offsets, dtype=torch.long, device=device)
    dense = torch.tensor([e.dense for e in encoded_list], dtype=torch.float32, device=device)
    mask = torch.tensor([e.legal_mask for e in encoded_list], dtype=torch.bool, device=device)
    return single_fids, opp_flat_ids, opp_offsets, dense, mask


def batch_attention_observations(encoded_list, device="cpu"):
    """Pack a batch for DIN Target Attention 6-Max network.

    Returns `(single_fids [B, 10], opp_seat_ids [B, 5], opp_seat_states [B, 5],
              opp_valid_mask [B, 5], dense [B, 9], legal_mask [B, 6])`.
    """
    if not encoded_list:
        raise ValueError("encoded_list must be non-empty")
    single_fids = torch.tensor([e.single_fids for e in encoded_list], dtype=torch.long, device=device)
    opp_seat_ids = torch.tensor([e.opp_seat_ids for e in encoded_list], dtype=torch.long, device=device)
    opp_seat_states = torch.tensor([e.opp_seat_states for e in encoded_list], dtype=torch.long, device=device)
    opp_valid_mask = torch.tensor([e.opp_valid_mask for e in encoded_list], dtype=torch.bool, device=device)
    dense = torch.tensor([e.dense for e in encoded_list], dtype=torch.float32, device=device)
    legal_mask = torch.tensor([e.legal_mask for e in encoded_list], dtype=torch.bool, device=device)
    return single_fids, opp_seat_ids, opp_seat_states, opp_valid_mask, dense, legal_mask
