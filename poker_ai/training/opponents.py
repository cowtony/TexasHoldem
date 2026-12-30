"""Deterministic scripted baseline opponents with distinct exploitable styles.

Used both as fixed evaluation benchmarks (BB/100) and as a multi-personality
training pool to verify opponent-conditioned exploitation via `opponent_id`.
"""

import random

from poker_ai.engine.holdem import (
    ACTION_ALL_IN,
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_150,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    NUM_ACTIONS,
)
from poker_ai.features.state_encoder import encode_observation
from poker_ai.features.multi_state_encoder import (
    MULTI_SLOT_OFFSETS,
    encode_multi_observation,
)


OPP_UNKNOWN = 0   # 通用匿名对手先验（用于 Mirror Self-Play 与新真人开局底座）
OPP_RANDOM = 10   # 随机鱼：在所有合法动作中均匀随机选择
OPP_STATION = 11  # 跟注站（Calling Station）：极少弃牌、几乎不诈唬，强牌才下注
OPP_NIT = 12      # 紧弱（Tight Nit）：非强牌面对下注大概率直接弃牌
OPP_MANIAC = 13   # 疯子（Maniac）：无视牌力，高频激进加注 / 全下
OPP_TAG = 14      # 紧凶（TAG）：结合牌力、听牌和底池赔率的稳健启发式基线
OPP_LAG = 15      # 松凶偷盲（LAG）：单挑高频翻前开池加注与翻后持续下注，专门惩罚过度弃牌


def _pick_first_legal(mask, candidates):
    for act in candidates:
        if mask[act]:
            return act
    for act in range(NUM_ACTIONS):
        if mask[act]:
            return act
    raise ValueError("No legal action in mask")


class ScriptedBot:
    """Callable opponent policy taking `(obs, rng)` and returning a legal action id."""

    def __init__(self, name, opponent_id):
        self.name = name
        self.opponent_id = opponent_id

    def __call__(self, obs, rng):
        raise NotImplementedError


class RandomBot(ScriptedBot):
    def __init__(self):
        super().__init__("random", OPP_RANDOM)

    def __call__(self, obs, rng):
        legal = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
        return rng.choice(legal)


class CallingStationBot(ScriptedBot):
    """Rarely folds, rarely bluffs; calls almost anything, bets only very strong hands."""

    def __init__(self):
        super().__init__("calling_station", OPP_STATION)

    def __call__(self, obs, rng):
        enc = encode_observation(obs)
        strength = enc.dense[7]  # hand_strength_norm
        mask = obs.legal_mask
        if obs.to_call > 0:
            # Only folds absolute trash facing huge overbets/all-ins 15% of the time.
            if strength < 0.22 and enc.dense[1] > 0.5 and rng.random() < 0.15 and mask[ACTION_FOLD]:
                return ACTION_FOLD
            return ACTION_CHECK_CALL
        if strength > 0.72 and rng.random() < 0.65:
            return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
        return ACTION_CHECK_CALL


class TightNitBot(ScriptedBot):
    """Folds aggressively to pressure unless holding a strong hand."""

    def __init__(self):
        super().__init__("tight_nit", OPP_NIT)

    def __call__(self, obs, rng):
        enc = encode_observation(obs)
        strength = enc.dense[7]
        made = enc.slot_fids["made_hand"]
        mask = obs.legal_mask
        strong = (obs.street == 0 and strength >= 0.68) or (obs.street > 0 and made >= 5)
        if obs.to_call > 0:
            if strong:
                if strength >= 0.82 and rng.random() < 0.6:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
                return ACTION_CHECK_CALL
            # Over-folds even to small bets when not strong.
            if mask[ACTION_FOLD] and rng.random() < 0.90:
                return ACTION_FOLD
            return ACTION_CHECK_CALL
        if strong and rng.random() < 0.80:
            return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
        return ACTION_CHECK_CALL


class ManiacBot(ScriptedBot):
    """Hyper-aggressive raises and shoves regardless of hand strength."""

    def __init__(self):
        super().__init__("maniac", OPP_MANIAC)

    def __call__(self, obs, rng):
        mask = obs.legal_mask
        roll = rng.random()
        if roll < 0.70:
            return _pick_first_legal(mask, (ACTION_BET_150, ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
        if roll < 0.92:
            return ACTION_CHECK_CALL
        return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))


class TAGBot(ScriptedBot):
    """Solid Tight-Aggressive heuristic benchmark."""

    def __init__(self):
        super().__init__("tag", OPP_TAG)

    def __call__(self, obs, rng):
        enc = encode_observation(obs)
        strength = enc.dense[7]
        pot_odds = enc.dense[0]
        made = enc.slot_fids["made_hand"]
        draw = enc.slot_fids["draw"]
        mask = obs.legal_mask

        if obs.street == 0:
            if obs.to_call > 0:
                if strength >= 0.65:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
                if strength >= 0.42 and pot_odds < 0.30:
                    return ACTION_CHECK_CALL
                return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
            if strength >= 0.58:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
            return ACTION_CHECK_CALL

        # Postflop decision based on made hand, draws, and pot odds.
        strong_made = made >= 5
        medium_made = made in (3, 4)
        good_draw = draw in (2, 3, 4, 5)

        if obs.to_call > 0:
            if strong_made:
                if made >= 7 and rng.random() < 0.65:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
                return ACTION_CHECK_CALL
            if (medium_made or good_draw) and pot_odds <= 0.34:
                return ACTION_CHECK_CALL
            return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))

        if strong_made:
            return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
        if good_draw and rng.random() < 0.55:
            return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
        if rng.random() < 0.12:
            return _pick_first_legal(mask, (ACTION_BET_33, ACTION_CHECK_CALL))
        return ACTION_CHECK_CALL


class LAGBot(ScriptedBot):
    """Loose-Aggressive Heads-Up stealer that relentlessly punishes over-folding."""

    def __init__(self):
        super().__init__("lag_stealer", OPP_LAG)

    def __call__(self, obs, rng):
        enc = encode_observation(obs)
        strength = enc.dense[7]
        pot_odds = enc.dense[0]
        made = enc.slot_fids["made_hand"]
        draw = enc.slot_fids["draw"]
        mask = obs.legal_mask

        if obs.street == 0:
            if obs.to_call > 0:
                if obs.is_button and obs.to_call == obs.bb - 1:
                    if strength >= 0.30 or rng.random() < 0.45:
                        return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
                    return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
                if strength >= 0.56 or (strength >= 0.38 and rng.random() < 0.25):
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_150, ACTION_CHECK_CALL))
                if strength >= 0.30 and pot_odds <= 0.36:
                    return ACTION_CHECK_CALL
                return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
            if strength >= 0.42 or rng.random() < 0.35:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
            return ACTION_CHECK_CALL

        strong_made = made >= 4
        good_draw = draw in (2, 3, 4, 5)
        if obs.to_call > 0:
            if made >= 6:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
            if (strong_made or good_draw) and pot_odds <= 0.42:
                if rng.random() < 0.30:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_CHECK_CALL))
                return ACTION_CHECK_CALL
            if made >= 2 and pot_odds <= 0.28 and rng.random() < 0.55:
                return ACTION_CHECK_CALL
            return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))

        if strong_made or good_draw:
            return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
        if rng.random() < 0.48:
            return _pick_first_legal(mask, (ACTION_BET_33, ACTION_BET_75, ACTION_CHECK_CALL))
        return ACTION_CHECK_CALL


def make_baseline_pool():
    return [
        RandomBot(),
        CallingStationBot(),
        TightNitBot(),
        ManiacBot(),
        TAGBot(),
        LAGBot(),
    ]


class MultiArchetypeBot:
    """2..10-player compatible heuristic personalities (Nit / Station / Maniac / TAG / LAG)."""

    def __init__(self, style, name, opponent_id):
        self.style = style
        self.name = name
        self.opponent_id = int(opponent_id)

    def __call__(self, obs, rng):
        enc = encode_multi_observation(obs)
        strength = enc.dense[7]
        pot_odds = enc.dense[0]
        made = enc.single_fids[3] - MULTI_SLOT_OFFSETS["made_hand"]
        draw = enc.single_fids[4] - MULTI_SLOT_OFFSETS["draw"]
        mask = obs.legal_mask

        if self.style == "station":
            if obs.to_call > 0:
                if strength < 0.20 and enc.dense[1] > 0.55 and rng.random() < 0.18 and mask[ACTION_FOLD]:
                    return ACTION_FOLD
                return ACTION_CHECK_CALL
            if strength > 0.72 and rng.random() < 0.60:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
            return ACTION_CHECK_CALL

        if self.style == "nit":
            strong = (obs.street == 0 and strength >= 0.70) or (obs.street > 0 and made >= 5)
            if obs.to_call > 0:
                if strong:
                    if strength >= 0.84 and rng.random() < 0.55:
                        return _pick_first_legal(mask, (ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
                    return ACTION_CHECK_CALL
                return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
            if strong and rng.random() < 0.78:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
            return ACTION_CHECK_CALL

        if self.style == "maniac":
            roll = rng.random()
            if roll < 0.62:
                return _pick_first_legal(mask, (ACTION_BET_150, ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
            if roll < 0.88:
                return ACTION_CHECK_CALL
            return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))

        if self.style == "lag":
            if obs.street == 0:
                if obs.to_call > 0:
                    if strength >= 0.56 or (strength >= 0.36 and rng.random() < 0.25):
                        return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
                    if strength >= 0.32 and pot_odds <= 0.32:
                        return ACTION_CHECK_CALL
                    return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
                if strength >= 0.44 or rng.random() < 0.32:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
                return ACTION_CHECK_CALL
            strong_made = made >= 4
            good_draw = draw in (2, 3, 4, 5)
            if obs.to_call > 0:
                if made >= 6:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
                if (strong_made or good_draw) and pot_odds <= 0.38:
                    return ACTION_CHECK_CALL
                return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
            if strong_made or good_draw or rng.random() < 0.38:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
            return ACTION_CHECK_CALL

        # Default: TAG (Tight-Aggressive solid multi-way baseline)
        if obs.street == 0:
            if obs.to_call > 0:
                if strength >= 0.66:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
                if strength >= 0.46 and pot_odds <= 0.28:
                    return ACTION_CHECK_CALL
                return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
            if strength >= 0.58:
                return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_CHECK_CALL))
            return ACTION_CHECK_CALL
        strong_made = made >= 5
        good_draw = draw in (2, 3, 4, 5)
        if obs.to_call > 0:
            if strong_made:
                if made >= 7 and rng.random() < 0.60:
                    return _pick_first_legal(mask, (ACTION_BET_75, ACTION_ALL_IN, ACTION_CHECK_CALL))
                return ACTION_CHECK_CALL
            if (made == 4 or good_draw) and pot_odds <= 0.30:
                return ACTION_CHECK_CALL
            return _pick_first_legal(mask, (ACTION_FOLD, ACTION_CHECK_CALL))
        if strong_made or (good_draw and rng.random() < 0.50):
            return _pick_first_legal(mask, (ACTION_BET_75, ACTION_BET_33, ACTION_ALL_IN))
        return ACTION_CHECK_CALL
