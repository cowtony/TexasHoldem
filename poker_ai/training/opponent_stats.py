"""Zero-peeking online EMA opponent behavior profile tracker.

Tracks only legally public actions (VPIP, fold-to-bet, aggression, and
showdown bluff rate) with exponential decay so style shifts are detected quickly.
"""

import json
from pathlib import Path

from poker_ai.engine.cards import ONE_PAIR, evaluate_hand
from poker_ai.engine.holdem import (
    ACTION_ALL_IN,
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_150,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    PREFLOP,
)


AGGRESSIVE_ACTIONS = {ACTION_BET_33, ACTION_BET_75, ACTION_BET_150, ACTION_ALL_IN}


class OpponentProfile:
    """Exponential-moving-average stats for one human/bot opponent."""

    def __init__(self, name="player", decay=0.92):
        self.name = str(name)
        self.decay = float(decay)
        self.hands = 0
        self.net_bb = 0.0
        self.stats = {
            "vpip": {"ema": 0.40, "n": 0},
            "fold_to_bet": {"ema": 0.45, "n": 0},
            "aggression": {"ema": 0.30, "n": 0},
            "showdown_bluff": {"ema": 0.25, "n": 0},
        }

    def _update_ema(self, key, value):
        entry = self.stats[key]
        n = entry["n"] + 1
        # Faster alpha on early samples, floors at (1 - decay) for continuous drift tracking.
        alpha = max(1.0 - self.decay, 1.0 / (n + 2.0))
        entry["ema"] = (1.0 - alpha) * entry["ema"] + alpha * float(value)
        entry["n"] = n

    def record_hand(self, history, opp_seat, result, bb=2):
        """Update public behavioral statistics from one completed hand (zero peeking)."""
        self.hands += 1
        self.net_bb += result.deltas[opp_seat] / float(bb)

        opp_preflop_voluntary = False
        opp_bet_on_river = False
        facing_bet_flag = False
        last_street = PREFLOP

        for rec in history:
            if rec.street != last_street:
                facing_bet_flag = False
                last_street = rec.street
            if rec.player != opp_seat:
                if rec.action in AGGRESSIVE_ACTIONS:
                    facing_bet_flag = True
                continue

            # Opponent's own public action:
            if rec.street == PREFLOP and rec.action in (ACTION_CHECK_CALL, *AGGRESSIVE_ACTIONS) and rec.amount > 0:
                opp_preflop_voluntary = True
            if facing_bet_flag:
                self._update_ema("fold_to_bet", 1.0 if rec.action == ACTION_FOLD else 0.0)
                facing_bet_flag = False
            if rec.action != ACTION_FOLD:
                self._update_ema("aggression", 1.0 if rec.action in AGGRESSIVE_ACTIONS else 0.0)
            if rec.street == 3 and rec.action in AGGRESSIVE_ACTIONS:
                opp_bet_on_river = True

        self._update_ema("vpip", 1.0 if opp_preflop_voluntary else 0.0)

        # Only observe opponent hole cards if legally revealed at showdown!
        if result.showdown and opp_bet_on_river and opp_seat in result.revealed_hands:
            score = evaluate_hand(result.revealed_hands[opp_seat] + result.board)
            is_weak_bluff = score[0] < ONE_PAIR
            self._update_ema("showdown_bluff", 1.0 if is_weak_bluff else 0.0)

    def style_label(self):
        vpip = self.stats["vpip"]["ema"]
        ftb = self.stats["fold_to_bet"]["ema"]
        agg = self.stats["aggression"]["ema"]
        if self.hands < 5:
            return "观察样本不足"
        if ftb >= 0.62 and vpip <= 0.45:
            return "紧弱型 (Tight-Nit: 偏爱弃牌)"
        if ftb <= 0.28 and agg <= 0.25:
            return "跟注站 (Calling Station: 少弃少加)"
        if agg >= 0.50:
            return "激进型 (Aggressive / Maniac)"
        if vpip <= 0.45 and agg >= 0.32:
            return "紧凶型 (TAG)"
        return "平衡/松凶混合型"

    def summary_line(self):
        return (
            f"手数={self.hands} | 你的净胜={self.net_bb:+.1f}BB | "
            f"入池率(VPIP)={self.stats['vpip']['ema']:.0%} | "
            f"面注弃牌={self.stats['fold_to_bet']['ema']:.0%} | "
            f"激进度={self.stats['aggression']['ema']:.0%} | "
            f"判定={self.style_label()}"
        )

    def save(self, path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "decay": self.decay,
            "hands": self.hands,
            "net_bb": self.net_bb,
            "stats": self.stats,
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(dest)

    @classmethod
    def load(cls, path, name="player"):
        p = Path(path)
        prof = cls(name=name)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            prof.name = data.get("name", name)
            prof.decay = float(data.get("decay", 0.92))
            prof.hands = int(data.get("hands", 0))
            prof.net_bb = float(data.get("net_bb", 0.0))
            prof.stats = data.get("stats", prof.stats)
        return prof
