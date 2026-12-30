"""Zero-dependency Unified 2..10-Player Oval Web Poker Arena with live DIN Attention.

Plays Heads-Up (2P), 6-Max (6P), and Full Ring (9P/10P) seamlessly on ONE unified
`DINPokerNet` checkpoint (`checkpoints/din_unified.pt`), with an instant in-page
table-size switcher (`2 / 4 / 6 / 9 / 10` players).

Run:
  .venv/bin/python -B -m poker_ai.serving.web_arena --player mu_niu --players 6 --open
"""

import argparse
from http.server import BaseHTTPRequestHandler
import json
import math
from pathlib import Path
import random
import threading
import webbrowser
import torch
import torch.nn.functional as F

from poker_ai.engine.cards import CATEGORY_NAMES, evaluate_hand, format_card
from poker_ai.engine.holdem import ACTION_NAMES, NUM_ACTIONS, STREET_NAMES
from poker_ai.engine.multi_holdem import (
    MAX_PLAYERS,
    MultiPlayerHoldemEnv,
    POSITION_NAMES,
    seat_position_id,
)
from poker_ai.features.multi_state_encoder import (
    OPP_STATE_ALL_IN,
    OPP_STATE_FOLDED,
    OPP_STATE_LAST_AGGRESSOR,
    OPP_STATE_PASSIVE,
    OPP_STATE_RAISED_EARLIER,
    OPP_STATE_WAITING,
    batch_attention_observations,
    encode_multi_observation,
)
from poker_ai.models.din_poker_net import (
    DINOpponentAdapter,
    DINPokerNet,
    online_adapt_din_step,
)
from poker_ai.serving.web_table import bind_server, format_action_text, serialize_card
from poker_ai.training.opponent_stats import OpponentProfile
from poker_ai.training.opponents import (
    MultiArchetypeBot,
    OPP_LAG,
    OPP_MANIAC,
    OPP_NIT,
    OPP_STATION,
    OPP_TAG,
    OPP_UNKNOWN,
)


ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_UNIFIED_CKPT = ROOT / "checkpoints" / "din_unified.pt"
PROFILES_DIR = ROOT / "profiles"
HUMAN_OPP_ID = 1

OPP_STATE_LABELS = {
    OPP_STATE_FOLDED: "已弃牌",
    OPP_STATE_WAITING: "待行动",
    OPP_STATE_PASSIVE: "过牌/跟注",
    OPP_STATE_RAISED_EARLIER: "前街加注",
    OPP_STATE_LAST_AGGRESSOR: "当前进攻者",
    OPP_STATE_ALL_IN: "全下",
}

ARENA_ARCHETYPE_REFS = (
    ("generalized", "通用先验 (#0)", OPP_UNKNOWN),
    ("tag", "紧凶型 (TAG #14)", OPP_TAG),
    ("lag", "松凶偷盲 (LAG #15)", OPP_LAG),
    ("station", "跟注站 (Station #11)", OPP_STATION),
    ("nit", "紧弱型 (Nit #12)", OPP_NIT),
    ("maniac", "疯狂型 (Maniac #13)", OPP_MANIAC),
)


class ArenaSession:
    """Thread-safe unified 2..10-player table session powered by `DINPokerNet`."""

    def __init__(
        self,
        player_name="mu_niu",
        ckpt_path=DEFAULT_UNIFIED_CKPT,
        profiles_dir=PROFILES_DIR,
        mode="all-ai",
        num_players=6,
        seed=None,
    ):
        self.lock = threading.Lock()
        self.player_name = str(player_name)
        self.mode = mode
        self.seed = seed
        self.profiles_dir = Path(profiles_dir)
        self.raw_log_path = self.profiles_dir / f"{self.player_name}_raw_hands.jsonl"
        self.stats_path = self.profiles_dir / f"{self.player_name}_arena_stats.json"
        self.adapter_path = self.profiles_dir / f"{self.player_name}_arena_lora.pt"
        self.rng = random.Random(seed)
        self.adapt_every = 1
        self.adapt_window = 36

        ckpt = Path(ckpt_path)
        if ckpt.exists():
            self.din_model, self.ckpt_meta = DINPokerNet.load_checkpoint(ckpt)
            self.ckpt_name = ckpt.name
        else:
            self.din_model = DINPokerNet(emb_dim=16, hidden_dim=64)
            self.ckpt_meta = {}
            self.ckpt_name = "untrained"
        self.din_model.eval()
        self.base_opp_weights = self.din_model.opp_attn.opp_id_emb.weight.detach().clone()
        self._init_lora_adapter()

        self.profile = OpponentProfile.load(self.stats_path, name=self.player_name)
        self.bb_history = [0.0]
        self.pending_ai_steps = []
        self.current_hand_ai_steps = []
        self.last_kl = 0.0
        self.adapt_count = 0

        self.human_seat = 0
        self.starting_stack = 200
        self.session_chips = 0
        self.hand_num = 0
        self.recorded_hands = self._count_recorded()
        self._configure_table(num_players)
        self.start_hand()

    def _init_lora_adapter(self):
        """Wrap frozen `DINPokerNet` with Attention-Gated LoRA (471 trainable personal params)."""
        self.din_adapter = DINOpponentAdapter(
            self.din_model, target_opp_id=HUMAN_OPP_ID, init_opp_id=OPP_UNKNOWN
        )
        if self.adapter_path.exists():
            try:
                self.din_adapter.load_adapter(self.adapter_path)
            except Exception:
                pass
        # Differential learning rates: input-side `opp_embed` suffers gradient attenuation through
        # frozen trunk layers, so give it higher LR than the output-side LoRA residual heads.
        self.adapter_optimizer = torch.optim.Adam(
            [
                {"params": [self.din_adapter.opp_embed], "lr": 1.2e-2},
                {"params": list(self.din_adapter.policy_delta.parameters()) + list(self.din_adapter.value_delta.parameters()), "lr": 3.0e-3},
            ]
        )

    def _run_lora_adapt_locked(self):
        """KL-anchored online LoRA update of ONLY the 471 attention-gated personal parameters."""
        if not self.pending_ai_steps:
            return False
        # Rolling sliding window keeps per-hand updates smooth and low-variance.
        steps = self.pending_ai_steps[-self.adapt_window:]
        metrics = online_adapt_din_step(self.din_adapter, self.adapter_optimizer, steps, epochs=3)
        self.last_kl = round(metrics["kl"], 4)
        self.adapt_count += 1
        n_used = len(steps)
        if len(self.pending_ai_steps) > self.adapt_window * 2:
            self.pending_ai_steps = self.pending_ai_steps[-self.adapt_window:]
        self.din_adapter.save_adapter(
            self.adapter_path,
            metadata={"hands": self.profile.hands, "last_kl": self.last_kl, "adapt_count": self.adapt_count},
        )
        self.profile.save(self.stats_path)
        self.status_banner = f"已自动完成第 {self.adapt_count} 次在线 LoRA 微调（滑窗 {n_used} 条决策，KL={self.last_kl:.4f}）"
        return True

    def trigger_adapt_now(self):
        with self.lock:
            self._run_lora_adapt_locked()
            return self._state_locked(thinking_seat=None)

    def reset_profile(self):
        with self.lock:
            if self.adapter_path.exists():
                self.adapter_path.unlink()
            if self.stats_path.exists():
                self.stats_path.unlink()
            self.profile = OpponentProfile(name=self.player_name)
            self.bb_history = [0.0]
            self.session_chips = 0
            self.pending_ai_steps.clear()
            self.last_kl = 0.0
            self.adapt_count = 0
            self._init_lora_adapter()
            self.status_banner = "已重置个人画像与 LoRA 旁路（回到 #0 通用先验 + 零残差起点）"
            return self._state_locked(thinking_seat=None)

    def _embedding_insights(self):
        """Compute live cosine similarities from BOTH Human (#1) and Generalized (#0) to archetypes."""
        w_base = self.base_opp_weights
        u_human = self.din_adapter.opp_embed.detach().unsqueeze(0)
        u_gen = w_base[OPP_UNKNOWN].detach().unsqueeze(0)

        def _sims_for(u_vec):
            rows = []
            for key, label, oid in ARENA_ARCHETYPE_REFS:
                v = w_base[oid].detach().unsqueeze(0)
                cos = float(F.cosine_similarity(u_vec, v).item())
                rows.append({"key": key, "label": label, "opp_id": oid, "cosine": round(cos, 3)})
            return rows

        return {
            "human_sims": _sims_for(u_human),
            "generalized_sims": _sims_for(u_gen),
            "human_vec": [round(float(x), 3) for x in self.din_adapter.opp_embed.detach().tolist()],
            "generalized_vec": [round(float(x), 3) for x in w_base[OPP_UNKNOWN].detach().tolist()],
            "drift_l2": round(float((self.din_adapter.opp_embed.detach() - w_base[OPP_UNKNOWN]).norm().item()), 4),
            "lora_delta_norm": round(self.din_adapter.delta_norm(), 4),
            "trainable_params": sum(p.numel() for p in self.din_adapter.trainable_parameters()),
            "total_params": sum(p.numel() for p in self.din_adapter.parameters()),
            "last_kl": self.last_kl,
            "adapt_count": self.adapt_count,
            "pending_steps": len(self.pending_ai_steps),
            "adapt_every": self.adapt_every,
        }

    def _configure_table(self, num_players):
        n = int(num_players)
        if not (2 <= n <= MAX_PLAYERS):
            raise ValueError(f"num_players must be in 2..{MAX_PLAYERS}, got {num_players}")
        self.num_players = n
        self.match_stacks = [self.starting_stack] * n

        if self.mode == "all-ai":
            all_specs = [
                {"name": self.player_name, "role": "人类", "id": HUMAN_OPP_ID, "kind": "human"},
                {"name": "DIN·灵狐", "role": "DIN T=0.85", "id": OPP_UNKNOWN, "kind": "din", "temp": 0.85},
                {"name": "DIN·青冥", "role": "DIN T=0.92", "id": OPP_UNKNOWN, "kind": "din", "temp": 0.92},
                {"name": "DIN·赤霄", "role": "DIN T=1.00", "id": OPP_UNKNOWN, "kind": "din", "temp": 1.00},
                {"name": "DIN·玄武", "role": "DIN T=1.05", "id": OPP_UNKNOWN, "kind": "din", "temp": 1.05},
                {"name": "DIN·破军", "role": "DIN T=1.15", "id": OPP_UNKNOWN, "kind": "din", "temp": 1.15},
                {"name": "DIN·白泽", "role": "DIN T=0.90", "id": OPP_UNKNOWN, "kind": "din", "temp": 0.90},
                {"name": "DIN·朱雀", "role": "DIN T=1.08", "id": OPP_UNKNOWN, "kind": "din", "temp": 1.08},
                {"name": "DIN·天枢", "role": "DIN T=0.96", "id": OPP_UNKNOWN, "kind": "din", "temp": 0.96},
                {"name": "DIN·贪狼", "role": "DIN T=1.20", "id": OPP_UNKNOWN, "kind": "din", "temp": 1.20},
            ]
        else:
            all_specs = [
                {"name": self.player_name, "role": "人类", "id": HUMAN_OPP_ID, "kind": "human"},
                {"name": "DIN·灵狐", "role": "DIN-AI", "id": OPP_UNKNOWN, "kind": "din"},
                {"name": "青松", "role": "紧弱 Nit", "id": OPP_NIT, "kind": "bot", "bot": MultiArchetypeBot("nit", "青松", OPP_NIT)},
                {"name": "DIN·赤霄", "role": "DIN-AI", "id": OPP_UNKNOWN, "kind": "din"},
                {"name": "狂风", "role": "松凶 LAG", "id": OPP_LAG, "kind": "bot", "bot": MultiArchetypeBot("lag", "狂风", OPP_LAG)},
                {"name": "白露", "role": "跟注站", "id": OPP_STATION, "kind": "bot", "bot": MultiArchetypeBot("station", "白露", OPP_STATION)},
                {"name": "玄石", "role": "紧凶 TAG", "id": OPP_TAG, "kind": "bot", "bot": MultiArchetypeBot("tag", "玄石", OPP_TAG)},
                {"name": "DIN·白泽", "role": "DIN-AI", "id": OPP_UNKNOWN, "kind": "din"},
                {"name": "赤炎", "role": "疯子", "id": OPP_MANIAC, "kind": "bot", "bot": MultiArchetypeBot("maniac", "赤炎", OPP_MANIAC)},
                {"name": "DIN·贪狼", "role": "DIN-AI", "id": OPP_UNKNOWN, "kind": "din"},
            ]
        self.seat_specs = all_specs[:n]
        self.player_ids = tuple(sp["id"] for sp in self.seat_specs)
        self.env = MultiPlayerHoldemEnv(num_players=n, starting_stack=self.starting_stack, sb=1, bb=2, seed=self.seed)
        self.seat_bubbles = [None] * n
        self.hand_log = []
        self.last_din_focus = None
        self.status_banner = ""

    def set_num_players(self, num_players):
        with self.lock:
            self._configure_table(num_players)
        return self.start_hand()

    def _count_recorded(self):
        if not self.raw_log_path.exists():
            return 0
        with self.raw_log_path.open("r", encoding="utf-8") as fh:
            return sum(1 for _ in fh)

    def _append_raw_hand(self, res):
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "schema_version": 2,
            "num_players": self.num_players,
            "hand_num": self.hand_num,
            "button": self.env.button,
            "sb": self.env.sb,
            "bb": self.env.bb,
            "seats": [
                {
                    "seat": s,
                    "name": self.seat_specs[s]["name"],
                    "kind": self.seat_specs[s]["kind"],
                    "start_stack": self.env.start_stacks[s],
                    "cards": [format_card(c) for c in self.env._hole_cards[s]],
                    "delta": res.deltas[s],
                }
                for s in range(self.num_players)
            ],
            "board": [format_card(c) for c in self.env.board],
            "actions": [
                {"street": r.street, "seat": r.player, "action": r.action, "amount": r.amount}
                for r in self.env.history
            ],
            "showdown": res.showdown,
            "winners": list(res.winners),
        }
        with self.raw_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.recorded_hands += 1

    def _step_ai_seats(self, frames=None):
        while not self.env.done and self.env.current_player != self.human_seat:
            seat = self.env.current_player
            spec = self.seat_specs[seat]
            obs = self.env.observe(seat)
            if frames is not None:
                frames.append(self._state_locked(thinking_seat=seat))

            if spec["kind"] == "din":
                enc = encode_multi_observation(obs)
                temp = float(spec.get("temp", 1.0))
                action, probs, val, attn_w, lora_gate = self.din_adapter.select_action_with_attention(
                    enc, deterministic=False, temperature=temp
                )
                old_lp = float(math.log(max(probs[action], 1e-12)))
                self.current_hand_ai_steps.append((seat, enc, action, old_lp, val))
                ent = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 1e-9)
                weights_by_seat = {
                    (seat + offset) % self.num_players: round(attn_w[offset - 1], 3)
                    for offset in range(1, self.num_players)
                }
                attn_detail = []
                for offset in range(1, self.num_players):
                    s_idx = (seat + offset) % self.num_players
                    st_code = enc.opp_seat_states[offset - 1]
                    attn_detail.append(
                        {
                            "seat": s_idx,
                            "name": self.seat_specs[s_idx]["name"],
                            "state": OPP_STATE_LABELS.get(st_code, ""),
                            "weight": round(attn_w[offset - 1], 3),
                            "valid": bool(enc.opp_valid_mask[offset - 1]),
                        }
                    )
                attn_detail.sort(key=lambda r: r["weight"], reverse=True)
                self.last_din_focus = {
                    "actor_seat": seat,
                    "actor_name": spec["name"],
                    "value_bb": round(val * 10.0, 1),
                    "entropy": round(ent, 2),
                    "lora_gate": round(lora_gate, 3),
                    "weights_by_seat": weights_by_seat,
                    "attn_detail": attn_detail,
                    "probs": [
                        {"name": ACTION_NAMES[i], "prob": round(probs[i], 3), "legal": bool(obs.legal_mask[i]), "chosen": i == action}
                        for i in range(NUM_ACTIONS)
                    ],
                }
            else:
                action = spec["bot"](obs, self.rng)

            text = format_action_text(
                action,
                obs.action_amounts[action],
                obs.to_call,
                my_street_contrib=obs.my_street_contrib,
                street=obs.street,
            )
            tone = "fold" if action == 0 else ("check" if action == 1 else ("allin" if action == 5 else "bet"))
            self.seat_bubbles[seat] = {"text": text, "tone": tone, "street": STREET_NAMES[obs.street]}
            self.hand_log.append({"street": STREET_NAMES[obs.street], "actor": spec["name"], "text": text, "is_human": False})

            prev_street = obs.street
            self.env.step(action)
            if frames is not None and not self.env.done:
                frames.append(self._state_locked(thinking_seat=None))
                if self.env.street != prev_street:
                    self.seat_bubbles = [None] * self.num_players

        if self.env.done:
            self._finalize_hand()
            if frames is not None:
                frames.append(self._state_locked(thinking_seat=None))

    def _finalize_hand(self):
        res = self.env.result
        self.match_stacks = list(self.env.stacks)
        self.session_chips += res.deltas[self.human_seat]
        self.bb_history.append(round(self.session_chips / float(self.env.bb), 1))
        if len(self.bb_history) > 60:
            self.bb_history = self.bb_history[-60:]
        self.profile.record_hand(self.env.history, self.human_seat, res, bb=self.env.bb)
        for seat, enc, act, old_lp, val in self.current_hand_ai_steps:
            if HUMAN_OPP_ID in enc.opp_seat_ids:
                ret_bb = res.deltas[seat] / float(self.env.bb)
                self.pending_ai_steps.append((enc, act, old_lp, ret_bb, val))
        self.current_hand_ai_steps = []
        self._append_raw_hand(res)
        if self.pending_ai_steps and (self.profile.hands % self.adapt_every == 0):
            self._run_lora_adapt_locked()
        else:
            self.profile.save(self.stats_path)

    def start_hand(self):
        with self.lock:
            self.hand_num += 1
            self.hand_log = []
            self.seat_bubbles = [None] * self.num_players
            self.last_din_focus = None
            self.current_hand_ai_steps = []
            rebuy_names = []
            for s in range(self.num_players):
                if self.match_stacks[s] <= 0:
                    self.match_stacks[s] = self.starting_stack
                    rebuy_names.append(self.seat_specs[s]["name"])
            self.status_banner = f"已为输光座位自动补码 200：{', '.join(rebuy_names)}" if rebuy_names else ""
            self.env.reset(
                button=(self.hand_num - 1) % self.num_players,
                stacks=tuple(self.match_stacks),
                player_ids=self.player_ids,
            )
            frames = []
            self._step_ai_seats(frames=frames)
            st = self._state_locked(thinking_seat=None)
            if frames:
                st["frames"] = frames
            return st

    def apply_human_action(self, action_id):
        with self.lock:
            if self.env.done:
                raise ValueError("Hand is finished")
            if self.env.current_player != self.human_seat:
                raise ValueError("Not human turn")
            obs = self.env.observe(self.human_seat)
            action_id = int(action_id)
            if not (0 <= action_id < NUM_ACTIONS) or not obs.legal_mask[action_id]:
                raise ValueError(f"Illegal action {action_id}")
            text = format_action_text(
                action_id,
                obs.action_amounts[action_id],
                obs.to_call,
                my_street_contrib=obs.my_street_contrib,
                street=obs.street,
            )
            tone = "fold" if action_id == 0 else ("check" if action_id == 1 else ("allin" if action_id == 5 else "bet"))
            self.seat_bubbles[self.human_seat] = {"text": text, "tone": tone, "street": STREET_NAMES[obs.street]}
            self.hand_log.append({"street": STREET_NAMES[obs.street], "actor": self.player_name, "text": text, "is_human": True})
            prev_street = obs.street
            self.env.step(action_id)
            if not self.env.done and self.env.street != prev_street:
                self.seat_bubbles = [None] * self.num_players
            frames = []
            if not self.env.done:
                frames.append(self._state_locked(thinking_seat=None))
            self._step_ai_seats(frames=frames)
            st = self._state_locked(thinking_seat=None)
            if frames:
                st["frames"] = frames
            return st

    def apply_human_custom_bet(self, add_chips):
        """Apply an arbitrary legal chip bet/raise (e.g. 50% half-pot, 100% pot, or slider amount)."""
        with self.lock:
            if self.env.done:
                raise ValueError("Hand is finished")
            if self.env.current_player != self.human_seat:
                raise ValueError("Not human turn")
            obs = self.env.observe(self.human_seat)
            bounds = self.env.bet_bounds(self.human_seat)
            if bounds is None:
                raise ValueError("Custom betting is not legal in this spot")
            add_chips = int(add_chips)
            if add_chips < bounds["min_add"] or add_chips > bounds["max_add"]:
                raise ValueError(f"Custom bet {add_chips} out of range [{bounds['min_add']}, {bounds['max_add']}]")
            is_allin = add_chips == bounds["max_add"]
            target_to = obs.my_street_contrib + add_chips
            pot_after_call = max(1.0, float(obs.pot + obs.to_call))
            pct = int(round(((add_chips - obs.to_call) / pot_after_call) * 100.0))
            if is_allin:
                text = f"全下 All-in (到 {target_to})" if obs.my_street_contrib > 0 else f"全下 All-in ({add_chips})"
                tone = "allin"
            elif obs.to_call == 0:
                text = f"下注 {add_chips} ({pct}%池)"
                tone = "bet"
            else:
                text = f"加注到 {target_to}" if obs.street == 0 else f"加注到 {target_to} ({pct}%池)"
                tone = "bet"
            self.seat_bubbles[self.human_seat] = {"text": text, "tone": tone, "street": STREET_NAMES[obs.street]}
            self.hand_log.append({"street": STREET_NAMES[obs.street], "actor": self.player_name, "text": text, "is_human": True})
            prev_street = obs.street
            self.env.step_custom_bet(add_chips)
            if not self.env.done and self.env.street != prev_street:
                self.seat_bubbles = [None] * self.num_players
            frames = []
            if not self.env.done:
                frames.append(self._state_locked(thinking_seat=None))
            self._step_ai_seats(frames=frames)
            st = self._state_locked(thinking_seat=None)
            if frames:
                st["frames"] = frames
            return st

    def get_state(self):
        with self.lock:
            return self._state_locked(thinking_seat=None)

    def _state_locked(self, thinking_seat=None):
        h_obs = self.env.observe(self.human_seat)
        h_enc = encode_multi_observation(h_obs)
        eff_stack = min(h_obs.my_stack, h_obs.max_opp_stack)
        pot_odds_pct = round((h_obs.to_call / float(h_obs.pot + h_obs.to_call)) * 100.0, 1) if h_obs.to_call > 0 else 0.0
        spr_val = round(eff_stack / max(1.0, float(h_obs.pot)), 1)
        made_cat = CATEGORY_NAMES[evaluate_hand(h_obs.hole_cards + h_obs.board)[0]] if len(h_obs.board) >= 3 else "翻前起手牌"
        hero_features = {
            "position": POSITION_NAMES[seat_position_id(self.human_seat, self.env.button, self.num_players)],
            "pot_odds_pct": pot_odds_pct,
            "spr": spr_val,
            "strength_pct": round(h_enc.dense[7] * 100.0, 1),
            "made_name": made_cat,
            "active_players": h_obs.num_active_players,
        }
        res = self.env.result if self.env.done else None
        focus_weights = self.last_din_focus["weights_by_seat"] if self.last_din_focus else {}

        seats_payload = []
        for s in range(self.num_players):
            spec = self.seat_specs[s]
            pos_name = POSITION_NAMES[seat_position_id(s, self.env.button, self.num_players)]
            if s == self.human_seat:
                cards = [serialize_card(c) for c in h_obs.hole_cards]
            elif res and res.showdown and s in res.revealed_hands:
                cards = [serialize_card(c) for c in res.revealed_hands[s]]
            else:
                cards = [{"hidden": True}, {"hidden": True}]

            hand_name = None
            if res and res.showdown and s in res.revealed_hands:
                hand_name = CATEGORY_NAMES[evaluate_hand(res.revealed_hands[s] + res.board)[0]]

            seats_payload.append(
                {
                    "seat": s,
                    "name": spec["name"],
                    "role": spec["role"],
                    "kind": spec["kind"],
                    "position": pos_name,
                    "is_dealer": s == self.env.button,
                    "stack": self.env.stacks[s],
                    "street_contrib": self.env.street_contrib[s],
                    "folded": self.env.folded[s],
                    "all_in": (not self.env.folded[s]) and self.env.stacks[s] == 0,
                    "is_turn": (not self.env.done) and self.env.current_player == s,
                    "is_thinking": thinking_seat == s,
                    "cards": cards,
                    "bubble": self.seat_bubbles[s],
                    "attention_weight": focus_weights.get(s),
                    "delta": res.deltas[s] if res else 0,
                    "hand_name": hand_name,
                    "is_winner": (res is not None) and (s in res.winners),
                }
            )

        legal_actions = []
        custom_bet = None
        if thinking_seat is None and (not self.env.done) and self.env.current_player == self.human_seat:
            custom_bet = self.env.bet_bounds(self.human_seat)
            for a in range(NUM_ACTIONS):
                if h_obs.legal_mask[a]:
                    legal_actions.append(
                        {
                            "id": a,
                            "label": format_action_text(
                                a,
                                h_obs.action_amounts[a],
                                h_obs.to_call,
                                my_street_contrib=h_obs.my_street_contrib,
                                street=h_obs.street,
                            ),
                        }
                    )

        result_payload = None
        if res is not None:
            winner_names = ", ".join(self.seat_specs[w]["name"] for w in res.winners)
            hd = res.deltas[self.human_seat]
            pots_desc = [
                {
                    "amount": amt,
                    "winners": [self.seat_specs[w]["name"] for w in ws],
                }
                for amt, _, ws in res.side_pots
            ]
            result_payload = {
                "headline": f"胜者：{winner_names}  |  本手你 {hd:+d} 筹码",
                "human_delta": hd,
                "showdown": res.showdown,
                "side_pots": pots_desc,
            }

        return {
            "hand_num": self.hand_num,
            "num_players": self.num_players,
            "done": self.env.done,
            "thinking_seat": thinking_seat,
            "street_name": STREET_NAMES[self.env.street],
            "pot": self.env.pot,
            "board": [serialize_card(c) for c in self.env.board],
            "seats": seats_payload,
            "legal_actions": legal_actions,
            "custom_bet": custom_bet,
            "hand_log": self.hand_log[-14:],
            "result": result_payload,
            "status_banner": self.status_banner,
            "din_focus": self.last_din_focus,
            "hero_features": hero_features,
            "profile": {
                "player": self.player_name,
                "hands": self.profile.hands,
                "net_bb": round(self.profile.net_bb, 1),
                "session_bb": round(self.session_chips / float(self.env.bb), 1),
                "style": self.profile.style_label(),
                "vpip": round(self.profile.stats["vpip"]["ema"], 3),
                "fold_to_bet": round(self.profile.stats["fold_to_bet"]["ema"], 3),
                "aggression": round(self.profile.stats["aggression"]["ema"], 3),
                "showdown_bluff": round(self.profile.stats["showdown_bluff"]["ema"], 3),
                "bb_history": self.bb_history,
            },
            "embeddings": self._embedding_insights(),
            "meta": {
                "ckpt": self.ckpt_name,
                "hands_trained": int(self.ckpt_meta.get("hands_trained", 0)),
                "session_chips": self.session_chips,
                "recorded_hands": self.recorded_hands,
                "raw_log_file": self.raw_log_path.name,
            },
        }


def make_arena_handler(session):
    html_bytes = (STATIC_DIR / "arena.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload, status=200):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/api/state":
                self._send_json(session.get_state())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/api/action":
                    if "custom_bet" in body:
                        self._send_json(session.apply_human_custom_bet(body["custom_bet"]))
                    else:
                        self._send_json(session.apply_human_action(body["action"]))
                elif self.path == "/api/new_hand":
                    self._send_json(session.start_hand())
                elif self.path == "/api/set_players":
                    self._send_json(session.set_num_players(body["num_players"]))
                elif self.path == "/api/adapt":
                    self._send_json(session.trigger_adapt_now())
                elif self.path == "/api/reset_profile":
                    self._send_json(session.reset_profile())
                else:
                    self._send_json({"error": "not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def serve_arena(
    player_name="mu_niu",
    host="127.0.0.1",
    port=8900,
    ckpt=DEFAULT_UNIFIED_CKPT,
    mode="all-ai",
    num_players=6,
    open_browser=False,
):
    session = ArenaSession(player_name=player_name, ckpt_path=ckpt, mode=mode, num_players=num_players)
    server = bind_server(host, int(port), make_arena_handler(session))
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"Poker Lab 2..10 人统一牌桌 (DIN-AI) 已启动：{url}")
    print(f"玩家：{player_name} | 当前：{num_players}P (网页内可切换 2/4/6/9/10P) | 模型：{Path(ckpt).name} | 模式：{mode} | Ctrl+C 退出")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已关闭统一牌桌服务。")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", default="mu_niu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument("--ckpt", default=str(DEFAULT_UNIFIED_CKPT))
    parser.add_argument("--mode", choices=("all-ai", "mixed"), default="all-ai")
    parser.add_argument("--players", type=int, choices=tuple(range(2, MAX_PLAYERS + 1)), default=6)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    serve_arena(
        player_name=args.player,
        host=args.host,
        port=args.port,
        ckpt=args.ckpt,
        mode=args.mode,
        num_players=args.players,
        open_browser=args.open,
    )
