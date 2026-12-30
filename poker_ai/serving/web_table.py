"""Zero-dependency local Web Poker Table + Live AI Brain X-Ray server.

Run:
  .venv/bin/python -B -m poker_ai.serving.web_table --player mu_niu --port 8899
"""

import argparse
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import webbrowser

import torch
import torch.nn.functional as F

from poker_ai.engine.cards import CATEGORY_NAMES, RANKS, evaluate_hand, rank_of, suit_of
from poker_ai.engine.holdem import (
    ACTION_NAMES,
    HeadsUpHoldemEnv,
    NUM_ACTIONS,
    STREET_NAMES,
)
from poker_ai.features.state_encoder import SLOT_OFFSETS, encode_observation
from poker_ai.models.opponent_adapter import OpponentAdaptedNet, online_adapt_step
from poker_ai.models.poker_net import PokerNet
from poker_ai.training.hand_history import append_raw_hand, build_raw_hand_record
from poker_ai.training.opponent_stats import OpponentProfile
from poker_ai.training.opponents import (
    OPP_LAG,
    OPP_MANIAC,
    OPP_NIT,
    OPP_RANDOM,
    OPP_STATION,
    OPP_TAG,
    OPP_UNKNOWN,
)
from poker_ai.training.rollout import PPOTransition


ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CKPT = ROOT / "checkpoints" / "ppo_best.pt"
PROFILES_DIR = ROOT / "profiles"
HUMAN_OPP_ID = 1
SUIT_SYMBOLS = ("♣", "♦", "♥", "♠")

ARCHETYPE_REFS = (
    ("generalized", "通用先验 (#0 Generalized)", OPP_UNKNOWN),
    ("random", "随机型 (Random)", OPP_RANDOM),
    ("calling_station", "跟注站 (Station)", OPP_STATION),
    ("tight_nit", "紧弱型 (Tight-Nit)", OPP_NIT),
    ("maniac", "疯狂型 (Maniac)", OPP_MANIAC),
    ("tag", "紧凶型 (TAG)", OPP_TAG),
    ("lag_stealer", "松凶偷盲 (LAG)", OPP_LAG),
)


def serialize_card(card):
    s_idx = suit_of(card)
    r_char = RANKS[rank_of(card)]
    return {
        "rank": "10" if r_char == "T" else r_char,
        "suit": SUIT_SYMBOLS[s_idx],
        "color": "red" if s_idx in (1, 2) else "black",
    }


POT_PCT_LABELS = {2: "33%", 3: "75%", 4: "150%"}


def format_action_text(action_id, amount, to_call, my_street_contrib=0, street=0):
    """Format action labels using natural Hold'em phrasing (下注 X / 加注到 Y)."""
    if action_id == 0:
        return "弃牌 (Fold)"
    if action_id == 1:
        return "过牌 (Check)" if to_call == 0 else f"跟注 {amount}"
    target_to = int(my_street_contrib) + int(amount)
    if action_id == 5:
        return f"全下 All-in (到 {target_to})" if my_street_contrib > 0 else f"全下 All-in ({amount})"
    pct = POT_PCT_LABELS.get(action_id, "")
    if to_call == 0:
        return f"下注 {amount} ({pct}池)"
    if street == 0:
        return f"加注到 {target_to}"
    return f"加注到 {target_to} ({pct}池)"


class TableSession:
    """Thread-safe game session coupling Hold'em engine, PEFT adapter, and stats."""

    def __init__(
        self,
        player_name="mu_niu",
        ckpt_path=DEFAULT_CKPT,
        profiles_dir=PROFILES_DIR,
        adapt_every=5,
        seed=None,
    ):
        self.lock = threading.Lock()
        self.player_name = str(player_name)
        self.ckpt_path = Path(ckpt_path)
        self.profiles_dir = Path(profiles_dir)
        self.adapt_every = max(1, int(adapt_every))

        self.base_model, self.ckpt_meta = PokerNet.load_checkpoint(self.ckpt_path)
        self.adapter_path = self.profiles_dir / f"{self.player_name}.pt"
        self.stats_path = self.profiles_dir / f"{self.player_name}.json"
        self.hands_log_path = self.profiles_dir / f"{self.player_name}_raw_hands.jsonl"

        self.agent = OpponentAdaptedNet(self.base_model)
        self.adapter_meta = self.agent.load_adapter(self.adapter_path)
        self.profile = OpponentProfile.load(self.stats_path, name=self.player_name)
        self.optimizer = torch.optim.Adam(self.agent.trainable_parameters(), lr=3e-3)

        self.env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=seed)
        self.human_seat = 0
        self.ai_seat = 1
        self.starting_stack = 200
        self.match_stacks = [self.starting_stack, self.starting_stack]
        self.rebuys = [0, 0]
        self.hand_num = 0
        self.session_bb = 0.0
        self.bb_history = [0.0]
        self.pending_transitions = []
        self.current_ai_steps = []
        self.hand_log = []
        self.last_ai_action_bubble = None
        self.last_human_action_bubble = None
        self.recorded_hands_count = self._count_recorded_hands()
        self.last_ai_probs = None
        self.last_ai_value_bb = 0.0
        self.last_kl = float(self.adapter_meta.get("last_kl", 0.0))
        self.last_adapt_hand = int(self.adapter_meta.get("hands", 0))
        self.status_banner = ""

        self.start_hand()

    def _count_recorded_hands(self):
        if not self.hands_log_path.exists():
            return 0
        with self.hands_log_path.open("r", encoding="utf-8") as fh:
            return sum(1 for _ in fh)

    def _append_hand_dataset(self, res):
        """Append model-agnostic raw hand history (cards + actions + outcome) to JSONL."""
        record = build_raw_hand_record(
            player=self.player_name,
            hand_num=self.hand_num,
            sb=self.env.sb,
            bb=self.env.bb,
            button_seat=self.env.button,
            human_seat=self.human_seat,
            start_stacks=self.env.start_stacks,
            hole_cards_by_seat=self.env._hole_cards,
            board=self.env.board,
            history=self.env.history,
            result=res,
        )
        append_raw_hand(self.hands_log_path, record)
        self.recorded_hands_count += 1

    def _archetype_similarities(self):
        off = SLOT_OFFSETS["opponent_id"]
        u = self.agent.opp_embed.detach().unsqueeze(0)
        items = []
        for key, label, opp_id in ARCHETYPE_REFS:
            v = self.base_model.sparse_emb.weight[off + opp_id].detach().unsqueeze(0)
            cos = float(F.cosine_similarity(u, v).item())
            items.append({"key": key, "label": label, "cosine": round(cos, 3)})
        return items

    def _step_ai_until_human_or_done(self, frames=None):
        while not self.env.done and self.env.current_player == self.ai_seat:
            if frames is not None:
                # Pause frame showing "AI thinking" before AI reveals its move.
                think_frame = self._state_locked(ai_thinking=True)
                frames.append(think_frame)
            obs = self.env.observe(self.ai_seat)
            enc = encode_observation(obs)
            action, probs, val = self.agent.select_action(enc, deterministic=False)
            old_lp = float(torch.log(torch.tensor(max(probs[action], 1e-12))).item())
            self.current_ai_steps.append((enc, action, old_lp, val))
            self.last_ai_value_bb = round(val * 10.0, 2)
            self.last_ai_probs = [
                {
                    "id": i,
                    "name": ACTION_NAMES[i],
                    "prob": round(probs[i], 4),
                    "legal": bool(obs.legal_mask[i]),
                    "chosen": i == action,
                }
                for i in range(NUM_ACTIONS)
            ]
            text = format_action_text(
                action,
                obs.action_amounts[action],
                obs.to_call,
                my_street_contrib=obs.my_street_contrib,
                street=obs.street,
            )
            tone = "fold" if action == 0 else ("check" if action == 1 else ("allin" if action == 5 else "bet"))
            self.last_ai_action_bubble = {
                "street": STREET_NAMES[obs.street],
                "text": text,
                "tone": tone,
            }
            self.hand_log.append(
                {"street": STREET_NAMES[obs.street], "actor": "AI", "text": text}
            )
            prev_street = obs.street
            self.env.step(action)
            if frames is not None and not self.env.done:
                # Show AI's action bubble clearly before moving on.
                frames.append(self._state_locked(ai_thinking=False))
                if self.env.street != prev_street:
                    # Reset human bubble when entering a new street.
                    self.last_human_action_bubble = None
        if self.env.done:
            self._finalize_hand()
            if frames is not None:
                frames.append(self._state_locked(ai_thinking=False))

    def _finalize_hand(self):
        res = self.env.result
        # Carry stacks continuously into the next hand (match mode).
        self.match_stacks = list(self.env.stacks)
        human_bb = res.deltas[self.human_seat] / float(self.env.bb)
        ai_bb = res.deltas[self.ai_seat] / float(self.env.bb)
        self.session_bb = round(self.session_bb + human_bb, 2)
        self.bb_history.append(self.session_bb)
        if len(self.bb_history) > 60:
            self.bb_history = self.bb_history[-60:]

        self.profile.record_hand(self.env.history, self.human_seat, res, bb=self.env.bb)
        self._append_hand_dataset(res)
        for enc, act, old_lp, old_v in self.current_ai_steps:
            self.pending_transitions.append(PPOTransition(enc, act, old_lp, old_v, ai_bb))
        self.current_ai_steps = []

        self.status_banner = ""
        if self.profile.hands % self.adapt_every == 0 and self.pending_transitions:
            self._run_adapt_locked()
        else:
            self.agent.save_adapter(
                self.adapter_path,
                metadata={"hands": self.profile.hands, "last_kl": self.last_kl},
            )
            self.profile.save(self.stats_path)

    def _run_adapt_locked(self):
        if not self.pending_transitions:
            return False
        metrics = online_adapt_step(self.agent, self.optimizer, self.pending_transitions)
        self.last_kl = round(metrics["kl"], 4)
        self.last_adapt_hand = self.profile.hands
        n_steps = len(self.pending_transitions)
        self.pending_transitions.clear()
        self.agent.save_adapter(
            self.adapter_path,
            metadata={"hands": self.profile.hands, "last_kl": self.last_kl},
        )
        self.profile.save(self.stats_path)
        self.status_banner = f"已用最近 {n_steps} 条决策完成在线微调 (KL={self.last_kl:.4f})"
        return True

    def start_hand(self):
        with self.lock:
            self.hand_num += 1
            self.hand_log = []
            self.current_ai_steps = []
            self.last_ai_action_bubble = None
            self.last_human_action_bubble = None
            self.status_banner = ""

            # Auto-rebuy only when either player busts (0 chips).
            rebuy_notes = []
            if self.match_stacks[self.human_seat] <= 0:
                self.match_stacks[self.human_seat] = self.starting_stack
                self.rebuys[self.human_seat] += 1
                rebuy_notes.append(f"你已输光，自动重新买入 {self.starting_stack} 筹码")
            if self.match_stacks[self.ai_seat] <= 0:
                self.match_stacks[self.ai_seat] = self.starting_stack
                self.rebuys[self.ai_seat] += 1
                rebuy_notes.append(f"AI 已输光，自动重新买入 {self.starting_stack} 筹码")

            button = (self.hand_num - 1) % 2
            self.env.reset(
                button=button,
                stacks=tuple(self.match_stacks),
                player_ids=(HUMAN_OPP_ID, 0),
            )
            if rebuy_notes:
                self.status_banner = "；".join(rebuy_notes)
            frames = []
            self._step_ai_until_human_or_done(frames=frames)
            state = self._state_locked()
            if frames:
                state["frames"] = frames
            return state

    def apply_human_action(self, action_id):
        with self.lock:
            if self.env.done:
                raise ValueError("Hand is already finished")
            if self.env.current_player != self.human_seat:
                raise ValueError("Not human player's turn")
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
            self.last_human_action_bubble = {
                "street": STREET_NAMES[obs.street],
                "text": text,
                "tone": tone,
            }
            self.hand_log.append(
                {"street": STREET_NAMES[obs.street], "actor": "你", "text": text}
            )
            prev_street = obs.street
            self.env.step(action_id)
            if not self.env.done and self.env.street != prev_street:
                self.last_ai_action_bubble = None
            frames = []
            if not self.env.done:
                frames.append(self._state_locked(ai_thinking=False))
            self._step_ai_until_human_or_done(frames=frames)
            state = self._state_locked()
            if frames:
                state["frames"] = frames
            return state

    def trigger_adapt_now(self):
        with self.lock:
            self._run_adapt_locked()
            return self._state_locked()

    def reset_profile(self):
        with self.lock:
            if self.adapter_path.exists():
                self.adapter_path.unlink()
            if self.stats_path.exists():
                self.stats_path.unlink()
            self.agent = OpponentAdaptedNet(self.base_model)
            self.profile = OpponentProfile(name=self.player_name)
            self.optimizer = torch.optim.Adam(self.agent.trainable_parameters(), lr=3e-3)
            self.pending_transitions = []
            self.session_bb = 0.0
            self.bb_history = [0.0]
            self.match_stacks = [self.starting_stack, self.starting_stack]
            self.rebuys = [0, 0]
            self.last_kl = 0.0
            self.last_adapt_hand = 0
            self.hand_num = 0
        return self.start_hand()

    def get_state(self):
        with self.lock:
            return self._state_locked()

    def _state_locked(self, ai_thinking=False):
        obs = self.env.observe(self.human_seat)
        res = self.env.result if self.env.done else None

        if res and res.showdown and self.ai_seat in res.revealed_hands:
            ai_cards = [serialize_card(c) for c in res.revealed_hands[self.ai_seat]]
        else:
            ai_cards = [{"hidden": True}, {"hidden": True}]

        legal_actions = []
        if not self.env.done and self.env.current_player == self.human_seat:
            for a in range(NUM_ACTIONS):
                if obs.legal_mask[a]:
                    legal_actions.append(
                        {
                            "id": a,
                            "label": format_action_text(
                                a,
                                obs.action_amounts[a],
                                obs.to_call,
                                my_street_contrib=obs.my_street_contrib,
                                street=obs.street,
                            ),
                            "amount": obs.action_amounts[a],
                        }
                    )

        result_payload = None
        if res is not None:
            human_bb = res.deltas[self.human_seat] / float(self.env.bb)
            human_chips = res.deltas[self.human_seat]
            h_cat = a_cat = None
            if res.showdown:
                h_cat = CATEGORY_NAMES[evaluate_hand(res.revealed_hands[self.human_seat] + res.board)[0]]
                a_cat = CATEGORY_NAMES[evaluate_hand(res.revealed_hands[self.ai_seat] + res.board)[0]]
            if res.winner == self.human_seat:
                headline = f"你赢了 +{human_chips} 筹码" + (" (摊牌胜)" if res.showdown else " (AI 弃牌)")
            elif res.winner == self.ai_seat:
                headline = f"AI 赢了 {human_chips} 筹码" + (" (摊牌负)" if res.showdown else " (你弃牌)")
            else:
                headline = "平分底池 (Split Pot)"
            result_payload = {
                "winner": "human" if res.winner == self.human_seat else ("ai" if res.winner == self.ai_seat else "split"),
                "showdown": res.showdown,
                "human_bb": round(human_bb, 1),
                "human_chips": human_chips,
                "human_hand_name": h_cat,
                "ai_hand_name": a_cat,
                "headline": headline,
            }

        rem = self.adapt_every - (self.profile.hands % self.adapt_every)
        if rem == 0:
            rem = self.adapt_every

        return {
            "hand_num": self.hand_num,
            "done": self.env.done,
            "ai_thinking": bool(ai_thinking),
            "street": self.env.street,
            "street_name": STREET_NAMES[self.env.street],
            "human_is_button": self.env.button == self.human_seat,
            "pot": self.env.pot,
            "bb": self.env.bb,
            "sb": self.env.sb,
            "human_stack": self.env.stacks[self.human_seat],
            "ai_stack": self.env.stacks[self.ai_seat],
            "human_street_contrib": self.env.street_contrib[self.human_seat],
            "ai_street_contrib": self.env.street_contrib[self.ai_seat],
            "to_call": obs.to_call,
            "human_cards": [serialize_card(c) for c in obs.hole_cards],
            "ai_cards": ai_cards,
            "board": [serialize_card(c) for c in self.env.board],
            "legal_actions": [] if ai_thinking else legal_actions,
            "ai_action_bubble": self.last_ai_action_bubble,
            "human_action_bubble": self.last_human_action_bubble,
            "hand_log": self.hand_log,
            "result": result_payload,
            "status_banner": self.status_banner,
            "ai_brain": {
                "ckpt": self.ckpt_path.name,
                "base_avg_bb100": self.ckpt_meta.get("avg_bb100"),
                "last_probs": self.last_ai_probs,
                "last_value_bb": self.last_ai_value_bb,
                "last_kl": self.last_kl,
                "pending_steps": len(self.pending_transitions),
                "hands_until_adapt": rem,
                "recorded_hands": self.recorded_hands_count,
                "hands_log_file": self.hands_log_path.name,
                "trainable_params": sum(p.numel() for p in self.agent.trainable_parameters()),
                "total_params": sum(p.numel() for p in self.agent.parameters()),
                "archetype_sims": self._archetype_similarities(),
            },
            "profile": {
                "player": self.player_name,
                "hands": self.profile.hands,
                "net_bb": round(self.profile.net_bb, 1),
                "session_bb": self.session_bb,
                "style": self.profile.style_label(),
                "vpip": round(self.profile.stats["vpip"]["ema"], 3),
                "fold_to_bet": round(self.profile.stats["fold_to_bet"]["ema"], 3),
                "aggression": round(self.profile.stats["aggression"]["ema"], 3),
                "showdown_bluff": round(self.profile.stats["showdown_bluff"]["ema"], 3),
                "bb_history": self.bb_history,
            },
        }


def make_handler(session):
    index_html = (STATIC_DIR / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return  # Keep terminal output quiet.

        def _send_json(self, payload, status=200):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_html)))
                self.end_headers()
                self.wfile.write(index_html)
                return
            if self.path == "/api/state":
                self._send_json(session.get_state())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/api/action":
                    self._send_json(session.apply_human_action(body["action"]))
                elif self.path == "/api/new_hand":
                    self._send_json(session.start_hand())
                elif self.path == "/api/adapt":
                    self._send_json(session.trigger_adapt_now())
                elif self.path == "/api/reset_profile":
                    self._send_json(session.reset_profile())
                else:
                    self._send_json({"error": "not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def bind_server(host, preferred_port, handler_cls, max_tries=20):
    """Bind `preferred_port`, or automatically step to the next free port if busy."""
    start = int(preferred_port)
    if start == 0:
        return ReusableHTTPServer((host, 0), handler_cls)
    for candidate in range(start, start + max_tries):
        try:
            return ReusableHTTPServer((host, candidate), handler_cls)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    return ReusableHTTPServer((host, 0), handler_cls)


def serve(player_name="mu_niu", host="127.0.0.1", port=8899, ckpt=DEFAULT_CKPT, adapt_every=5, open_browser=False):
    session = TableSession(player_name=player_name, ckpt_path=ckpt, adapt_every=adapt_every)
    server = bind_server(host, int(port), make_handler(session))
    actual_port = server.server_address[1]
    if int(port) != 0 and actual_port != int(port):
        print(f"端口 {port} 已被占用，自动切换到 {actual_port}。")
    url = f"http://{host}:{actual_port}"
    print(f"Poker Lab 本地牌桌已启动：{url}")
    print(f"玩家档案：{player_name} | 底座权重：{Path(ckpt).name} | 每 {adapt_every} 手在线微调 | Ctrl+C 退出")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已关闭牌桌服务。")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", default="mu_niu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--adapt-every", type=int, default=5)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    serve(
        player_name=args.player,
        host=args.host,
        port=args.port,
        ckpt=args.ckpt,
        adapt_every=args.adapt_every,
        open_browser=args.open,
    )
