"""Interactive Heads-Up No-Limit Hold'em CLI table with live online opponent adaptation.

Run:
  .venv/bin/python -B -m poker_ai.serving.cli_table --player mu_niu
"""

import argparse
from pathlib import Path
import torch

from poker_ai.engine.cards import (
    CATEGORY_NAMES,
    RANKS,
    evaluate_hand,
    rank_of,
    suit_of,
)
from poker_ai.engine.holdem import (
    ACTION_NAMES,
    HeadsUpHoldemEnv,
    NUM_ACTIONS,
    STREET_NAMES,
)
from poker_ai.features.state_encoder import encode_observation
from poker_ai.models.opponent_adapter import OpponentAdaptedNet, online_adapt_step
from poker_ai.models.poker_net import PokerNet
from poker_ai.serving.web_table import format_action_text
from poker_ai.training.opponent_stats import OpponentProfile
from poker_ai.training.rollout import PPOTransition


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "checkpoints" / "ppo_best.pt"
PROFILES_DIR = ROOT / "profiles"
HUMAN_OPP_ID = 1

SUIT_SYMBOLS = ("♣", "♦", "♥", "♠")
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_RED = "\033[1;31m"
ANSI_WHITE = "\033[1;97m"
ANSI_GOLD = "\033[1;33m"
ANSI_GREEN = "\033[1;32m"
ANSI_DIM = "\033[2m"


def pretty_card(card, color=True):
    r = RANKS[rank_of(card)]
    s_idx = suit_of(card)
    sym = SUIT_SYMBOLS[s_idx]
    text = f"[{r}{sym}]"
    if not color:
        return text
    tone = ANSI_RED if s_idx in (1, 2) else ANSI_WHITE
    return f"{tone}{text}{ANSI_RESET}"


def pretty_cards(cards, color=True):
    if not cards:
        return f"{ANSI_DIM}(未发公共牌){ANSI_RESET}" if color else "(未发公共牌)"
    return " ".join(pretty_card(c, color=color) for c in cards)


def _ask_human_action(obs):
    legal = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
    options = []
    for a in legal:
        label = format_action_text(
            a,
            obs.action_amounts[a],
            obs.to_call,
            my_street_contrib=obs.my_street_contrib,
            street=obs.street,
        )
        options.append(f"[{a}] {label}")
    prompt = "  你的选择: " + "  ".join(options) + "  [q] 退出 > "
    while True:
        raw = input(prompt).strip().lower()
        if raw == "q":
            raise EOFError
        if raw.isdigit() and int(raw) in legal:
            return int(raw)
        print("  请输入合法动作编号或 q 退出。")


def play_cli(player_name="mu_niu", ckpt_path=DEFAULT_CKPT, adapt_every=5, show_ai=True):
    base_model, meta = PokerNet.load_checkpoint(ckpt_path)
    agent = OpponentAdaptedNet(base_model)
    adapter_path = PROFILES_DIR / f"{player_name}.pt"
    stats_path = PROFILES_DIR / f"{player_name}.json"
    agent.load_adapter(adapter_path)
    profile = OpponentProfile.load(stats_path, name=player_name)
    optimizer = torch.optim.Adam(agent.trainable_parameters(), lr=3e-3)

    env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2)
    match_stacks = [200, 200]
    pending_transitions = []
    session_bb = 0.0
    last_kl = 0.0
    hand_num = 1

    print(f"=== Heads-Up 无限制德扑单挑桌 | Base: {Path(ckpt_path).name} (avg BB/100={meta.get('avg_bb100', 'n/a')}) ===")
    print(f"玩家档案: {player_name} | 仅微调 {sum(p.numel() for p in agent.trainable_parameters())} 个个性化参数 | 每 {adapt_every} 手在线适应")
    print("AI 对你的当前画像:", profile.summary_line())

    try:
        while True:
            human_seat = 0
            ai_seat = 1
            for seat, who in ((human_seat, "你"), (ai_seat, "AI")):
                if match_stacks[seat] <= 0:
                    match_stacks[seat] = 200
                    print(f"  {ANSI_GOLD}[重新买入] {who} 已输光，自动补充 200 筹码{ANSI_RESET}")
            button = (hand_num - 1) % 2
            obs = env.reset(button=button, stacks=tuple(match_stacks), player_ids=(HUMAN_OPP_ID, 0))
            ai_steps = []

            pos_tag = "BTN/SB(翻前先手)" if button == human_seat else "BB(翻后先手)"
            print(f"\n{ANSI_GOLD}━━━━━━━━━━━━━━━━ 第 {hand_num} 手 | 你是 {pos_tag} | 筹码 你 {match_stacks[0]} vs AI {match_stacks[1]} ━━━━━━━━━━━━━━━━{ANSI_RESET}")
            last_street = -1
            while not env.done:
                if obs.street != last_street:
                    last_street = obs.street
                    print(f"{ANSI_GREEN}[{STREET_NAMES[obs.street]}]{ANSI_RESET} 公共牌: {pretty_cards(obs.board)} | {ANSI_GOLD}底池: {obs.pot}{ANSI_RESET}")
                if obs.player == human_seat:
                    print(f"  你的手牌: {pretty_cards(obs.hole_cards)} | 你剩 {obs.my_stack} | AI剩 {obs.opp_stack} | 需跟 {obs.to_call}")
                    action = _ask_human_action(obs)
                else:
                    enc = encode_observation(obs)
                    action, probs, val = agent.select_action(enc, deterministic=False)
                    old_lp = float(torch.log(torch.tensor(max(probs[action], 1e-12))).item())
                    ai_steps.append((enc, action, old_lp, val))
                    act_desc = format_action_text(
                        action,
                        obs.action_amounts[action],
                        obs.to_call,
                        my_street_contrib=obs.my_street_contrib,
                        street=obs.street,
                    )
                    extra = ""
                    if show_ai:
                        top_p = ", ".join(f"{ACTION_NAMES[i]}:{probs[i]:.0%}" for i in range(NUM_ACTIONS) if obs.legal_mask[i])
                        extra = f"  {ANSI_DIM}(AI估值={val * 10:+.1f}BB | {top_p}){ANSI_RESET}"
                    print(f"  AI 行动: {act_desc}{extra}")
                obs, _, _ = env.step(action)

            res = env.result
            match_stacks = list(env.stacks)
            human_bb = res.deltas[human_seat] / float(env.bb)
            ai_bb = res.deltas[ai_seat] / float(env.bb)
            session_bb += human_bb

            if res.showdown:
                h_cat = CATEGORY_NAMES[evaluate_hand(res.revealed_hands[human_seat] + res.board)[0]]
                a_cat = CATEGORY_NAMES[evaluate_hand(res.revealed_hands[ai_seat] + res.board)[0]]
                print(
                    f"  摊牌 | 公共牌 {pretty_cards(res.board)} | "
                    f"你 {pretty_cards(res.revealed_hands[human_seat])} ({h_cat}) vs "
                    f"AI {pretty_cards(res.revealed_hands[ai_seat])} ({a_cat})"
                )
            print(f"  本手结果: 你 {human_bb:+.1f} BB | 本场累计: {session_bb:+.1f} BB")

            profile.record_hand(env.history, human_seat, res, bb=env.bb)
            for enc, act, old_lp, old_v in ai_steps:
                pending_transitions.append(PPOTransition(enc, act, old_lp, old_v, ai_bb))

            if hand_num % adapt_every == 0 and pending_transitions:
                m = online_adapt_step(agent, optimizer, pending_transitions)
                last_kl = m["kl"]
                pending_transitions.clear()
                print(f"  [在线适应已更新] KL偏离={last_kl:.4f} | policy_loss={m['policy_loss']:.3f}")

            agent.save_adapter(adapter_path, metadata={"hands": profile.hands, "last_kl": last_kl})
            profile.save(stats_path)
            print("  AI 画像:", profile.summary_line())
            hand_num += 1
    except (EOFError, KeyboardInterrupt):
        print(f"\n对局结束：共 {hand_num - 1} 手，本场净胜 {session_bb:+.1f} BB。档案已保存到 {PROFILES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", default="mu_niu")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--adapt-every", type=int, default=5)
    parser.add_argument("--hide-ai", action="store_true")
    args = parser.parse_args()
    play_cli(
        player_name=args.player,
        ckpt_path=args.ckpt,
        adapt_every=args.adapt_every,
        show_ai=not args.hide_ai,
    )
