"""固定河牌的双人练习。用 lesson.py 的同一张稀疏表学习两种行为。"""

import argparse
import json
import math
from pathlib import Path
import random

import torch

from labs.lesson import learn, make_table


NAMES = ("青松", "白露", "赤狐", "你")
HUMAN = 3
FOLD, BLUFF = 0, 1
POT = BET = 100
BOARD = "Ks 9d 7c 4h 2s"
DEFENDER = "Kc Td"
STRONG, AIR = "Kh Kd", "Qc Jh"
PROFILE = Path(__file__).with_name("profile.json")


def bluff_ev(p_fold):
    # 相对过牌，空气牌被跟一定输。
    return p_fold * POT - (1 - p_fold) * BET


def call_ev(p_bluff):
    # 相对弃牌，抓到诈唬赢底池和对手的下注，抓错损失跟注额。
    return p_bluff * (POT + BET) - (1 - p_bluff) * BET


def action_rate(ev):
    # 教学用的平滑策略：收益越高越常出手，留一点随机性继续收集样本。
    return 0.05 + 0.90 / (1 + math.exp(-ev / 20))


class Agent:
    def __init__(self):
        self.table = make_table(2 * len(NAMES))
        with torch.no_grad():
            self.table.weight[BLUFF::2] = math.log(0.5)  # 初始诈唬估计 1/3
        self.sgd = torch.optim.SGD(self.table.parameters(), lr=0.4)
        self.seen = [0] * self.table.num_embeddings

    def probability(self, opponent, event):
        row = 2 * opponent + event
        return self.table.weight[row, 0].detach().sigmoid().item()

    def observe(self, opponent, event, happened):
        row = 2 * opponent + event
        learn(self.table, self.sgd, [row], [float(happened)])
        self.seen[row] += 1

    def bet_rate(self, opponent, strong):
        if strong:
            return 1.0
        return action_rate(bluff_ev(self.probability(opponent, FOLD)))

    def call_rate(self, opponent):
        return action_rate(call_ev(self.probability(opponent, BLUFF)))

    def report(self, opponent):
        n, m = self.seen[2 * opponent:2 * opponent + 2]
        return (f"估计弃牌 {self.probability(opponent, FOLD):.0%} ({n} 次) "
                f"→ 空气牌下注 {self.bet_rate(opponent, False):.0%}  |  "
                f"估计下注中诈唬 {self.probability(opponent, BLUFF):.0%} ({m} 次摊牌) "
                f"→ 抓诈唬 {self.call_rate(opponent):.0%}")


def settle(attacker, defender, strong, bet, call, agents):
    """只有裁判知道双方底牌。返回进攻方的净筹码，含各自投入的半个底池。"""
    if bet:
        if attacker != HUMAN:
            agents[attacker].observe(defender, FOLD, not call)
        if call and defender != HUMAN:
            agents[defender].observe(attacker, BLUFF, not strong)
    won = strong or (bet and not call)
    amount = POT // 2 + (BET if bet and call else 0)
    return amount if won else -amount


def train(hands, seed):
    rng = random.Random(seed)
    agents = [Agent() for _ in range(3)]
    chips = [0, 0, 0]
    for hand in range(1, hands + 1):
        a, d = rng.sample(range(3), 2)
        strong = rng.random() < 0.5
        bet = rng.random() < agents[a].bet_rate(d, strong)
        call = bet and rng.random() < agents[d].call_rate(a)
        delta = settle(a, d, strong, bet, call, agents)
        chips[a] += delta
        chips[d] -= delta
        if hand in (30, 300, hands):
            print(f"\n第 {hand} 手 | 净筹码：{dict(zip(NAMES[:3], chips))}")
            for i, agent in enumerate(agents):
                peer = (i + 1) % 3
                print(f"{NAMES[i]} 对 {NAMES[peer]}：{agent.report(peer)}")
    return agents, chips


def save_profile(agent, path):
    # 无动量 SGD，跨局只需保留两行参数和样本量，不保存手牌。
    rows = slice(2 * HUMAN, 2 * HUMAN + 2)
    data = {"scores": agent.table.weight[rows].detach().tolist(), "seen": agent.seen[rows]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def load_profile(path):
    agent = Agent()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        with torch.no_grad():
            agent.table.weight[2 * HUMAN:] = torch.tensor(data["scores"])
        agent.seen[2 * HUMAN:] = data["seen"]
    return agent


def ask(prompt):
    while True:
        reply = input(prompt + "  [q] 退出 > ").strip().lower()
        if reply in ("1", "2"):
            return reply == "1"
        if reply == "q":
            raise EOFError


def play(path=PROFILE):
    bot = load_profile(path)
    chips = 0
    print("河牌单挑 | 虚拟筹码 | 双方已投 50，底池 100，只能下注 100，不可加注。")
    print(f"进攻方随机拿 {STRONG}（三条）或 {AIR}（空气），各一半；防守方固定 {DEFENDER}（一对）。")
    print("过牌直接摊牌。赤狐的强牌总下注，空气牌看对手决定。")
    print("0 次表示还没有样本，显示的是初始猜测。")
    print(f"仅在本机保存你对应的两个分数与样本数：{path}")
    print("赤狐对你：", bot.report(HUMAN))
    hand = 1
    try:
        while True:
            strong = random.random() < 0.5
            attack = hand % 2 == 1
            cards = STRONG if strong else AIR
            print(f"\n第 {hand} 手 | 公共牌 {BOARD} | 你的手牌 {cards if attack else DEFENDER}")
            if attack:
                a, d = HUMAN, 2
                bet = ask("你进攻：[1] 下注 100  [2] 过牌")
                call = bet and random.random() < bot.call_rate(HUMAN)
                if bet:
                    print("赤狐跟注" if call else "赤狐弃牌")
                else:
                    print("过牌摊牌")
            else:
                a, d = 2, HUMAN
                bet = random.random() < bot.bet_rate(HUMAN, strong)
                call = bet and ask("赤狐下注 100：[1] 跟注  [2] 弃牌")
                if not bet:
                    print("赤狐过牌，直接摊牌")
                if call or not bet:
                    print("赤狐摊牌：", cards)
            delta = settle(a, d, strong, bet, call, {2: bot})
            net = delta if attack else -delta
            chips += net
            save_profile(bot, path)
            print(f"本手 {net:+} | 本场净筹码 {chips:+}")
            print("赤狐对你：", bot.report(HUMAN))
            hand += 1
    except (EOFError, KeyboardInterrupt):
        print(f"\n已完成 {hand - 1} 手，本场净筹码 {chips:+}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "play"))
    parser.add_argument("--hands", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "play":
        play()
    else:
        train(args.hands, args.seed)
