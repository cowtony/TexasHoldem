"""Minimal tabular CFR reference on 3-card Kuhn Poker (J, Q, K).

Demonstrates how Regret Matching + Average Strategy converges strictly to
the analytical Nash Equilibrium (GTO):
  - Player 1 expected value converges to exact -1/18 (-0.0556).
  - Player 2 facing a bet with Q calls with probability exact 1/3 (33.3%).
  - Player 2 with J bluffs after a check with probability exact 1/3 (33.3%).
"""

from itertools import permutations


CARDS = ("J", "Q", "K")
PASS, BET = 0, 1


class InfoSetNode:
    def __init__(self):
        self.regret_sum = [0.0, 0.0]
        self.strategy_sum = [0.0, 0.0]

    def current_strategy(self, reach_weight=0.0):
        pos = [max(r, 0.0) for r in self.regret_sum]
        norm = sum(pos)
        strat = [p / norm for p in pos] if norm > 0 else [0.5, 0.5]
        if reach_weight > 0.0:
            self.strategy_sum[0] += reach_weight * strat[0]
            self.strategy_sum[1] += reach_weight * strat[1]
        return strat

    def average_strategy(self):
        norm = sum(self.strategy_sum)
        if norm <= 0.0:
            return [0.5, 0.5]
        return [s / norm for s in self.strategy_sum]


def _cfr(nodes, cards, history, p0, p1):
    plays = len(history)
    player = plays % 2
    opp = 1 - player

    # Terminal payoffs for the active player at this node.
    if plays >= 2:
        if history[-1] == "p":
            if history == "pp":
                return 1.0 if cards[player] > cards[opp] else -1.0
            # Opponent folded to our bet -> we win +1 (their ante).
            return 1.0
        if history.endswith("bb"):
            return 2.0 if cards[player] > cards[opp] else -2.0

    info_key = f"{CARDS[cards[player]]}:{history}"
    node = nodes.setdefault(info_key, InfoSetNode())
    strat = node.current_strategy(reach_weight=(p0 if player == 0 else p1))

    action_utils = [0.0, 0.0]
    node_util = 0.0
    for a, ch in ((PASS, "p"), (BET, "b")):
        if player == 0:
            action_utils[a] = -_cfr(nodes, cards, history + ch, p0 * strat[a], p1)
        else:
            action_utils[a] = -_cfr(nodes, cards, history + ch, p0, p1 * strat[a])
        node_util += strat[a] * action_utils[a]

    opp_reach = p1 if player == 0 else p0
    for a in (PASS, BET):
        node.regret_sum[a] += opp_reach * (action_utils[a] - node_util)
    return node_util


def solve_kuhn_cfr(iterations=20000):
    """Run exact Kuhn Poker CFR over all 6 deals per iteration. Returns `(p0_ev, nodes)`."""
    nodes = {}
    deals = list(permutations((0, 1, 2), 2))
    total_util = 0.0
    for _ in range(iterations):
        for deal in deals:
            total_util += _cfr(nodes, deal, "", 1.0, 1.0)
    return total_util / (iterations * len(deals)), nodes


if __name__ == "__main__":
    ev, nodes = solve_kuhn_cfr(iterations=20000)
    print(f"Kuhn Poker CFR (20,000 轮) | 先手期望收益 = {ev:.4f} (精确 GTO 理论值 -1/18 = {-1/18:.4f})")
    for key in sorted(nodes):
        avg = nodes[key].average_strategy()
        print(f"  {key:6s} -> Pass/Fold {avg[0]:5.1%} | Bet/Call {avg[1]:5.1%}")
