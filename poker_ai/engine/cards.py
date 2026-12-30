"""52 张扑克牌编码、5/7 张牌力评估与 169 桶花色对称起手牌映射。

这是生产包 `poker_ai` 的第一块底层模块，后续的牌桌状态机、特征抽取器、
Self-Play 训练和在线牌桌都会直接复用这里的函数。

牌面整数编码（0..51）：
  rank = card // 4  -> 0..12 依次对应 2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A
  suit = card % 4   -> 0..3  依次对应 c(梅花), d(方片), h(红桃), s(黑桃)

完成 3 处 TODO 后运行验证：
  .venv/bin/python -B harness.py grade ex03
"""

from collections import Counter
from itertools import combinations


RANKS = "23456789TJQKA"
SUITS = "cdhs"

HIGH_CARD = 0
ONE_PAIR = 1
TWO_PAIR = 2
THREE_OF_A_KIND = 3
STRAIGHT = 4
FLUSH = 5
FULL_HOUSE = 6
FOUR_OF_A_KIND = 7
STRAIGHT_FLUSH = 8

CATEGORY_NAMES = (
    "High Card",
    "One Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
)


def make_card(rank_idx, suit_idx):
    if not (0 <= rank_idx < 13 and 0 <= suit_idx < 4):
        raise ValueError(f"invalid rank/suit: {(rank_idx, suit_idx)}")
    return rank_idx * 4 + suit_idx


def rank_of(card):
    return card // 4


def suit_of(card):
    return card % 4


def parse_card(text):
    if len(text) != 2 or text[0] not in RANKS or text[1] not in SUITS:
        raise ValueError(f"invalid card string: {text!r}")
    return make_card(RANKS.index(text[0]), SUITS.index(text[1]))


def parse_cards(text):
    return tuple(parse_card(tok) for tok in text.split())


def format_card(card):
    return RANKS[rank_of(card)] + SUITS[suit_of(card)]


def format_cards(cards):
    return " ".join(format_card(c) for c in cards)


def _build_preflop_vocab():
    keys = []
    for high in range(12, -1, -1):
        keys.append(RANKS[high] + RANKS[high])
        for low in range(high - 1, -1, -1):
            keys.append(RANKS[high] + RANKS[low] + "s")
            keys.append(RANKS[high] + RANKS[low] + "o")
    return {k: idx for idx, k in enumerate(keys)}


# 169 种花色无关起手牌的确定性 FID 映射（0..168），可直接喂给 nn.Embedding(169, d)。
PREFLOP_KEY_TO_ID = _build_preflop_vocab()


def evaluate_5(cards):
    """评估恰好 5 张不同扑克牌的牌力，返回可直接比较大小（<, ==, >）的元组。

    返回值格式 `(category, *tiebreakers)`：
      - STRAIGHT_FLUSH (8): (8, high_rank)         例: 皇家同花顺 (8, 12)，A2345同花顺 (8, 3)
      - FOUR_OF_A_KIND (7): (7, quad_rank, kicker)
      - FULL_HOUSE     (6): (6, trip_rank, pair_rank)
      - FLUSH          (5): (5, r1, r2, r3, r4, r5)  # 降序
      - STRAIGHT       (4): (4, high_rank)         # A2345 顺子 high_rank=3 (即5最大)
      - THREE_OF_A_KIND(3): (3, trip_rank, k1, k2)
      - TWO_PAIR       (2): (2, high_pair, low_pair, kicker)
      - ONE_PAIR       (1): (1, pair_rank, k1, k2, k3)
      - HIGH_CARD      (0): (0, r1, r2, r3, r4, r5)  # 降序

    实现提示：
      1. 抽出 5 个 rank（降序）和 5 个 suit；`is_flush = len(set(suits)) == 1`。
      2. 用 Counter(ranks) 按 `(出现次数, 点数)` 降序排序：
         `groups = sorted(Counter(ranks).items(), key=lambda kv: (kv[1], kv[0]), reverse=True)`
         这样 `counts = tuple(c for _, c in groups)` 和 `ordered = tuple(r for r, _ in groups)`
         会直接给出四条 (4,1)、葫芦 (3,2)、三条 (3,1,1)、两对 (2,2,1)、一对 (2,1,1,1) 的精确比较顺序。
      3. 当 `counts == (1, 1, 1, 1, 1)` 时判断顺子：
         - 普通顺子：`ordered[0] - ordered[4] == 4` -> `straight_high = ordered[0]`
         - 最小顺子 A-2-3-4-5：`ordered == (12, 3, 2, 1, 0)` -> `straight_high = 3`
    """
    if len(cards) != 5 or len(set(cards)) != 5:
        raise ValueError(f"evaluate_5 expects 5 distinct cards, got {cards!r}")
    # TODO 1: 实现 5 张牌牌力评估，返回 (category, *tiebreakers) 元组。
    ranks = sorted(rank_of(c) for c in cards)
    suits = [suit_of(c) for c in cards]
    is_flush = len(set(suits)) == 1
    groups = sorted(Counter(ranks).items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    counts = tuple(c for _, c in groups)
    ordered = tuple(r for r, _ in groups)
    straight_high = None
    if counts == (1, 1, 1, 1, 1):
        if ordered == (12, 3, 2, 1, 0):
            straight_high = 3
        elif ordered[0] - ordered[4] == 4:
            straight_high = ordered[0]
    if is_flush and straight_high is not None:
        return (STRAIGHT_FLUSH, straight_high)
    if counts == (4, 1):
        return (FOUR_OF_A_KIND, ordered[0], ordered[1])
    if counts == (3, 2):
        return (FULL_HOUSE, ordered[0], ordered[1])
    if is_flush:
        return (FLUSH, *ordered)
    if straight_high is not None:
        return (STRAIGHT, straight_high)
    if counts == (3, 1, 1):
        return (THREE_OF_A_KIND, ordered[0], ordered[1], ordered[2])
    if counts == (2, 2, 1):
        return (TWO_PAIR, ordered[0], ordered[1], ordered[2])
    if counts == (2, 1, 1, 1):
        return (ONE_PAIR, ordered[0], ordered[1], ordered[2], ordered[3])
    return (HIGH_CARD, *ordered)
    


def evaluate_hand(cards):
    """从 5~7 张不同牌中选出最强的 5 张组合并返回牌力元组。"""
    if not (5 <= len(cards) <= 7) or len(set(cards)) != len(cards):
        raise ValueError(f"evaluate_hand expects 5..7 distinct cards, got {cards!r}")
    # TODO 2: 用 combinations(cards, 5) 枚举所有 5 张组合，返回 evaluate_5 的最大值。
    return max(evaluate_5(hand) for hand in combinations(cards, 5))


def canonical_preflop_key(hole_cards):
    """将 2 张起手牌映射为花色对称的 169 桶规范名（与输入两张牌的先后顺序无关）。

    规则：
      - 对子：如 'AA', 'TT', '22'
      - 同花（大牌在前 + 's'）：如 'AKs', 'T9s'
      - 非同花（大牌在前 + 'o'）：如 'AKo', 'QJo'
    """
    if len(hole_cards) != 2 or hole_cards[0] == hole_cards[1]:
        raise ValueError(f"expected 2 distinct hole cards, got {hole_cards!r}")
    
    high, low = sorted(hole_cards, key=lambda c: rank_of(c), reverse=True)
    r_high = RANKS[rank_of(high)]
    r_low = RANKS[rank_of(low)]
    if rank_of(high) == rank_of(low):
        return r_high + r_low
    return r_high + r_low + ("s" if suit_of(high) == suit_of(low) else "o")
