from itertools import combinations
import unittest

from poker_ai.engine import cards as c


class CardsTest(unittest.TestCase):
    def test_nine_categories_strict_order(self):
        samples = [
            (c.HIGH_CARD, "As Kd 9c 6h 2s"),
            (c.ONE_PAIR, "Ah Ad Kc 8s 3d"),
            (c.TWO_PAIR, "Kh Kd 9c 9s 2d"),
            (c.THREE_OF_A_KIND, "Qh Qd Qc 7s 2h"),
            (c.STRAIGHT, "As 2d 3c 4h 5s"),
            (c.FLUSH, "As Js 8s 5s 2s"),
            (c.FULL_HOUSE, "Jh Jd Jc 4s 4h"),
            (c.FOUR_OF_A_KIND, "9h 9d 9c 9s Ah"),
            (c.STRAIGHT_FLUSH, "5s 4s 3s 2s As"),
            (c.STRAIGHT_FLUSH, "As Ks Qs Js Ts"),
        ]
        scores = [c.evaluate_5(c.parse_cards(hand)) for _, hand in samples]
        for (cat, _), score in zip(samples, scores):
            self.assertEqual(score[0], cat)
        for lo, hi in zip(scores, scores[1:]):
            self.assertLess(lo, hi)

    def test_seven_card_edge_cases(self):
        self.assertEqual(
            c.evaluate_hand(c.parse_cards("As Ks Qs Js Ts 2c 3d")),
            c.evaluate_hand(c.parse_cards("As Ks Qs Js Ts 4h 5c")),
        )
        self.assertEqual(
            c.evaluate_hand(c.parse_cards("As 2c 3d 4h 5s Kc Kd")),
            (c.STRAIGHT, 3),
        )
        self.assertEqual(
            c.evaluate_hand(c.parse_cards("Ah Ad Ac Kh Kd Kc 2s")),
            (c.FULL_HOUSE, 12, 11),
        )

    def test_canonical_169_exhaustive(self):
        seen = set()
        for a, b in combinations(range(52), 2):
            k1 = c.canonical_preflop_key((a, b))
            k2 = c.canonical_preflop_key((b, a))
            self.assertEqual(k1, k2)
            seen.add(k1)
        self.assertEqual(len(seen), 169)
        self.assertEqual(seen, set(c.PREFLOP_KEY_TO_ID.keys()))
