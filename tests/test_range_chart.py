from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from poker_ai.serving.range_chart import generate_range_chart_html


class RangeChartTest(unittest.TestCase):
    def test_generates_proportional_html_for_hu_and_6max(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "ranges.html"
            dest, scenarios = generate_range_chart_html(out_path=out)
            self.assertTrue(dest.exists())
            # 2..10 players -> sum_{n=2}^{10} 2*(n-1) = 90 scenarios covering every valid table size & position
            self.assertEqual(len(scenarios), 90)
            seen_players = {sc["players"] for sc in scenarios}
            self.assertEqual(seen_players, set(range(2, 11)))
            for sc in scenarios:
                self.assertEqual(len(sc["cells"]), 169)
                self.assertIn(sc["players"], range(2, 11))
                self.assertIn(sc["situation"], ("open", "vs_open"))
                self.assertTrue(sc["pos"])
                sm = sc["summary"]
                self.assertAlmostEqual(sm["fold_pct"] + sm["call_pct"] + sm["raise_pct"], 100.0, delta=0.1)
            html = dest.read_text(encoding="utf-8")
            self.assertIn("linear-gradient(90deg", html)
            self.assertIn("2 人单挑 · 大盲位 (BB) 面对 BTN 加注", html)
            self.assertIn("6 人桌 · 庄位 (BTN) 率先开池", html)
            self.assertIn("10 人满桌 · 枪口位 (UTG) 率先开池", html)
            self.assertIn("10 人满桌 · 枪口+2 (UTG+2) 率先开池", html)
            self.assertIn("10 人满桌 · 低劫持 (LJ) 面对 UTG 加注", html)
            self.assertTrue(out.with_name("ranges_data.js").exists())
