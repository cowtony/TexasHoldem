import unittest

import harness


class HarnessTest(unittest.TestCase):
    def test_progress_schema_valid(self):
        data = harness.validate_progress()
        self.assertEqual(data["schema_version"], 1)
        self.assertIn("stage", data["current"])

    def test_stage01_benchmark_passes(self):
        res = harness.bench_stage01_river_adaptation()
        self.assertTrue(res["passed"], res)
        self.assertGreater(res["folder_bluff_rate"], 0.8)
        self.assertLess(res["station_bluff_rate"], 0.2)

    def test_preflop_chart_6max_and_hu(self):
        c6 = harness.compute_preflop_chart(mode="6max", pos="BTN")
        self.assertEqual(len(c6["grid"]), 13)
        self.assertEqual(len(c6["grid"][0]), 13)
        chu = harness.compute_preflop_chart(mode="hu", pos="BB")
        # Top-left cell is AA: probabilities must sum to 1.
        self.assertAlmostEqual(sum(chu["grid"][0][0]), 1.0, places=4)
