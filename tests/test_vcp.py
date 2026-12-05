import unittest

import pandas as pd

from minervini_v2.analysis.vcp import analyze_vcp, vcp_path_passed


def make_vcp_frame(current_volume=1500.0):
    index = pd.date_range("2026-01-01", periods=65, freq="B")
    frame = pd.DataFrame(
        {
            "open": [99.8] * 65,
            "high": [100.5] * 65,
            "low": [99.5] * 65,
            "close": [100.0] * 65,
            "volume": [1000.0] * 65,
        },
        index=index,
    )
    # 60-bar range: 110 to 90.
    frame.iloc[5, frame.columns.get_loc("high")] = 110.0
    frame.iloc[6, frame.columns.get_loc("low")] = 90.0
    # 25-bar range: 105 to 95.
    frame.iloc[40, frame.columns.get_loc("high")] = 105.0
    frame.iloc[41, frame.columns.get_loc("low")] = 95.0
    # 10-bar range: 103 to 97.
    frame.iloc[55, frame.columns.get_loc("high")] = 103.0
    frame.iloc[56, frame.columns.get_loc("low")] = 97.0
    frame.iloc[54:64, frame.columns.get_loc("volume")] = 700.0
    frame.iloc[59:64, frame.columns.get_loc("volume")] = 600.0
    # Latest bar is excluded from all prior contraction and baseline windows.
    frame.iloc[-1, frame.columns.get_loc("open")] = 103.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 104.5
    frame.iloc[-1, frame.columns.get_loc("low")] = 102.0
    frame.iloc[-1, frame.columns.get_loc("close")] = 104.0
    frame.iloc[-1, frame.columns.get_loc("volume")] = current_volume
    return frame


class VCPReferenceTests(unittest.TestCase):
    def test_all_five_reference_conditions_pass(self):
        result = analyze_vcp(make_vcp_frame())
        self.assertTrue(result["is_vcp"])
        self.assertTrue(result["breakout_triggered_today"])
        self.assertTrue(all(result["conditions"].values()))
        self.assertNotIn("swings", result)
        self.assertNotIn("contraction_count", result)
        self.assertTrue(vcp_path_passed(result))
        self.assertAlmostEqual(result["contractions_pct"]["60_bar"], 22.2222, places=3)
        self.assertAlmostEqual(result["contractions_pct"]["25_bar"], 10.5263, places=3)
        self.assertAlmostEqual(result["contractions_pct"]["10_bar"], 6.1856, places=3)

    def test_breakout_requires_more_than_1_4_times_prior_volume(self):
        result = analyze_vcp(make_vcp_frame(current_volume=1300.0))
        self.assertFalse(result["is_vcp"])
        self.assertFalse(result["conditions"]["breakout"])
        self.assertFalse(vcp_path_passed(result))

    def test_latest_bar_is_not_used_in_pivot_or_contraction_windows(self):
        frame = make_vcp_frame()
        frame.iloc[-1, frame.columns.get_loc("high")] = 500.0
        result = analyze_vcp(frame)
        self.assertEqual(result["pivot_resistance"], 103.0)

    def test_64_bars_are_sufficient_for_the_60_bar_prior_window(self):
        result = analyze_vcp(make_vcp_frame().tail(64))
        self.assertTrue(result["is_vcp"])

    def test_insufficient_history_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_vcp(make_vcp_frame().tail(60))


if __name__ == "__main__":
    unittest.main()
