import unittest

import pandas as pd

from minervini_v2.analysis.vcp import analyze_vcp, vcp_path_passed


def make_vcp_frame(current_volume=1500.0):
    index = pd.date_range("2026-01-01", periods=61, freq="B")
    frame = pd.DataFrame(
        {
            "open": [105.0] * 61,
            "high": [106.0] * 61,
            "low": [104.0] * 61,
            "close": [105.0] * 61,
            "volume": [1000.0] * 61,
        },
        index=index,
    )

    # The prior 60-bar range is 120 to 90 (33.33%).
    frame.iloc[0, frame.columns.get_loc("high")] = 120.0
    frame.iloc[0, frame.columns.get_loc("low")] = 90.0

    # The prior 25-bar range is 115 to 100 (15%).
    frame.iloc[35:50, frame.columns.get_loc("high")] = 115.0
    frame.iloc[35:50, frame.columns.get_loc("low")] = 100.0

    # The prior 10-bar range is 118 to 110 (7.27%).
    frame.iloc[50:60, frame.columns.get_loc("high")] = 118.0
    frame.iloc[50:60, frame.columns.get_loc("low")] = 110.0
    frame.iloc[50:60, frame.columns.get_loc("open")] = 114.0
    frame.iloc[50:60, frame.columns.get_loc("close")] = 114.0

    # Volume dry-up is measured against the prior 50 bars.
    frame.iloc[50:55, frame.columns.get_loc("volume")] = 700.0
    frame.iloc[55:60, frame.columns.get_loc("volume")] = 500.0

    # The latest bar is excluded from all historical ranges and pivot.
    frame.iloc[-1, frame.columns.get_loc("open")] = 118.8
    frame.iloc[-1, frame.columns.get_loc("high")] = 120.0
    frame.iloc[-1, frame.columns.get_loc("low")] = 118.5
    frame.iloc[-1, frame.columns.get_loc("close")] = 119.0
    frame.iloc[-1, frame.columns.get_loc("volume")] = current_volume
    return frame


class VCPReferenceTests(unittest.TestCase):
    def test_applies_original_60_25_10_ranges_and_10_5_volume_dry_up(self):
        result = analyze_vcp(make_vcp_frame())
        self.assertTrue(result["is_vcp"], result["reason"])
        self.assertTrue(result["breakout_triggered_today"])
        self.assertTrue(all(result["conditions"].values()))
        self.assertEqual(result["contraction_count"], 3)
        self.assertAlmostEqual(result["contractions_pct"]["60D"], 33.3333, places=3)
        self.assertAlmostEqual(result["contractions_pct"]["25D"], 18.0, places=3)
        self.assertAlmostEqual(result["contractions_pct"]["10D"], 7.2727, places=3)
        self.assertTrue(result["volume_contraction"]["a10_below_85pct_v50"])
        self.assertTrue(result["volume_contraction"]["a5_below_80pct_v50"])
        self.assertTrue(vcp_path_passed(result))

    def test_final_10_bar_range_must_not_exceed_10_percent(self):
        frame = make_vcp_frame()
        frame.iloc[50:60, frame.columns.get_loc("low")] = 105.0
        result = analyze_vcp(frame)
        self.assertFalse(result["conditions"]["contract"])
        self.assertFalse(result["is_vcp"])

    def test_both_10_and_5_bar_volume_dry_up_conditions_are_required(self):
        frame = make_vcp_frame()
        frame.iloc[55:60, frame.columns.get_loc("volume")] = 1000.0
        result = analyze_vcp(frame)
        self.assertFalse(result["conditions"]["dry"])
        self.assertFalse(result["volume_contraction"]["a5_below_80pct_v50"])
        self.assertFalse(result["is_vcp"])

    def test_breakout_requires_more_than_1_4_times_prior_50_bar_volume(self):
        result = analyze_vcp(make_vcp_frame(current_volume=1200.0))
        self.assertFalse(result["conditions"]["breakout"])
        self.assertFalse(result["is_vcp"])

    def test_extended_session_cannot_confirm_vcp_breakout(self):
        result = analyze_vcp(make_vcp_frame(), allow_breakout=False)
        self.assertFalse(result["is_vcp"])
        self.assertFalse(result["conditions"]["breakout"])
        self.assertFalse(result["breakout"]["evaluated"])
        self.assertEqual(result["pattern_state"], "VCP_WAITING_BREAKOUT")

    def test_pivot_uses_prior_10_bars_and_excludes_current_bar(self):
        frame = make_vcp_frame()
        frame.iloc[-1, frame.columns.get_loc("high")] = 500.0
        result = analyze_vcp(frame)
        self.assertEqual(result["pivot_resistance"], 118.0)

    def test_pivot_proximity_uses_the_supplied_asymmetric_bounds(self):
        frame = make_vcp_frame()
        frame.iloc[-1, frame.columns.get_loc("open")] = 113.5
        frame.iloc[-1, frame.columns.get_loc("low")] = 113.0
        frame.iloc[-1, frame.columns.get_loc("close")] = 114.0
        result = analyze_vcp(frame)
        self.assertTrue(result["conditions"]["near"])

        frame.iloc[-1, frame.columns.get_loc("close")] = 121.0
        frame.iloc[-1, frame.columns.get_loc("high")] = 122.0
        result = analyze_vcp(frame)
        self.assertFalse(result["conditions"]["near"])

    def test_insufficient_history_requires_60_prior_bars_and_current_bar(self):
        with self.assertRaises(ValueError):
            analyze_vcp(make_vcp_frame().tail(60))


if __name__ == "__main__":
    unittest.main()
