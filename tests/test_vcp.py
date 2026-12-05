import unittest

import pandas as pd

from minervini_v2.analysis.vcp import analyze_vcp, vcp_path_passed


def make_vcp_frame(current_volume=2000.0):
    index = pd.date_range("2026-01-01", periods=71, freq="B")
    anchors = [
        (0, 100.0),
        (8, 120.0),   # T1 high
        (16, 90.0),   # T1 low: 25%
        (23, 115.0),  # T2 high
        (31, 100.0),  # T2 low: 13.04%
        (38, 118.0),  # T3 high
        (46, 110.0),  # T3 low: 6.78%
        (69, 119.0),  # pivot after the final contraction
        (70, 121.0),  # breakout day
    ]
    close = [0.0] * len(index)
    for (start, start_price), (end, end_price) in zip(anchors, anchors[1:]):
        distance = end - start
        for position in range(start, end + 1):
            fraction = (position - start) / distance
            close[position] = start_price + fraction * (end_price - start_price)

    frame = pd.DataFrame(
        {
            "open": [value - 0.1 for value in close],
            "high": [value + 0.2 for value in close],
            "low": [value - 0.2 for value in close],
            "close": close,
            "volume": [1000.0] * len(index),
        },
        index=index,
    )
    frame.iloc[8:17, frame.columns.get_loc("volume")] = 1200.0
    frame.iloc[23:32, frame.columns.get_loc("volume")] = 800.0
    frame.iloc[38:47, frame.columns.get_loc("volume")] = 500.0
    frame.iloc[-1, frame.columns.get_loc("open")] = 120.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 122.0
    frame.iloc[-1, frame.columns.get_loc("low")] = 119.5
    frame.iloc[-1, frame.columns.get_loc("close")] = 121.0
    frame.iloc[-1, frame.columns.get_loc("volume")] = current_volume
    return frame


class VCPReferenceTests(unittest.TestCase):
    def test_detects_three_sequential_contractions_and_volume_dry_up(self):
        result = analyze_vcp(make_vcp_frame())
        self.assertTrue(result["is_vcp"], result["reason"])
        self.assertTrue(result["breakout_triggered_today"])
        self.assertTrue(all(result["conditions"].values()))
        self.assertEqual(result["contraction_count"], 3)
        self.assertAlmostEqual(result["contractions_pct"]["T1"], 25.2912, places=3)
        self.assertAlmostEqual(result["contractions_pct"]["T2"], 13.3681, places=3)
        self.assertAlmostEqual(result["contractions_pct"]["T3"], 7.1066, places=3)
        self.assertTrue(result["volume_contraction"]["average_volume_decreases_each_contraction"])
        self.assertTrue(vcp_path_passed(result))

    def test_later_contraction_must_be_smaller_than_the_previous_one(self):
        frame = make_vcp_frame()
        frame.iloc[31, frame.columns.get_loc("low")] = 85.0
        result = analyze_vcp(frame)
        self.assertFalse(result["conditions"]["contract"])
        self.assertFalse(result["is_vcp"])

    def test_volume_must_dry_up_across_contractions(self):
        frame = make_vcp_frame()
        frame.iloc[38:47, frame.columns.get_loc("volume")] = 1300.0
        result = analyze_vcp(frame)
        self.assertFalse(result["conditions"]["dry"])
        self.assertFalse(result["is_vcp"])

    def test_breakout_requires_expanding_volume(self):
        result = analyze_vcp(make_vcp_frame(current_volume=1000.0))
        self.assertFalse(result["conditions"]["breakout"])
        self.assertFalse(result["is_vcp"])

    def test_latest_bar_does_not_change_historical_pivot(self):
        frame = make_vcp_frame()
        frame.iloc[-1, frame.columns.get_loc("high")] = 500.0
        result = analyze_vcp(frame)
        self.assertEqual(result["pivot_resistance"], 119.2)

    def test_fewer_than_two_contractions_do_not_qualify(self):
        frame = make_vcp_frame()
        recovery_start = float(frame.iloc[23]["close"])
        frame.iloc[23:, frame.columns.get_loc("close")] = [
            recovery_start + (position - 23) * 0.05
            for position in range(23, 71)
        ]
        frame["open"] = frame["close"] - 0.1
        frame["high"] = frame["close"] + 0.2
        frame["low"] = frame["close"] - 0.2
        result = analyze_vcp(frame)
        self.assertFalse(result["is_vcp"])
        self.assertLess(result["contraction_count"], 2)

    def test_insufficient_history_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_vcp(make_vcp_frame().tail(50))


if __name__ == "__main__":
    unittest.main()
