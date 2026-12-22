import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.minervini.pullback import detect_pullback


def make_pullback_frame():
    dates = pd.bdate_range("2026-09-01", periods=60)
    close = np.full(60, 100.0)
    frame = pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(60, 1_000_000.0),
        },
        index=dates,
    )
    frame.iloc[40, frame.columns.get_loc("high")] = 110.0
    frame.iloc[56:59, frame.columns.get_loc("volume")] = 700_000.0
    frame.iloc[-1] = {
        "open": 101.0,
        "high": 104.0,
        "low": 98.0,
        "close": 103.0,
        "volume": 1_500_000.0,
    }
    return frame


class PullbackResumeRegressions(unittest.TestCase):
    def test_live_candidate_is_not_a_completed_resume_signal(self):
        result = detect_pullback(make_pullback_frame(), allow_resume=False, proximity_pct=3.0)
        self.assertTrue(result.pullback_active)
        self.assertTrue(result.resume_candidate)
        self.assertFalse(result.resume_signal)

    def test_resume_candle_high_is_excluded_from_prior_pullback_high(self):
        frame = make_pullback_frame()
        frame.iloc[-1, frame.columns.get_loc("high")] = 120.0
        result = detect_pullback(frame, allow_resume=False, proximity_pct=3.0)
        self.assertEqual(result.pullback_high, 110.0)

    def test_resume_volume_threshold_must_exceed_one(self):
        with self.assertRaises(ValueError):
            detect_pullback(make_pullback_frame(), resume_volume_threshold=1.0)

    def test_intraday_data_is_rejected_as_daily_input(self):
        frame = make_pullback_frame()
        frame.index = pd.date_range(frame.index[0], periods=len(frame), freq="5min")
        with self.assertRaisesRegex(ValueError, "Daily OHLCV data expected"):
            detect_pullback(frame)


if __name__ == "__main__":
    unittest.main()
