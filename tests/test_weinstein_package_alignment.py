import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.weinstein import analyze_weinstein_stages
from minervini_v2.analysis.weinstein.stage1 import detect_weinstein_stage1
from minervini_v2.analysis.weinstein.stage2 import detect_weinstein_stage2
from minervini_v2.analysis.weinstein.stage3 import detect_weinstein_stage3
from minervini_v2.analysis.weinstein.stage4 import detect_weinstein_stage4


def weekly_frame(close):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(len(close), 100_000.0),
        },
        index=pd.date_range("2010-01-01", periods=len(close), freq="W-FRI"),
    )


class WeinsteinPackageAlignmentTests(unittest.TestCase):
    def test_stage2_reports_higher_highs_and_higher_lows_as_supporting_structure(self):
        weeks = pd.date_range("2020-01-03", periods=50, freq="W-FRI")
        close = np.linspace(50.0, 100.0, len(weeks))
        frame = pd.DataFrame({
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(len(close), 100_000.0),
        }, index=weeks)
        result = detect_weinstein_stage2(frame)
        self.assertTrue(result["is_stage"])
        self.assertTrue(result["metrics"]["higher_highs_last_4w_vs_prior_4w"])
        self.assertTrue(result["metrics"]["higher_lows_last_4w_vs_prior_4w"])
        self.assertTrue(result["metrics"]["higher_highs_higher_lows_supporting_evidence"])

    def test_established_stage_two_does_not_need_a_fresh_breakout_or_volume_spike(self):
        close = np.linspace(50.0, 120.0, 110)
        close[-2] = close[-3] * 0.995
        close[-1] = close[-2] * 0.995
        result = detect_weinstein_stage2(weekly_frame(close))
        self.assertTrue(result["conditions"]["price_above_30_week_average"])
        self.assertTrue(result["conditions"]["30_week_average_rising"])
        self.assertTrue(result["conditions"]["positive_13_week_price_trend"])
        self.assertFalse(result["conditions"]["breakout_above_prior_resistance"])
        self.assertFalse(result["conditions"]["breakout_volume_expansion"])
        self.assertTrue(result["is_stage"])

    def test_detector_parameters_reject_booleans_and_invalid_thresholds(self):
        weekly = weekly_frame(np.linspace(50.0, 120.0, 110))
        with self.assertRaises(ValueError):
            detect_weinstein_stage1(weekly, base_weeks=True)
        with self.assertRaises(ValueError):
            detect_weinstein_stage2(weekly, breakout_lookback=True)
        with self.assertRaisesRegex(ValueError, "must be > 1.0"):
            detect_weinstein_stage2(weekly, min_breakout_volume_ratio=1.0)
        with self.assertRaises(ValueError):
            detect_weinstein_stage3(weekly, range_lookback=12)
        with self.assertRaises(ValueError):
            detect_weinstein_stage4(weekly, threshold=101.0)

    def test_classifier_reports_non_probability_score_margin_as_diagnostic(self):
        dates = pd.bdate_range("2023-01-02", periods=700)
        dates = dates[: len(dates) - (dates[-1].weekday() - 4) % 7]
        close = np.linspace(40.0, 100.0, len(dates))
        daily = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(len(close), 500_000.0),
            },
            index=dates,
        )
        result = analyze_weinstein_stages(daily, market_session="CLOSED")
        self.assertIn("score_margin_diagnostic_only", result)
        self.assertFalse(result["scores_are_probabilities"])
        self.assertEqual(result["qualification_role"], "qualification_gate")


    def test_stage4_uses_confirmed_weekly_swing_highs_and_lows(self):
        index = pd.date_range("2024-01-05", periods=70, freq="W-FRI")
        positions = np.arange(len(index), dtype=float)
        close = 150.0 - 0.8 * positions + 5.0 * np.sin(positions * np.pi / 4.0)
        frame = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close + 1.0,
                "Low": close - 1.0,
                "Close": close,
                "Volume": np.full(len(close), 100_000.0),
            },
            index=index,
        )

        result = detect_weinstein_stage4(frame)

        self.assertTrue(result["metrics"]["lower_highs"])
        self.assertTrue(result["metrics"]["lower_lows"])
        self.assertTrue(result["metrics"]["price_structure_confirmed"])
        highs = result["metrics"]["confirmed_swing_highs_last_two"]
        lows = result["metrics"]["confirmed_swing_lows_last_two"]
        self.assertEqual(len(highs), 2)
        self.assertEqual(len(lows), 2)
        self.assertLess(highs[-1], highs[-2])
        self.assertLess(lows[-1], lows[-2])


if __name__ == "__main__":
    unittest.main()
