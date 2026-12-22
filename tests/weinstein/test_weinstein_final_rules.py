import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from minervini_v2.analysis.weinstein import analyze_weinstein_stages, detect_weinstein_stage2
from minervini_v2.analysis.weinstein._core import _weekly_bars


def daily_frame(weeks=90, trend=0.006):
    dates = pd.bdate_range("2024-01-01", periods=weeks * 5)
    close = 50.0 * np.power(1.0 + trend, np.arange(len(dates)) / 5.0)
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(dates), 1_000_000.0),
        },
        index=dates,
    )


class WeinsteinFinalRuleTests(unittest.TestCase):
    def test_stage2_continuation_does_not_need_a_new_breakout_each_week(self):
        dates = pd.date_range("2024-01-05", periods=80, freq="W-FRI")
        close = np.linspace(50.0, 110.0, len(dates))
        close[-1] = 104.0
        weekly = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )
        result = detect_weinstein_stage2(weekly)
        self.assertFalse(result["conditions"]["breakout_above_prior_resistance"])
        self.assertTrue(result["conditions"]["price_above_30_week_average"])
        self.assertTrue(result["conditions"]["30_week_average_rising"])
        self.assertTrue(result["conditions"]["positive_13_week_price_trend"])
        self.assertTrue(result["is_stage"])

    def test_friday_daily_bar_is_not_assumed_complete_before_close(self):
        dates = pd.bdate_range(end="2026-12-18", periods=260)
        close = np.linspace(50.0, 100.0, len(dates))
        frame = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(dates), 500_000.0),
            },
            index=dates,
        )
        market_now = datetime(2026, 12, 18, 11, 0, tzinfo=ZoneInfo("America/New_York"))
        with patch(
            "minervini_v2.analysis.weinstein._core.now_et",
            return_value=market_now,
        ):
            weekly = _weekly_bars(frame, market_session=None)
        self.assertEqual(len(weekly), 51)

    def test_early_close_after_hours_keeps_completed_shortened_week(self):
        dates = pd.bdate_range(end="2026-12-24", periods=260)
        close = np.linspace(50.0, 100.0, len(dates))
        frame = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(dates), 500_000.0),
            },
            index=dates,
        )
        # _weekly_bars receives normalized title-case columns. The source
        # normalizer is exercised by the other integration tests.
        # NYSE closes at 13:00 ET on 2026-12-24. At 14:00 the Thursday
        # candle is complete and is the final scheduled session of that week.
        market_now = datetime(2026, 12, 24, 14, 0, tzinfo=ZoneInfo("America/New_York"))
        with patch(
            "minervini_v2.analysis.weinstein._core.now_et",
            return_value=market_now,
        ):
            weekly = _weekly_bars(frame, market_session="AFTER_HOURS")
        self.assertEqual(weekly.index[-1], pd.Timestamp("2026-12-25"))

    def test_all_four_stage_reports_remain_visible_and_scores_are_not_probabilities(self):
        result = analyze_weinstein_stages(daily_frame(), market_session="CLOSED")
        self.assertEqual(
            set(result["stage_results"]),
            {"STAGE_1", "STAGE_2", "STAGE_3", "STAGE_4"},
        )
        self.assertFalse(result["scores_are_probabilities"])
        self.assertFalse(result["thresholds_are_source_rules"])
        for report in result["stage_results"].values():
            if report["available"]:
                self.assertEqual(report["maximum_score"], 100.0)
                self.assertEqual(sum(report["condition_weights"].values()), 100)
        self.assertIn(
            result["classification_status"],
            {"CONFIRMED", "CONFLICTED", "PROVISIONAL", "UNAVAILABLE"},
        )
        self.assertEqual(
            result["stage2_confirmed"],
            result["stage"] == "STAGE_2" and result["is_confirmed"],
        )

    def test_stage1_volume_drying_is_visible_but_not_required(self):
        result = analyze_weinstein_stages(daily_frame(weeks=90), market_session="CLOSED")
        stage1 = result["stage_results"]["STAGE_1"]
        if stage1["available"]:
            self.assertIn("volume_drying_up", stage1["conditions"])
            self.assertNotIn("volume_drying_up", stage1["required_conditions"])
            self.assertEqual(stage1["condition_weights"]["volume_drying_up"], 5)
            self.assertEqual(stage1["maximum_score"], 100.0)
            self.assertIn("volume_drying_up_observation_only", stage1["metrics"])
            self.assertFalse(stage1["metrics"]["volume_pattern_is_qualification_rule"])


if __name__ == "__main__":
    unittest.main()
