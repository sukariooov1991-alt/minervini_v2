import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.analysis.weinstein import analyze_weinstein_stages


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


class WeinsteinStageFilterTests(unittest.TestCase):
    def test_all_four_stages_are_reported_independently(self):
        result = analyze_weinstein_stages(daily_frame())
        self.assertEqual(
            set(result["stage_results"]),
            {"STAGE_1", "STAGE_2", "STAGE_3", "STAGE_4"},
        )
        self.assertEqual(result["qualification_role"], "diagnostic_only")
        self.assertIn("stage", result)
        for report in result["stage_results"].values():
            self.assertIn("is_stage", report)
            self.assertIn("conditions", report)
            self.assertIn("metrics", report)

    def test_sustained_uptrend_confirms_weinstein_stage2(self):
        result = analyze_weinstein_stages(daily_frame(weeks=90, trend=0.012))
        stage2 = result["stage_results"]["STAGE_2"]
        self.assertTrue(stage2["available"])
        self.assertTrue(stage2["conditions"]["price_above_30_week_average"])
        self.assertTrue(stage2["conditions"]["30_week_average_rising"])
        self.assertTrue(stage2["conditions"]["positive_13_week_price_trend"])
        self.assertTrue(stage2["is_stage"])
        self.assertEqual(result["stage"], "STAGE_2")

    def test_incomplete_current_week_is_not_used(self):
        frame = daily_frame(weeks=70)
        last_week = frame.index[-1].date()
        frame = frame.loc[frame.index.date < last_week]
        result = analyze_weinstein_stages(frame, market_session="CLOSED")
        # The last available daily bar is Thursday, so that partial week is excluded.
        self.assertEqual(result["completed_weekly_bars"], 69)

    def test_regular_session_excludes_current_week_even_on_friday(self):
        frame = daily_frame(weeks=70)
        market_now = datetime.combine(
            frame.index[-1].date(), datetime.min.time()
        ).replace(tzinfo=ZoneInfo("America/New_York"))
        with patch("minervini_v2.analysis.weinstein.now_et", return_value=market_now):
            result = analyze_weinstein_stages(frame, market_session="REGULAR")
        self.assertEqual(result["completed_weekly_bars"], 69)

    def test_short_history_returns_explicit_insufficient_data_not_exception(self):
        frame = daily_frame(weeks=20)
        result = analyze_weinstein_stages(frame)
        self.assertFalse(result["stage_results"]["STAGE_1"]["available"])
        self.assertFalse(result["stage_results"]["STAGE_2"]["available"])
        self.assertEqual(result["stage"], "TRANSITION_OR_UNCONFIRMED")


if __name__ == "__main__":
    unittest.main()
