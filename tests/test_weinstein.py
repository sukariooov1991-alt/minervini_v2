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
    def test_weinstein_rejects_invalid_ohlc_instead_of_silently_dropping_it(self):
        dates = pd.bdate_range("2023-01-02", periods=300)
        close = np.linspace(40.0, 100.0, len(dates))
        frame = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(close), 100_000.0),
        }, index=dates)
        frame.iloc[150, frame.columns.get_loc("high")] = 1.0
        with self.assertRaisesRegex(ValueError, "Invalid OHLC relationship"):
            analyze_weinstein_stages(frame, market_session="CLOSED")

    def test_weinstein_rejects_intraday_bars_instead_of_collapsing_to_daily(self):
        dates = pd.bdate_range("2023-01-02", periods=300)
        intraday_index = pd.DatetimeIndex([
            timestamp + pd.Timedelta(hours=hour)
            for timestamp in dates for hour in (10, 15)
        ])
        close = np.linspace(40.0, 100.0, len(intraday_index))
        frame = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(close), 100_000.0),
        }, index=intraday_index)
        with self.assertRaisesRegex(ValueError, "multiple bars"):
            analyze_weinstein_stages(frame, market_session="CLOSED")

    def test_all_four_stages_are_reported_independently(self):
        result = analyze_weinstein_stages(daily_frame())
        self.assertEqual(
            set(result["stage_results"]),
            {"STAGE_1", "STAGE_2", "STAGE_3", "STAGE_4"},
        )
        self.assertEqual(result["qualification_role"], "strategy_diagnosis")
        self.assertIn("stage", result)
        for report in result["stage_results"].values():
            self.assertIn("is_stage", report)
            self.assertIn("conditions", report)
            self.assertIn("metrics", report)

    def test_unconfirmed_data_still_reports_the_closest_of_four_stages(self):
        frame = daily_frame(weeks=90, trend=0.006)
        reports = {
            "STAGE_1": {"available": True, "is_stage": False, "score": 45.0, "threshold": 70.0, "conditions": {}, "metrics": {}},
            "STAGE_2": {"available": True, "is_stage": False, "score": 60.0, "threshold": 70.0, "conditions": {}, "metrics": {}},
            "STAGE_3": {"available": True, "is_stage": False, "score": 30.0, "threshold": 65.0, "conditions": {}, "metrics": {}},
            "STAGE_4": {"available": True, "is_stage": False, "score": 20.0, "threshold": 70.0, "conditions": {}, "metrics": {}},
        }
        with (
            patch("minervini_v2.analysis.weinstein.classifier.detect_weinstein_stage1", return_value=reports["STAGE_1"]),
            patch("minervini_v2.analysis.weinstein.classifier.detect_weinstein_stage2", return_value=reports["STAGE_2"]),
            patch("minervini_v2.analysis.weinstein.classifier.detect_weinstein_stage3", return_value=reports["STAGE_3"]),
            patch("minervini_v2.analysis.weinstein.classifier.detect_weinstein_stage4", return_value=reports["STAGE_4"]),
        ):
            result = analyze_weinstein_stages(frame)

        self.assertEqual(result["stage"], "STAGE_2")
        self.assertEqual(result["classification_status"], "PROVISIONAL")
        self.assertFalse(result["is_confirmed"])
        self.assertEqual(set(result["stage_results"]), set(reports))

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
        with patch("minervini_v2.analysis.weinstein._core.now_et", return_value=market_now):
            result = analyze_weinstein_stages(frame, market_session="REGULAR")
        self.assertEqual(result["completed_weekly_bars"], 69)

    def test_short_history_returns_explicit_insufficient_data_not_exception(self):
        frame = daily_frame(weeks=20)
        result = analyze_weinstein_stages(frame)
        self.assertFalse(result["stage_results"]["STAGE_1"]["available"])
        self.assertFalse(result["stage_results"]["STAGE_2"]["available"])
        self.assertEqual(result["stage"], "UNAVAILABLE")


    def test_market_mansfield_strength_is_reported_as_diagnostic_only(self):
        stock = daily_frame(weeks=90, trend=0.012)
        benchmark = stock.copy()
        benchmark_close = 100.0 * np.power(
            1.002, np.arange(len(benchmark), dtype=float) / 5.0
        )
        benchmark["close"] = benchmark_close
        benchmark["open"] = benchmark_close * 0.999
        benchmark["high"] = benchmark_close * 1.01
        benchmark["low"] = benchmark_close * 0.99

        result = analyze_weinstein_stages(
            stock,
            benchmark_data=benchmark,
            market_session="CLOSED",
        )
        stage2 = result["stage_results"]["STAGE_2"]

        self.assertTrue(result["market_relative_strength"]["available"])
        self.assertGreater(
            result["market_relative_strength"]["mansfield_pct"],
            0,
        )
        self.assertTrue(stage2["metrics"]["market_rs_positive"])
        self.assertNotIn(
            "market_relative_strength_positive",
            stage2["conditions"],
        )
        self.assertEqual(
            result["market_relative_strength"]["qualification_role"],
            "diagnostic_only",
        )


if __name__ == "__main__":
    unittest.main()
