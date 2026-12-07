import unittest

import pandas as pd

from minervini_v2.analysis.stage1 import (
    analyze_institutional_accumulation,
    find_prior_stage1_base,
)


class Stage1ReferenceTests(unittest.TestCase):

    def test_300_bars_cannot_claim_to_have_checked_252_prior_bars(self):
        index = pd.date_range("2025-01-01", periods=300, freq="B")
        frame = pd.DataFrame(
            {
                "open": [99.5] * 300,
                "high": [100.5] * 300,
                "low": [99.5] * 300,
                "close": [100.0] * 300,
                "volume": [1000.0] * 300,
            },
            index=index,
        )
        result = find_prior_stage1_base(frame, lookback_bars=252)
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")
        self.assertIn("516 bars", result["reason"])


    def test_stage1_price_base_is_not_rejected_by_volume_comparison(self):
        index = pd.date_range("2025-01-01", periods=600, freq="B")
        frame = pd.DataFrame(
            {
                "open": [99.5] * 600,
                "high": [100.5] * 600,
                "low": [99.5] * 600,
                "close": [100.0] * 600,
                "volume": [1000.0] * 600,
            },
            index=index,
        )

        result = find_prior_stage1_base(frame)

        self.assertTrue(result["passed"], result["reason"])
        self.assertFalse(result["conditions"]["quiet_volume"])
        self.assertEqual(
            result["volume_context"]["qualification_role"],
            "diagnostic_only",
        )

    def test_accumulation_daily_counts_use_recent_65_bar_window(self):
        index = pd.date_range("2025-01-01", periods=260, freq="B")
        close = [100.0 + i * 0.1 for i in range(195)]
        close.extend([close[-1] - (i + 1) * 0.1 for i in range(65)])
        volume = [1000.0] * 140 + [3000.0] * 55 + [500.0] * 65
        frame = pd.DataFrame(
            {"close": close, "volume": volume},
            index=index,
        )

        result = analyze_institutional_accumulation(frame)

        self.assertTrue(result["daily"]["available"])
        self.assertEqual(result["daily"]["evaluated_bars"], 65)
        # Earlier high-volume advances must not leak into the current window.
        self.assertEqual(result["daily"]["up_volume_days"], 0)
        self.assertEqual(result["daily"]["down_volume_days"], 0)
        self.assertGreater(result["daily"]["low_volume_down_days"], 0)
        self.assertEqual(result["qualification_role"], "diagnostic_only")

    def test_accumulation_reports_capped_relative_volume_pressure(self):
        index = pd.date_range("2025-01-01", periods=200, freq="B")
        close = [100.0 + i * 0.1 for i in range(200)]
        volume = [1000.0] * 135 + [3000.0] * 65
        frame = pd.DataFrame(
            {"close": close, "volume": volume},
            index=index,
        )

        result = analyze_institutional_accumulation(frame)
        daily = result["daily"]

        self.assertGreater(daily["weighted_up_volume_pressure"], 0)
        self.assertEqual(daily["weighted_down_volume_pressure"], 0)
        self.assertEqual(daily["up_volume_pressure_pct"], 100.0)
        self.assertEqual(daily["evaluated_bars"], 65)

    def test_stage1_uses_rolling_volume_averages_including_candidate_day(self):
        index = pd.date_range("2025-01-01", periods=600, freq="B")
        volume = [2000.0] * 350 + [800.0] * 250
        frame = pd.DataFrame(
            {
                "open": [99.5] * 600,
                "high": [100.5] * 600,
                "low": [99.5] * 600,
                "close": [100.0] * 600,
                "volume": volume,
            },
            index=index,
        )

        result = find_prior_stage1_base(frame)

        self.assertTrue(result["passed"], result["reason"])
        self.assertEqual(result["base_date"], str(index[-2]))
        self.assertEqual(result["bars_ago"], 1)
        self.assertTrue(result["conditions"]["quiet_volume"])
        self.assertNotIn("accumulation_present", result["conditions"])
        self.assertNotIn("accumulation_days", result)
        self.assertNotIn("tangled_averages", result["conditions"])
        self.assertLess(result["volume_50"], result["volume_250"])


if __name__ == "__main__":
    unittest.main()
