import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.weinstein import analyze_weinstein_stages


class WeinsteinShortHistoryAmbiguityTests(unittest.TestCase):
    @staticmethod
    def _daily_history(weekly_growth: float) -> pd.DataFrame:
        dates = pd.bdate_range("2025-01-06", periods=240)
        week_number = np.arange(len(dates)) // 5
        close = 50.0 * np.power(1.0 + weekly_growth, week_number)
        return pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )

    def test_all_stage_detectors_unavailable_when_weekly_history_is_too_short(self):
        result = analyze_weinstein_stages(
            self._daily_history(0.008).iloc[:150],
            market_session="CLOSED",
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["stage"], "UNAVAILABLE")
        self.assertEqual(result["classification_status"], "UNAVAILABLE")
        self.assertTrue(all(
            not report["available"] for report in result["stage_results"].values()
        ))

    def test_flat_rising_30_week_average_is_provisional_if_stage1_and3_lack_history(self):
        result = analyze_weinstein_stages(
            self._daily_history(0.002),
            market_session="CLOSED",
        )
        self.assertEqual(result["stage"], "STAGE_2")
        self.assertEqual(result["classification_status"], "PROVISIONAL")
        self.assertFalse(result["is_confirmed"])
        self.assertFalse(result["stage2_confirmed"])
        self.assertFalse(result["stage_results"]["STAGE_1"]["available"])
        self.assertFalse(result["stage_results"]["STAGE_3"]["available"])

    def test_clearly_rising_30_week_average_can_confirm_stage2_with_short_history(self):
        result = analyze_weinstein_stages(
            self._daily_history(0.008),
            market_session="CLOSED",
        )
        self.assertEqual(result["stage"], "STAGE_2")
        self.assertEqual(result["classification_status"], "CONFIRMED")
        self.assertTrue(result["stage2_confirmed"])


if __name__ == "__main__":
    unittest.main()
