import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.weinstein import (
    analyze_weinstein_stages,
    detect_weinstein_stage2,
)


class WeinsteinStage2VolumeTests(unittest.TestCase):
    def test_filter_is_unavailable_when_no_stage_has_enough_completed_weeks(self):
        dates = pd.bdate_range(end="2026-12-11", periods=70)
        close = np.linspace(40.0, 55.0, len(dates))
        daily = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )

        result = analyze_weinstein_stages(daily)

        self.assertFalse(result["available"])
        self.assertEqual(result["stage"], "UNAVAILABLE")
        self.assertTrue(
            all(report["available"] is False for report in result["stage_results"].values())
        )

    def test_stage2_accepts_sustained_four_week_volume_buildup(self):
        dates = pd.date_range("2024-01-05", periods=60, freq="W-FRI")
        close = np.linspace(50.0, 100.0, len(dates))
        close[-1] = 130.0
        volume = np.full(len(dates), 1_000_000.0)
        volume[-4:] = [2_000_000.0, 2_100_000.0, 2_200_000.0, 2_500_000.0]
        weekly = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": volume,
            },
            index=dates,
        )

        result = detect_weinstein_stage2(weekly)

        self.assertTrue(result["conditions"]["breakout_above_prior_resistance"])
        self.assertFalse(result["metrics"]["breakout_volume_spike_confirmed"])
        self.assertTrue(result["metrics"]["breakout_volume_buildup_confirmed"])
        self.assertTrue(result["metrics"]["breakout_volume_confirmed"])
        self.assertTrue(result["conditions"]["breakout_volume_expansion"])
        self.assertGreaterEqual(
            result["metrics"]["recent_4w_vs_prior_4w_volume_ratio"], 2.0
        )


if __name__ == "__main__":
    unittest.main()
