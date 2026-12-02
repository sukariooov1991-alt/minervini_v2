import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.pullback import detect_pullback
from minervini_v2.analysis.trend_template import check_trend_template
from minervini_v2.analysis.vcp import analyze_vcp


class CoreStrategySmokeTests(unittest.TestCase):
    def test_rising_price_history_passes_seven_point_trend_template(self):
        index = pd.bdate_range("2025-01-01", periods=300)
        close = np.linspace(50.0, 150.0, len(index))
        frame = pd.DataFrame(
            {
                "open": close - 0.2,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100000.0,
            },
            index=index,
        )
        result = check_trend_template(frame)
        self.assertTrue(result["passed"])
        self.assertEqual(result["score"], 7)

    def test_flat_price_history_does_not_create_a_vcp(self):
        index = pd.bdate_range("2025-01-01", periods=140)
        frame = pd.DataFrame(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 100000.0,
            },
            index=index,
        )
        result = analyze_vcp(frame)
        self.assertEqual(result["pattern_state"], "NO_VCP_DETECTED")
        self.assertEqual(result["contraction_count"], 0)

    def test_controlled_low_volume_pullback_near_short_ma_is_detected(self):
        index = pd.bdate_range("2025-01-01", periods=220)
        close = np.linspace(50.0, 100.0, len(index))
        open_ = close - 0.2
        high = close + 0.5
        low = close - 0.5
        volume = np.full(len(index), 100000.0)

        # A recent peak followed by two shallow, quieter sessions.
        close[-3], open_[-3], high[-3], low[-3], volume[-3] = 100.0, 99.5, 100.5, 99.0, 100000.0
        close[-2], open_[-2], high[-2], low[-2], volume[-2] = 98.0, 98.5, 99.0, 97.5, 50000.0
        close[-1], open_[-1], high[-1], low[-1], volume[-1] = 97.1, 96.8, 97.5, 96.5, 50000.0

        frame = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            },
            index=index,
        )
        result = detect_pullback(frame)
        self.assertTrue(result.pullback_active)
        self.assertEqual(result.pullback_bars, 2)
        self.assertTrue(result.pullback_volume_contraction)


if __name__ == "__main__":
    unittest.main()
