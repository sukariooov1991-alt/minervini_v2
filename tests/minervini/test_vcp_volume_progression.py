import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.analysis.minervini.vcp import analyze_vcp


class VCPVolumeProgressionTests(unittest.TestCase):
    def _frame(self):
        dates = pd.bdate_range("2026-01-05", periods=100)
        close = np.full(100, 100.0)
        return pd.DataFrame(
            {
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(100, 1_000_000.0),
            },
            index=dates,
        )

    def _contractions(self, final_volume):
        return [
            {
                "high_index": 10, "low_index": 20,
                "high_date": "2026-01-19", "low_date": "2026-02-02",
                "high_price": 110.0, "low_price": 100.0,
                "depth_pct": 9.0909, "average_volume": 800_000.0,
                "volume": 8_000_000.0,
            },
            {
                "high_index": 30, "low_index": 40,
                "high_date": "2026-02-16", "low_date": "2026-03-02",
                "high_price": 108.0, "low_price": 103.0,
                "depth_pct": 4.6296, "average_volume": final_volume,
                "volume": final_volume * 10,
            },
        ]

    def test_final_contraction_volume_must_be_lower_than_first(self):
        with patch(
            "minervini_v2.analysis.minervini.vcp._contraction_sequence",
            return_value=self._contractions(900_000.0),
        ):
            result = analyze_vcp(self._frame())
        self.assertTrue(result["conditions"]["contract"])
        self.assertFalse(result["conditions"]["dry"])
        self.assertFalse(result["is_vcp"])

    def test_final_contraction_volume_below_first_and_baseline_passes(self):
        with patch(
            "minervini_v2.analysis.minervini.vcp._contraction_sequence",
            return_value=self._contractions(600_000.0),
        ):
            result = analyze_vcp(self._frame())
        self.assertTrue(result["conditions"]["dry"])


    def test_total_base_depth_uses_decline_from_first_peak(self):
        contractions = [
            {
                "high_index": 5, "low_index": 10,
                "high_date": "2026-01-12", "low_date": "2026-01-19",
                "high_price": 100.0, "low_price": 80.0,
                "depth_pct": 20.0, "average_volume": 900_000.0,
                "volume": 4_500_000.0,
            },
            {
                "high_index": 15, "low_index": 20,
                "high_date": "2026-02-02", "low_date": "2026-02-09",
                "high_price": 80.0, "low_price": 72.0,
                "depth_pct": 10.0, "average_volume": 700_000.0,
                "volume": 3_500_000.0,
            },
            {
                "high_index": 25, "low_index": 30,
                "high_date": "2026-02-16", "low_date": "2026-02-23",
                "high_price": 72.0, "low_price": 65.0,
                "depth_pct": (72.0 - 65.0) / 72.0 * 100.0,
                "average_volume": 600_000.0,
                "volume": 3_000_000.0,
            },
        ]
        with patch(
            "minervini_v2.analysis.minervini.vcp._contraction_sequence",
            return_value=contractions,
        ):
            result = analyze_vcp(self._frame())

        self.assertAlmostEqual(
            result["price_contraction"]["total_base_depth_pct"],
            35.0,
            places=4,
        )
        self.assertTrue(result["conditions"]["total_base_depth_within_limit"])
        self.assertTrue(result["conditions"]["contract"])


if __name__ == "__main__":
    unittest.main()
