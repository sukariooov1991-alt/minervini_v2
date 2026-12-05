import unittest

import pandas as pd

from minervini_v2.analysis.stage1 import find_prior_stage1_base


class Stage1ReferenceTests(unittest.TestCase):
    def test_stage1_uses_rolling_volume_averages_including_candidate_day(self):
        index = pd.date_range("2025-01-01", periods=320, freq="B")
        volume = [2000.0] * 250 + [1000.0] * 70
        volume[300] = 1800.0
        volume[310] = 1800.0
        frame = pd.DataFrame(
            {
                "open": [99.5] * 320,
                "high": [100.5] * 320,
                "low": [99.5] * 320,
                "close": [100.0] * 320,
                "volume": volume,
            },
            index=index,
        )

        result = find_prior_stage1_base(frame)

        self.assertTrue(result["passed"], result["reason"])
        self.assertEqual(result["base_date"], str(index[-2]))
        self.assertEqual(result["bars_ago"], 1)
        self.assertTrue(result["conditions"]["quiet_volume"])
        self.assertTrue(result["conditions"]["accumulation_present"])
        self.assertLess(result["volume_50"], result["volume_250"])


if __name__ == "__main__":
    unittest.main()
