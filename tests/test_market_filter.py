import unittest

import pandas as pd

from minervini_v2.analysis.market_filter import count_distribution_days


class DistributionDayInvalidationTests(unittest.TestCase):
    def test_intraday_five_percent_rally_invalidates_distribution_day(self):
        frame = pd.DataFrame(
            {
                "close": [100.0, 99.0, 100.0],
                "high": [100.0, 99.5, 105.0],
                "volume": [1000, 1200, 1100],
            }
        )

        self.assertEqual(
            count_distribution_days(
                frame,
                lookback=2,
                drop_threshold_pct=-0.2,
                rally_invalidation_pct=5.0,
            ),
            0,
        )

    def test_later_close_below_five_percent_keeps_distribution_day(self):
        frame = pd.DataFrame(
            {
                "close": [100.0, 99.0, 103.0],
                "high": [100.0, 99.5, 104.0],
                "volume": [1000, 1200, 1100],
            }
        )

        self.assertEqual(
            count_distribution_days(
                frame,
                lookback=2,
                drop_threshold_pct=-0.2,
                rally_invalidation_pct=5.0,
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
