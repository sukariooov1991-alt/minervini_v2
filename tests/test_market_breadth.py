import unittest
from datetime import date

import pandas as pd

from minervini_v2.analysis.market_breadth import calculate_market_breadth


def make_frame(end_date):
    index = pd.bdate_range(end=end_date, periods=220)
    return pd.DataFrame(
        {"close": [100.0] * len(index)},
        index=index,
    )


class MarketBreadthFreshnessTests(unittest.TestCase):
    def test_breadth_uses_index_reference_date_not_latest_stock_date(self):
        old_frame = make_frame("2026-11-20")
        result = calculate_market_breadth(
            {"STALE": old_frame},
            universe_size=1,
            min_samples=1,
            min_coverage=1.0,
            max_staleness_days=7,
            reference_date=date(2026, 12, 2),
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["sample_size"], 0)
        self.assertEqual(result["reference_date"], "2026-12-02")

    def test_current_constituent_is_counted_against_index_date(self):
        frame = make_frame("2026-12-02")
        result = calculate_market_breadth(
            {"CURRENT": frame},
            universe_size=1,
            min_samples=1,
            min_coverage=1.0,
            reference_date=date(2026, 12, 2),
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["sample_size"], 1)

    def test_future_dated_constituent_is_not_counted(self):
        frame = make_frame("2026-12-03")
        result = calculate_market_breadth(
            {"FUTURE": frame},
            universe_size=1,
            min_samples=1,
            min_coverage=1.0,
            reference_date=date(2026, 12, 2),
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["sample_size"], 0)


if __name__ == "__main__":
    unittest.main()
