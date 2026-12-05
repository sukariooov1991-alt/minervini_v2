import unittest

import pandas as pd

from minervini_v2.analysis.market_filter import check_market_regime


class MarketFilterTests(unittest.TestCase):
    def test_missing_breadth_is_not_mislabeled_as_market_weakness(self):
        close = [100.0 + index * 0.2 for index in range(220)]
        frame = pd.DataFrame(
            {
                "open": [value - 0.1 for value in close],
                "high": [value + 0.5 for value in close],
                "low": [value - 0.5 for value in close],
                "close": close,
                "volume": [1000.0] * len(close),
            },
            index=pd.date_range("2025-01-01", periods=len(close), freq="B"),
        )

        result = check_market_regime(frame)

        self.assertFalse(result["market_favorable"])
        self.assertFalse(result["breadth_available"])
        self.assertEqual(result["regime"], "UPTREND_BREADTH_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
