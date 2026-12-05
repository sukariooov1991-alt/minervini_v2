import unittest

import pandas as pd

from minervini_v2.analysis.market_filter import (
    check_market_regime,
    count_distribution_days,
)


def rising_market_frame(rows=280):
    close = [100.0 + index * 0.2 for index in range(rows)]
    return pd.DataFrame(
        {
            "open": [value - 0.1 for value in close],
            "high": [value + 0.5 for value in close],
            "low": [value - 0.5 for value in close],
            "close": close,
            "volume": [1000.0] * len(close),
        },
        index=pd.date_range("2025-01-01", periods=len(close), freq="B"),
    )


class MarketFilterTests(unittest.TestCase):
    def test_missing_breadth_does_not_block_original_bullish_regime(self):
        result = check_market_regime(rising_market_frame())

        self.assertTrue(result["market_favorable"])
        self.assertFalse(result["breadth_available"])
        self.assertEqual(result["regime"], "BULLISH")
        self.assertTrue(result["sma50_rising_6d"])
        self.assertTrue(result["sma200_rising_22d"])

    def test_follow_through_day_is_reported_but_does_not_change_regime(self):
        frame = rising_market_frame()
        frame.loc[frame.index[-1], "close"] = frame["close"].iloc[-2] * 1.02
        frame.loc[frame.index[-1], "high"] = frame["close"].iloc[-1] + 0.5
        frame.loc[frame.index[-1], "volume"] = 2000.0

        result = check_market_regime(frame)

        self.assertTrue(result["follow_through_day_today"])
        self.assertTrue(result["conditions"]["ftd_today"])
        self.assertEqual(result["regime"], "BULLISH")

    def test_distribution_days_match_lower_close_and_higher_volume(self):
        frame = rising_market_frame(40)
        frame.loc[frame.index[-1], "close"] = frame["close"].iloc[-2] * 0.997
        frame.loc[frame.index[-1], "volume"] = frame["volume"].iloc[-2] + 1

        self.assertEqual(count_distribution_days(frame), 1)

    def test_bearish_when_five_or_more_distribution_days(self):
        frame = rising_market_frame(280)
        for offset in range(5, 0, -1):
            frame.loc[frame.index[-offset], "close"] = (
                frame["close"].iloc[-offset - 1] * 0.997
            )
        for position, offset in enumerate(range(-5, 0)):
            frame.loc[frame.index[offset], "volume"] = 2000.0 + position * 1000.0

        result = check_market_regime(frame)
        self.assertEqual(result["distribution_days"], 5)
        self.assertEqual(result["regime"], "BEARISH")


if __name__ == "__main__":
    unittest.main()
