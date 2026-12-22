import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.ohlcv_validation import validate_daily_ohlcv


class DailyOhlcvValidationTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2026-01-02", periods=60)
        close = np.linspace(50.0, 60.0, len(dates))
        self.frame = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(dates), 100_000.0),
        }, index=dates)

    def test_accepts_valid_daily_ohlcv_and_normalizes_columns(self):
        source = self.frame.rename(columns=str.title)
        result = validate_daily_ohlcv(source, min_rows=50)
        self.assertEqual(list(result.columns), ["open", "high", "low", "close", "volume"])
        self.assertEqual(len(result), 60)

    def test_rejects_intraday_frequency_and_multiple_bars_per_session(self):
        source = self.frame.copy()
        source.index = pd.date_range("2026-01-02", periods=len(source), freq="5min")
        with self.assertRaisesRegex(ValueError, "Daily OHLCV data expected"):
            validate_daily_ohlcv(source)
        daily = self.frame.copy()
        daily.index = daily.index + pd.Timedelta(hours=8)
        extra = daily.iloc[[0]].copy()
        extra.index = extra.index + pd.Timedelta(hours=2)
        duplicate_sessions = pd.concat([daily.iloc[:1], extra, daily.iloc[1:]])
        with self.assertRaisesRegex(ValueError, "multiple bars"):
            validate_daily_ohlcv(duplicate_sessions)

    def test_rejects_duplicate_dates_and_invalid_ohlc(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[-1]]])
        with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
            validate_daily_ohlcv(duplicate)
        invalid = self.frame.copy()
        invalid.iloc[-1, invalid.columns.get_loc("high")] = 1.0
        with self.assertRaisesRegex(ValueError, "Invalid OHLC relationship"):
            validate_daily_ohlcv(invalid)

    def test_rejects_invalid_ohlc_instead_of_silently_dropping_it(self):
        source = self.frame.copy()
        source.iloc[10, source.columns.get_loc("high")] = 1.0
        with self.assertRaisesRegex(ValueError, "Invalid OHLC relationship"):
            validate_daily_ohlcv(source)

    def test_rejects_boolean_values(self):
        invalid = self.frame.copy()
        invalid["volume"] = invalid["volume"].astype(object)
        invalid.iloc[-1, invalid.columns.get_loc("volume")] = True
        with self.assertRaisesRegex(ValueError, "booleans"):
            validate_daily_ohlcv(invalid)


if __name__ == "__main__":
    unittest.main()
