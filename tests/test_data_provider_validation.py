import unittest

import numpy as np
import pandas as pd

from minervini_v2.data.data_provider import normalize_ohlcv


class ProviderNormalizationValidationTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2026-01-02", periods=5)
        close = np.linspace(10.0, 14.0, len(dates))
        self.frame = pd.DataFrame({
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": np.full(len(close), 100_000.0),
        }, index=dates)

    def test_valid_daily_ohlcv_is_normalized(self):
        result = normalize_ohlcv(self.frame)
        self.assertEqual(list(result.columns), ["open", "high", "low", "close", "volume"])
        self.assertEqual(len(result), 5)

    def test_invalid_ohlc_is_rejected_instead_of_dropped(self):
        invalid = self.frame.copy()
        invalid.iloc[2, invalid.columns.get_loc("High")] = 1.0
        with self.assertRaisesRegex(ValueError, "refusing to silently change"):
            normalize_ohlcv(invalid)

    def test_duplicate_daily_sessions_are_rejected(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "multiple daily bars"):
            normalize_ohlcv(duplicate)

    def test_stock_split_actions_are_preserved_for_cache_refresh_decisions(self):
        split_frame = self.frame.copy()
        split_frame["Stock Splits"] = [0.0, 0.0, 4.0, 0.0, 0.0]
        result = normalize_ohlcv(split_frame)
        self.assertEqual(
            result.attrs["stock_splits"],
            [{"date": str(split_frame.index[2].date()), "ratio": 4.0}],
        )

    def test_non_trading_weekend_session_is_rejected(self):
        weekend = self.frame.copy()
        weekend.index = pd.bdate_range("2026-01-02", periods=5)
        weekend.index = weekend.index.to_series().map(
            lambda value: value + pd.Timedelta(days=2)
        ).pipe(pd.DatetimeIndex)
        with self.assertRaisesRegex(ValueError, "non-trading US sessions"):
            normalize_ohlcv(weekend)

    def test_non_numeric_or_missing_ohlcv_is_rejected(self):
        invalid = self.frame.copy()
        invalid.iloc[2, invalid.columns.get_loc("Volume")] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or non-numeric"):
            normalize_ohlcv(invalid)


if __name__ == "__main__":
    unittest.main()
