import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from minervini_v2.data.candle_store import sync_symbol


def make_candles(last_date):
    index = pd.date_range(end=last_date, periods=600, freq="B")
    return pd.DataFrame(
        {
            "open": [100.0] * 600,
            "high": [101.0] * 600,
            "low": [99.0] * 600,
            "close": [100.5] * 600,
            "volume": [1000.0] * 600,
        },
        index=index,
    )


class CandleStoreFreshnessTests(unittest.TestCase):
    def test_successful_but_three_sessions_stale_yahoo_response_is_rejected(self):
        expected = date(2026, 12, 7)
        stale = make_candles("2026-12-02")
        with tempfile.TemporaryDirectory() as store_dir:
            with (
                patch("minervini_v2.data.candle_store._latest_completed_session", return_value=expected),
                patch("minervini_v2.data.candle_store.fetch_ohlcv", return_value=stale),
            ):
                with self.assertRaisesRegex(ValueError, "Yahoo returned stale candles"):
                    sync_symbol("TEST", store_dir=store_dir)

    def test_successful_two_sessions_stale_response_is_allowed_with_warning(self):
        expected = date(2026, 12, 7)
        stale = make_candles("2026-12-03")
        with tempfile.TemporaryDirectory() as store_dir:
            with (
                patch("minervini_v2.data.candle_store._latest_completed_session", return_value=expected),
                patch("minervini_v2.data.candle_store.fetch_ohlcv", return_value=stale),
            ):
                with self.assertWarns(UserWarning):
                    result = sync_symbol("TEST", store_dir=store_dir)
        self.assertEqual(result.index[-1].date(), date(2026, 12, 3))
        self.assertEqual(len(result), 600)


if __name__ == "__main__":
    unittest.main()
