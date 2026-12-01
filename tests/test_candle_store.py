import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from minervini_v2.data import candle_store


class CandleStoreRecoveryTests(unittest.TestCase):
    def test_unreadable_cache_triggers_full_history_refresh(self):
        index = pd.bdate_range(end="2026-11-30", periods=300, name="date")
        frame = pd.DataFrame(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 1000,
            },
            index=index,
        )

        with (
            patch.object(candle_store, "_load_raw", side_effect=ValueError("corrupt CSV")),
            patch.object(candle_store, "_completed_only", side_effect=lambda value: value),
            patch.object(candle_store, "_latest_completed_session", return_value=index[-1].date()),
            patch.object(candle_store, "fetch_ohlcv", return_value=frame) as fetch,
            patch.object(candle_store, "_save_raw") as save,
        ):
            with self.assertWarnsRegex(UserWarning, "Ignoring unreadable candle cache"):
                result = candle_store.sync_symbol("TEST", store_dir="/tmp/candle-store-test")

        self.assertEqual(len(result), candle_store.WINDOW_SIZE)
        fetch.assert_called_once_with(
            "TEST",
            period="3y",
            interval="1d",
            auto_adjust=True,
        )
        save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
