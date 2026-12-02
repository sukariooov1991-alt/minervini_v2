import os
import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from minervini_v2.data import candle_store


class CandleStoreRecoveryTests(unittest.TestCase):
    def test_price_basis_change_invalidates_legacy_csv_cache(self):
        with tempfile.TemporaryDirectory() as store_dir:
            legacy_path = os.path.join(store_dir, 'AAPL.csv')
            marker_path = os.path.join(store_dir, '.cache_version')
            with open(legacy_path, 'w', encoding='utf-8') as handle:
                handle.write('legacy adjusted data')
            with open(marker_path, 'w', encoding='utf-8') as handle:
                handle.write('1-dividend-adjusted')

            cache_key = os.path.abspath(store_dir)
            candle_store._CACHE_VERSION_CHECKED.discard(cache_key)
            candle_store._ensure_cache_version(store_dir)

            self.assertFalse(os.path.exists(legacy_path))
            with open(marker_path, 'r', encoding='utf-8') as handle:
                self.assertEqual(handle.read(), candle_store.CACHE_VERSION)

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
            patch.object(candle_store, "_ensure_cache_version"),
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
            auto_adjust=False,
        )
        save.assert_called_once()


    def test_invalid_cached_ohlcv_row_triggers_full_refresh(self):
        with tempfile.TemporaryDirectory() as store_dir:
            index = pd.bdate_range(end="2026-11-30", periods=300, name="date")
            cached = pd.DataFrame(
                {
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.5,
                    "volume": 1000,
                },
                index=index,
            )
            cached.iloc[-1, cached.columns.get_loc("high")] = 98.0
            cached.to_csv(candle_store._symbol_path("TEST", store_dir))

            fresh = cached.copy()
            fresh.iloc[-1, fresh.columns.get_loc("high")] = 101.0
            with (
                patch.object(candle_store, "_ensure_cache_version"),
                patch.object(candle_store, "_completed_only", side_effect=lambda value: value),
                patch.object(candle_store, "_latest_completed_session", return_value=index[-1].date()),
                patch.object(candle_store, "fetch_ohlcv", return_value=fresh) as fetch,
                patch.object(candle_store, "_save_raw") as save,
            ):
                result = candle_store.sync_symbol("TEST", store_dir=store_dir)

            self.assertEqual(len(result), candle_store.WINDOW_SIZE)
            fetch.assert_called_once_with(
                "TEST",
                period="3y",
                interval="1d",
                auto_adjust=False,
            )
            save.assert_called_once()

    def test_stale_cache_is_rejected_when_provider_refresh_fails(self):
        index = pd.bdate_range(end="2026-11-20", periods=300, name="date")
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
            patch.object(candle_store, "_ensure_cache_version"),
            patch.object(candle_store, "_load_raw", return_value=frame),
            patch.object(candle_store, "_completed_only", side_effect=lambda value: value),
            patch.object(candle_store, "_latest_completed_session", return_value=date(2026, 12, 2)),
            patch.object(candle_store, "fetch_ohlcv", side_effect=RuntimeError("Yahoo rate limited")),
        ):
            with self.assertRaisesRegex(ValueError, "Refusing stale cached candles"):
                candle_store.sync_symbol("TEST", store_dir="/tmp/candle-store-stale")

    def test_recent_cache_fallback_is_allowed_within_two_sessions(self):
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
            patch.object(candle_store, "_ensure_cache_version"),
            patch.object(candle_store, "_load_raw", return_value=frame),
            patch.object(candle_store, "_completed_only", side_effect=lambda value: value),
            patch.object(candle_store, "_latest_completed_session", return_value=date(2026, 12, 2)),
            patch.object(candle_store, "fetch_ohlcv", side_effect=RuntimeError("Yahoo rate limited")),
        ):
            with self.assertWarnsRegex(UserWarning, "only 2 trading session"):
                result = candle_store.sync_symbol("TEST", store_dir="/tmp/candle-store-recent")

        self.assertEqual(len(result), candle_store.WINDOW_SIZE)
        self.assertEqual(result.index[-1].date(), date(2026, 11, 30))


if __name__ == "__main__":
    unittest.main()
