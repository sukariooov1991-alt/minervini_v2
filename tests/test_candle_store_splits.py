import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from minervini_v2.data.candle_store import _sync_symbol_unlocked


class CandleStoreSplitRefreshTests(unittest.TestCase):
    def test_incremental_split_event_forces_full_history_refresh(self):
        dates = pd.bdate_range("2025-01-02", periods=300)
        close = pd.Series(range(100, 400), index=dates, dtype=float)
        existing = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": 100_000.0,
        })
        existing.attrs["cache_rows_dropped"] = 0
        expected = date(2026, 12, 18)
        incremental = existing.tail(3).copy()
        incremental.attrs["stock_splits"] = [{"date": "2026-12-17", "ratio": 4.0}]
        refreshed = existing.copy()
        for column in ("open", "high", "low", "close"):
            refreshed[column] = refreshed[column] / 4.0
        refreshed["volume"] = refreshed["volume"] * 4.0
        refreshed.attrs["stock_splits"] = []
        with tempfile.TemporaryDirectory() as store:
            with (
                patch("minervini_v2.data.candle_store._ensure_cache_version"),
                patch("minervini_v2.data.candle_store._load_raw", return_value=existing),
                patch("minervini_v2.data.candle_store._completed_only", side_effect=lambda frame: frame),
                patch("minervini_v2.data.candle_store._latest_completed_session", return_value=expected),
                patch("minervini_v2.data.candle_store._sessions_between", return_value=1),
                patch("minervini_v2.data.candle_store.fetch_ohlcv", side_effect=[incremental, refreshed]) as fetch,
                patch("minervini_v2.data.candle_store._save_raw"),
            ):
                result = _sync_symbol_unlocked("TEST", store_dir=store)
        self.assertEqual([call.kwargs["period"] for call in fetch.call_args_list], ["1mo", "3y"])
        self.assertEqual(len(result), 300)
        self.assertAlmostEqual(float(result["close"].iloc[0]), 25.0)

    def test_incremental_fetch_without_split_does_not_force_full_refresh(self):
        dates = pd.bdate_range("2025-01-02", periods=300)
        close = pd.Series(range(100, 400), index=dates, dtype=float)
        existing = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": 100_000.0,
        })
        existing.attrs["cache_rows_dropped"] = 0
        expected = date(2026, 12, 18)
        incremental = existing.tail(3).copy()
        incremental.attrs["stock_splits"] = []
        with tempfile.TemporaryDirectory() as store:
            with (
                patch("minervini_v2.data.candle_store._ensure_cache_version"),
                patch("minervini_v2.data.candle_store._load_raw", return_value=existing),
                patch("minervini_v2.data.candle_store._completed_only", side_effect=lambda frame: frame),
                patch("minervini_v2.data.candle_store._latest_completed_session", return_value=expected),
                patch("minervini_v2.data.candle_store._sessions_between", return_value=1),
                patch("minervini_v2.data.candle_store.fetch_ohlcv", return_value=incremental) as fetch,
                patch("minervini_v2.data.candle_store._save_raw"),
            ):
                _sync_symbol_unlocked("TEST", store_dir=store)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.kwargs["period"], "1mo")


if __name__ == "__main__":
    unittest.main()
