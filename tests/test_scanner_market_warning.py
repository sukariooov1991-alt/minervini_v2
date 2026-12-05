import unittest
from unittest.mock import patch

import pandas as pd

from minervini_v2.scanner import MinerviniScanner


class ScannerWarningOnlyMarketTests(unittest.TestCase):
    def test_index_data_failure_does_not_block_manual_stock_analysis(self):
        scanner = MinerviniScanner()
        stock = pd.DataFrame(
            {
                "open": [99.8] * 60,
                "high": [100.5] * 60,
                "low": [99.5] * 60,
                "close": [100.0] * 60,
                "volume": [1000.0] * 60,
            },
            index=pd.date_range("2026-01-01", periods=60, freq="B"),
        )
        evaluated = {
            "symbol": "AAPL",
            "stage": "WAITING",
            "stage1": {"passed": True},
            "trend_template": {"passed": True},
            "vcp": {},
            "pullback": {},
            "reason": "waiting for setup",
        }

        def fake_sync(symbol):
            if symbol == "AAPL":
                return stock
            raise RuntimeError("market index unavailable")

        try:
            with (
                patch("minervini_v2.scanner.sync_symbol", side_effect=fake_sync),
                patch.object(scanner, "_evaluate_loaded_symbol", return_value=evaluated),
            ):
                result = scanner.scan_symbol("AAPL")

            self.assertEqual(result["stage"], "WAITING")
            self.assertIsNone(scanner.index_df)
            self.assertEqual(scanner.market_status["regime"], "UNKNOWN")
            self.assertIn("market index data is unavailable", scanner.market_status["reasons"][0])
        finally:
            scanner.close()


if __name__ == "__main__":
    unittest.main()
