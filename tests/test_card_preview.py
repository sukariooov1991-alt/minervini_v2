import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.scanner import MinerviniScanner


class EntryPreviewCachingTests(unittest.TestCase):
    def test_static_preview_is_calculated_once_until_a_live_quote_arrives(self):
        scanner = MinerviniScanner()
        index = pd.bdate_range("2026-08-01", periods=80)
        frame = pd.DataFrame(
            {
                "open": [100.0] * 80,
                "high": [101.0] * 80,
                "low": [98.0] * 80,
                "close": [100.0] * 80,
                "volume": [100000.0] * 80,
            },
            index=index,
        )
        scanner.results["AAPL"] = {
            "symbol": "AAPL",
            "stage": "WAITING",
            "setup_path": None,
            "trend_template": {"passed": True, "score": 7, "score_text": "7/7"},
            "vcp": {},
            "pullback": {},
            "market_filter": {"market_favorable": True},
        }
        scanner._stock_data["AAPL"] = frame
        scanner._card_order = ["AAPL"]
        preview = {
            "stop_loss": 95.0,
            "entry_zone_low": 101.0,
            "entry_zone_high": 106.0,
            "target": 115.0,
        }

        with patch(
            "minervini_v2.scanner.calculate_entry_alert",
            return_value=SimpleNamespace(to_dict=lambda: preview),
        ) as calculate_alert:
            first = scanner.build_card_for_symbol("AAPL")
            second = scanner.build_card_for_symbol("AAPL")

        calculate_alert.assert_called_once()
        self.assertEqual(first["stop_loss"], second["stop_loss"])
        self.assertEqual(scanner.results["AAPL"]["entry_preview"], preview)
        scanner.close()


if __name__ == "__main__":
    unittest.main()
