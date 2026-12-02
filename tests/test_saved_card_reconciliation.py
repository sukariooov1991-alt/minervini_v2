import unittest
from unittest.mock import patch

import pandas as pd

from minervini_v2.scanner import MinerviniScanner


class SavedCardReconciliationTests(unittest.TestCase):
    def test_completed_scan_removes_cards_for_symbols_no_longer_eligible(self):
        scanner = MinerviniScanner()
        scanner.results = {
            "AAPL": {"stage": "WAITING"},
            "MSFT": {"stage": "TREND_TEMPLATE_FAILED"},
        }
        scanner._saved_cards = {
            "AAPL": {"symbol": "AAPL"},
            "MSFT": {"symbol": "MSFT"},
            "OLD": {"symbol": "OLD"},
        }
        scanner._card_order = ["AAPL", "MSFT", "OLD"]

        scanner._reconcile_saved_cards()

        self.assertEqual(scanner._saved_cards, {"AAPL": {"symbol": "AAPL"}})
        self.assertEqual(scanner._card_order, ["AAPL"])
        scanner.close()


    def test_stopping_new_scan_restores_previous_cards_and_live_monitors(self):
        class FakeLongbridge:
            def __init__(self):
                self.monitors = {}
                self.subscribed = []

            def unregister_monitor(self, symbol):
                self.monitors.pop(symbol, None)

            def unsubscribe_many(self, symbols):
                self.subscribed = [item for item in self.subscribed if item not in symbols]

            def register_monitor(self, symbol, monitor):
                self.monitors[symbol] = monitor

            def subscribe_many(self, symbols):
                self.subscribed.extend(symbols)

            def close(self):
                pass

        scanner = MinerviniScanner()
        fake_longbridge = FakeLongbridge()
        scanner.longbridge = fake_longbridge
        frame = pd.DataFrame(
            {"close": [100.0]},
            index=pd.to_datetime(["2026-12-01"]),
        )
        monitor = object()
        scanner.index_df = frame
        scanner.results = {"AAPL": {"stage": "WAITING"}}
        scanner._stock_data = {"AAPL": frame}
        scanner.live_monitors = {"AAPL": monitor}
        scanner._saved_cards = {"AAPL": {"symbol": "AAPL"}}
        scanner._card_order = ["AAPL"]

        calls = {"count": 0}

        def stop_after_state_is_cleared():
            calls["count"] += 1
            return calls["count"] >= 3

        with patch.object(scanner, "load_market_data", return_value=frame):
            result = scanner.scan_all(stop_callback=stop_after_state_is_cleared)

        self.assertIn("AAPL", result)
        self.assertIs(scanner.live_monitors["AAPL"], monitor)
        self.assertIs(scanner._stock_data["AAPL"], frame)
        self.assertEqual(fake_longbridge.monitors, {"AAPL": monitor})
        self.assertIn("AAPL", fake_longbridge.subscribed)
        scanner.close()


if __name__ == "__main__":
    unittest.main()
