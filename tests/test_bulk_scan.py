import threading
import unittest
from unittest.mock import patch

from minervini_v2.server import ScannerAppState


class _FakeLongbridge:
    on_price = None
    on_volume = None
    on_high = None
    on_low = None
    on_open = None

    def __init__(self):
        self.bulk_subscribe_calls = 0

    def subscribe_many(self, symbols):
        self.bulk_subscribe_calls += 1
        return list(symbols)


class _FakeScanner:
    def __init__(self):
        self.longbridge = _FakeLongbridge()
        self.results = {}
        self.live_monitors = {}
        self._card_order = []
        self._saved_cards = {}

    @staticmethod
    def _canonical_symbol(symbol):
        return symbol.strip().upper().replace(".", "-")

    def load_market_data(self):
        return None

    def scan_symbol(self, symbol, *, refresh_market=True):
        self.results[symbol] = {"stage": "WAITING"}
        return self.results[symbol]

    def start_live_monitoring(self, symbol, subscribe=True):
        self.live_monitors[symbol] = object()
        return bool(subscribe)

    def close(self):
        return None


class BulkScanProgressTests(unittest.TestCase):
    def _make_state(self):
        scanner_patch = patch("minervini_v2.server.MinerviniScanner", _FakeScanner)
        emitter_patch = patch.object(ScannerAppState, "_start_emitter", lambda _self: None)
        scanner_patch.start()
        emitter_patch.start()
        self.addCleanup(scanner_patch.stop)
        self.addCleanup(emitter_patch.stop)
        state = ScannerAppState()
        state._publish_symbol_update = lambda _symbol, is_live_quote=False: None
        self.addCleanup(state.close)
        return state

    def test_bulk_scan_deduplicates_symbols_and_reports_completion(self):
        state = self._make_state()
        self.assertTrue(state.start_bulk_scan(["aapl", "MSFT", "AAPL"]))
        thread = state._scan_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=3)
        progress = state.scan_progress_payload()
        self.assertEqual(progress["status"], "completed")
        self.assertEqual(progress["total"], 2)
        self.assertEqual(progress["completed"], 2)
        self.assertEqual(progress["succeeded"], 2)
        self.assertEqual(progress["percent"], 100)
        self.assertEqual(state.scanner.longbridge.bulk_subscribe_calls, 1)

    def test_stop_finishes_current_symbol_and_prevents_next_symbol(self):
        state = self._make_state()
        started = threading.Event()
        release = threading.Event()

        def slow_scan(symbol, *, refresh_market=True):
            started.set()
            release.wait(timeout=3)
            state.scanner.results[symbol] = {"stage": "WAITING"}
            return state.scanner.results[symbol]

        state.scanner.scan_symbol = slow_scan
        self.assertTrue(state.start_bulk_scan(["AAPL", "MSFT"]))
        self.assertTrue(started.wait(timeout=2))
        self.assertFalse(state.start_bulk_scan(["NVDA"]))
        self.assertTrue(state.stop_bulk_scan())
        release.set()
        thread = state._scan_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=3)
        progress = state.scan_progress_payload()
        self.assertEqual(progress["status"], "stopped")
        self.assertEqual(progress["completed"], 1)
        self.assertIsNone(progress["current_symbol"])


if __name__ == "__main__":
    unittest.main()
