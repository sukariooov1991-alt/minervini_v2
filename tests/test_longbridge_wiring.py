import unittest

import pandas as pd
from unittest.mock import patch

from minervini_v2.server import ScannerAppState
from minervini_v2.scanner import MinerviniScanner, _WaitingCandidateMonitor


def make_frame():
    index = pd.date_range("2026-01-01", periods=60, freq="B")
    return pd.DataFrame(
        {
            "open": [99.8] * 60,
            "high": [100.5] * 60,
            "low": [99.5] * 60,
            "close": [100.0] * 60,
            "volume": [1000.0] * 60,
        },
        index=index,
    )


class LongbridgeWiringTests(unittest.TestCase):
    def test_data_error_on_research_stops_existing_live_subscription(self):
        scanner = MinerviniScanner()
        monitor = object()
        scanner.results["AAPL"] = {"symbol": "AAPL", "stage": "WAITING"}
        scanner.live_monitors["AAPL"] = monitor
        scanner.longbridge.register_monitor("AAPL", monitor)
        scanner.longbridge._subscribed_symbols.add("AAPL.US")

        with patch("minervini_v2.scanner.sync_symbol", side_effect=RuntimeError("Yahoo unavailable")):
            result = scanner.scan_symbol("AAPL")

        self.assertEqual(result["stage"], "DATA_ERROR")
        self.assertFalse(result["live_monitor_created"])
        self.assertFalse(result["live_monitor_subscribed"])
        self.assertNotIn("AAPL", scanner.live_monitors)
        self.assertNotIn("AAPL.US", scanner.longbridge._subscribed_symbols)


    def test_failed_unsubscribe_keeps_subscription_flag_true(self):
        scanner = MinerviniScanner()
        try:
            monitor = object()
            scanner.results["AAPL"] = {"symbol": "AAPL", "stage": "WAITING"}
            scanner.live_monitors["AAPL"] = monitor
            scanner.longbridge.register_monitor("AAPL", monitor)
            scanner.longbridge._subscribed_symbols.add("AAPL.US")
            with patch.object(
                scanner.longbridge,
                "unsubscribe",
                side_effect=RuntimeError("provider unavailable"),
            ):
                self.assertFalse(scanner.stop_live_monitoring("AAPL"))

            result = scanner.results["AAPL"]
            self.assertFalse(result["live_monitor_created"])
            self.assertTrue(result["live_monitor_subscribed"])
            self.assertIn("live_monitor_error", result)
            self.assertIn("AAPL.US", scanner.longbridge._subscribed_symbols)
        finally:
            scanner.close()

    def test_session_change_discards_old_live_quote_replay(self):
        state = ScannerAppState()
        try:
            state._last_session = "REGULAR"
            state._latest_live_quotes["AAPL"] = {
                "price": 200.0,
                "volume": 1000.0,
                "session": "REGULAR",
                "field_timestamps": {
                    "price": "2026-03-25T15:00:00+00:00",
                    "volume": "2026-03-25T15:01:00+00:00",
                },
            }
            with patch.object(state, "current_session", return_value="AFTER_HOURS"):
                state._publish_session_if_changed()

            self.assertEqual(state._latest_live_quotes, {})
        finally:
            state.close()

    def test_live_quote_replay_uses_timestamp_for_each_field(self):
        state = ScannerAppState()
        try:
            state._publish_live_field(
                "AAPL",
                "price",
                {"price": 201.0, "timestamp": "2026-03-25T15:00:00+00:00"},
            )
            state._publish_live_field(
                "AAPL",
                "volume",
                {"volume": 1200.0, "timestamp": "2026-03-25T15:01:00+00:00"},
            )
            replay = state._latest_live_quote_messages(["AAPL"])
            by_type = {message["type"]: message for message in replay}

            self.assertEqual(
                by_type["live_price"]["timestamp"],
                "2026-03-25T15:00:00+00:00",
            )
            self.assertEqual(
                by_type["live_volume"]["timestamp"],
                "2026-03-25T15:01:00+00:00",
            )
        finally:
            state.close()

    def test_scanner_initializes_longbridge_provider(self):
        scanner = MinerviniScanner()
        try:
            self.assertIsNotNone(scanner.longbridge)
            self.assertTrue(callable(scanner.longbridge.on_alert))
            self.assertIs(scanner.longbridge.on_alert.__self__, scanner)
        finally:
            scanner.close()

    def test_server_installs_live_alert_and_independent_field_callbacks(self):
        state = ScannerAppState()
        try:
            self.assertTrue(callable(state.scanner.longbridge.on_alert))
            for callback_name in ("on_price", "on_volume", "on_high", "on_low", "on_open"):
                callback = getattr(state.scanner.longbridge, callback_name)
                self.assertTrue(callable(callback))
                self.assertIs(callback.__self__, state)
        finally:
            state.close()

    def test_monitor_marks_subscription_only_when_longbridge_accepts_it(self):
        for accepted, expected in ((["AAPL"], True), ([], False)):
            scanner = MinerviniScanner()
            try:
                scanner.results["AAPL"] = {
                    "stage": "WAITING",
                    "stage1": {"passed": True},
                    "trend_template": {"passed": True},
                }
                scanner._stock_data["AAPL"] = make_frame()
                with (
                    patch.object(scanner.longbridge, "register_monitor"),
                    patch.object(scanner.longbridge, "subscribe_many", return_value=accepted),
                ):
                    self.assertEqual(
                        scanner.start_live_monitoring("AAPL", subscribe=True),
                        expected,
                    )
                result = scanner.results["AAPL"]
                self.assertTrue(result["live_monitor_created"])
                self.assertEqual(result["live_monitor_subscribed"], expected)
                self.assertEqual(bool(result.get("live_monitor_error")), not expected)
            finally:
                scanner.close()

    def test_monitoring_multiple_symbols_keeps_all_subscriptions_active(self):
        scanner = MinerviniScanner()
        try:
            for symbol in ("AAPL", "MSFT"):
                scanner.results[symbol] = {
                    "stage": "WAITING",
                    "stage1": {"passed": True},
                    "trend_template": {"passed": True},
                }
                scanner._stock_data[symbol] = make_frame()

            with (
                patch.object(scanner.longbridge, "register_monitor"),
                patch.object(scanner.longbridge, "unregister_monitor") as unregister,
                patch.object(scanner.longbridge, "unsubscribe") as unsubscribe,
                patch.object(
                    scanner.longbridge,
                    "subscribe_many",
                    side_effect=[["AAPL"], ["AAPL", "MSFT"]],
                ),
            ):
                self.assertTrue(scanner.start_live_monitoring("AAPL"))
                self.assertTrue(scanner.start_live_monitoring("MSFT"))

            unsubscribe.assert_not_called()
            unregister.assert_not_called()
            self.assertEqual(set(scanner.live_monitors), {"AAPL", "MSFT"})
            self.assertTrue(scanner.results["AAPL"]["live_monitor_subscribed"])
            self.assertTrue(scanner.results["MSFT"]["live_monitor_subscribed"])
        finally:
            scanner.close()

    def test_new_manual_search_preserves_previous_cards_and_monitoring(self):
        scanner = MinerviniScanner()
        try:
            scanner.results["AAPL"] = {
                "stage": "WAITING",
                "live_monitor_created": True,
                "live_monitor_subscribed": True,
            }
            scanner.live_monitors["AAPL"] = object()
            scanner._card_order = ["AAPL"]
            scanner._saved_cards["AAPL"] = {"symbol": "AAPL"}
            scanner._stock_data["AAPL"] = make_frame()
            scanner.index_df = make_frame()

            def evaluate_new_symbol(symbol, frame):
                result = {"symbol": symbol, "stage": "STAGE1_NOT_CONFIRMED"}
                scanner.results[symbol] = result
                scanner._record_card_order(symbol, result)
                return result

            with (
                patch("minervini_v2.scanner.sync_symbol", return_value=make_frame()),
                patch.object(scanner.longbridge, "unregister_monitor") as unregister,
                patch.object(scanner.longbridge, "unsubscribe") as unsubscribe,
                patch.object(
                    scanner,
                    "_evaluate_loaded_symbol",
                    side_effect=evaluate_new_symbol,
                ),
            ):
                result = scanner.scan_symbol("MSFT")

            self.assertEqual(result["stage"], "STAGE1_NOT_CONFIRMED")
            unregister.assert_not_called()
            unsubscribe.assert_not_called()
            self.assertEqual(set(scanner.live_monitors), {"AAPL"})
            self.assertEqual(scanner._card_order, ["AAPL", "MSFT"])
            self.assertIn("AAPL", scanner._saved_cards)
            self.assertEqual(set(scanner.results), {"AAPL", "MSFT"})
            self.assertIn("AAPL", scanner._stock_data)
            self.assertEqual(
                [card["symbol"] for card in scanner.to_ui_cards()],
                ["AAPL", "MSFT"],
            )
        finally:
            scanner.close()

    def test_waiting_reevaluation_preserves_subscription_state(self):
        scanner = MinerviniScanner()
        try:
            scanner.results["AAPL"] = {
                "stage": "WAITING",
                "stage1": {"passed": True},
                "trend_template": {"passed": True},
                "live_monitor_created": True,
                "live_monitor_subscribed": True,
            }
            scanner._stock_data["AAPL"] = make_frame()
            monitor = _WaitingCandidateMonitor(scanner, "AAPL", make_frame())

            class DummyAlert:
                def to_dict(self):
                    return {"last_price": 100.25}

            reevaluated = {
                "symbol": "AAPL",
                "stage": "WAITING",
                "stage1": {"passed": True},
                "trend_template": {"passed": True},
                "setup_path": None,
                "setup_candidates": [],
                "entry_preview": None,
                "reason": "waiting",
            }
            with (
                patch("minervini_v2.scanner.evaluate_stock", return_value=reevaluated),
                patch("minervini_v2.scanner.calculate_entry_alert", return_value=DummyAlert()),
            ):
                result = monitor.update_live(
                    timestamp="2026-03-25T15:00:00Z",
                    price=100.25,
                    high=100.5,
                    low=99.8,
                    volume=1200,
                    open_price=100.0,
                )
            self.assertTrue(result["live_monitor_created"])
            self.assertTrue(result["live_monitor_subscribed"])
            self.assertEqual(result["latest_alert"], {
                "last_price": 100.25,
                "last_volume": 1200.0,
            })
        finally:
            scanner.close()


if __name__ == "__main__":
    unittest.main()
