import unittest
from unittest.mock import patch

from minervini_v2.server import ScannerAppState


class FakeLongbridge:
    def __init__(self):
        self.on_alert = None

    def close(self):
        pass


class FakeScanner:
    def __init__(self):
        self.longbridge = FakeLongbridge()
        self.results = {}
        self._saved_cards = {}
        self._evaluate_loaded_symbol = lambda symbol, frame: {"symbol": symbol}
        self._handle_live_alert = lambda symbol, alert: None

    @staticmethod
    def _canonical_symbol(symbol):
        return str(symbol).upper()

    def get_progress(self):
        return {"seq": 0, "active": False}

    def build_card_for_symbol(self, symbol, include_waiting=True):
        return None


class LiveCallbackBindingTests(unittest.TestCase):
    def test_cards_are_not_built_or_published_during_initial_scan(self):
        with (
            patch("minervini_v2.server.MinerviniScanner", FakeScanner),
            patch.object(ScannerAppState, "_start_emitter", lambda self: None),
        ):
            state = ScannerAppState()
        state._scanning = True
        state.scanner.build_card_for_symbol = lambda *args, **kwargs: self.fail(
            "card construction must be deferred until scan completion"
        )
        state._publish_symbol_update("AAPL")
        with patch.object(state, "current_session", return_value="REGULAR"):
            payload = state.status_payload()
        self.assertEqual(payload["cards"], [])

    def test_live_quotes_are_buffered_and_replayed_after_scan_cards_exist(self):
        with (
            patch("minervini_v2.server.MinerviniScanner", FakeScanner),
            patch.object(ScannerAppState, "_start_emitter", lambda self: None),
        ):
            state = ScannerAppState()

        messages = []
        with (
            patch.object(state, "current_session", return_value="REGULAR"),
            patch.object(state.ws_hub, "broadcast", side_effect=messages.append),
        ):
            state._handle_live_quote(
                "AAPL",
                {
                    "price": 123.45,
                    "volume": 9876,
                    "timestamp": "2026-12-02T15:00:00+00:00",
                    "session": "REGULAR",
                },
            )
            self.assertEqual(state._latest_live_quotes["AAPL"]["price"], 123.45)
            state._replay_latest_live_quotes(["AAPL"])

        self.assertEqual([message["type"] for message in messages], ["live_quote", "live_quote"])
        self.assertEqual(messages[-1]["symbol"], "AAPL")
        self.assertEqual(messages[-1]["price"], 123.45)
        state.scanner.longbridge.close()

    def test_market_session_changes_are_broadcast_even_when_scan_is_idle(self):
        with (
            patch("minervini_v2.server.MinerviniScanner", FakeScanner),
            patch.object(ScannerAppState, "_start_emitter", lambda self: None),
        ):
            state = ScannerAppState()

        messages = []
        with (
            patch.object(state, "current_session", side_effect=["REGULAR", "REGULAR", "AFTER_HOURS"]),
            patch.object(state.ws_hub, "broadcast", side_effect=messages.append),
        ):
            state._publish_session_if_changed()
            state._publish_session_if_changed()
            state._publish_session_if_changed()

        self.assertEqual(
            messages,
            [
                {"type": "market_session", "session": "REGULAR"},
                {"type": "market_session", "session": "AFTER_HOURS"},
            ],
        )

    def test_longbridge_uses_wrapped_callback_that_publishes_live_updates(self):
        with (
            patch("minervini_v2.server.MinerviniScanner", FakeScanner),
            patch.object(ScannerAppState, "_start_emitter", lambda self: None),
        ):
            state = ScannerAppState()

        self.assertIs(
            state.scanner.longbridge.on_alert,
            state.scanner._handle_live_alert,
        )
        self.assertIs(state.scanner.longbridge.on_quote.__self__, state)
        self.assertEqual(state.scanner.longbridge.on_quote.__func__, ScannerAppState._handle_live_quote)


if __name__ == "__main__":
    unittest.main()
