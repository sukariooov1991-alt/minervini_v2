import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from minervini_v2.data.longbridge_provider import LongbridgeLiveProvider


class RecordingMonitor:
    def __init__(self):
        self.updates = []

    def update_live(self, **kwargs):
        self.updates.append(kwargs)
        return kwargs


class RecordingContext:
    def __init__(self):
        self.calls = []

    def subscribe(self, symbols, sub_types):
        self.calls.append((symbols, sub_types))


class LongbridgeSparseQuoteTests(unittest.TestCase):
    def test_subscription_uses_supported_python_sdk_signature(self):
        provider = LongbridgeLiveProvider()
        context = RecordingContext()
        provider._context = context
        provider._sub_type = "quote"

        provider.subscribe_many(["AAPL", "MSFT"])

        self.assertEqual(len(context.calls), 1)
        symbols, sub_types = context.calls[0]
        self.assertEqual(symbols, ["AAPL.US", "MSFT.US"])
        self.assertEqual(sub_types, ["quote"])

    def test_raw_quote_callback_runs_even_without_a_live_model_monitor(self):
        provider = LongbridgeLiveProvider()
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),
                last_done=123.45,
                volume=9876,
            ),
        )

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][0], "AAPL")
        self.assertEqual(received[0][1]["price"], 123.45)
        self.assertEqual(received[0][1]["volume"], 9876.0)

    def test_sparse_event_does_not_rebroadcast_cached_price_as_fresh(self):
        provider = LongbridgeLiveProvider()
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))
        timestamp = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)

        provider.dispatch_quote("AAPL.US", SimpleNamespace(timestamp=timestamp, last_done=100.0))
        provider.dispatch_quote("AAPL.US", SimpleNamespace(timestamp=timestamp, volume=1200))

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][1]["price"], 100.0)

    def test_invalid_last_done_is_not_forwarded_to_browser(self):
        provider = LongbridgeLiveProvider()
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),
                last_done=float("nan"),
                volume=float("inf"),
            ),
        )

        self.assertEqual(received, [])

    def test_invalid_volume_does_not_break_valid_price_message(self):
        provider = LongbridgeLiveProvider()
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),
                last_done=123.45,
                volume=float("nan"),
            ),
        )

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][1]["price"], 123.45)
        self.assertEqual(received[0][1]["volume"], 0.0)

    def test_raw_quote_callback_runs_even_when_model_recalculation_fails(self):
        class BrokenMonitor:
            def update_live(self, **kwargs):
                raise ValueError("model calculation failed")

        provider = LongbridgeLiveProvider()
        provider.register_monitor("AAPL", BrokenMonitor())
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))

        result = provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),
                last_done=124.50,
            ),
        )

        self.assertIsNone(result)
        self.assertEqual(received[0][1]["price"], 124.50)

    def test_older_price_tick_is_ignored_after_newer_sparse_event(self):
        provider = LongbridgeLiveProvider()
        monitor = RecordingMonitor()
        provider.register_monitor("AAPL", monitor)
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))

        initial = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
        sparse_newer = datetime(2026, 11, 30, 15, 1, tzinfo=timezone.utc)
        stale_price = datetime(2026, 11, 30, 15, 0, 59, tzinfo=timezone.utc)

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=initial, last_done=101.0, volume=1000),
        )
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=sparse_newer, volume=1200),
        )
        result = provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=stale_price, last_done=99.5, volume=900),
        )

        self.assertIsNone(result)
        self.assertEqual([item[1]["price"] for item in received], [101.0])
        self.assertEqual(len(monitor.updates), 1)
        self.assertEqual(monitor.updates[0]["price"], 101.0)
        self.assertEqual(provider._latest_fields["AAPL.US"]["volume"], 1200.0)
        self.assertEqual(provider._latest_quote_timestamps["AAPL.US"], sparse_newer)

    def test_out_of_order_price_tick_is_ignored(self):
        provider = LongbridgeLiveProvider()
        monitor = RecordingMonitor()
        provider.register_monitor("AAPL", monitor)
        received = []
        provider.on_quote = lambda symbol, quote: received.append((symbol, quote))

        newer = datetime(2026, 11, 30, 15, 1, tzinfo=timezone.utc)
        older = datetime(2026, 11, 30, 15, 0, 59, tzinfo=timezone.utc)
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=newer, last_done=101.25, volume=1000),
        )
        result = provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=older, last_done=99.50, volume=900),
        )

        self.assertIsNone(result)
        self.assertEqual([item[1]["price"] for item in received], [101.25])
        self.assertEqual(len(monitor.updates), 1)
        self.assertEqual(monitor.updates[0]["price"], 101.25)

    def test_unchanged_quote_fields_are_retained_between_pushes(self):
        provider = LongbridgeLiveProvider()
        monitor = RecordingMonitor()
        provider.register_monitor("AAPL", monitor)
        timestamp = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=timestamp,
                last_done=100.0,
                open=98.0,
                high=101.0,
                low=97.5,
                volume=120000,
            ),
        )
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=timestamp,
                last_done=100.5,
            ),
        )

        self.assertEqual(len(monitor.updates), 2)
        second = monitor.updates[-1]
        self.assertEqual(second["price"], 100.5)
        self.assertEqual(second["open_price"], 98.0)
        self.assertEqual(second["high"], 101.0)
        self.assertEqual(second["low"], 97.5)
        self.assertEqual(second["volume"], 120000.0)


if __name__ == "__main__":
    unittest.main()
