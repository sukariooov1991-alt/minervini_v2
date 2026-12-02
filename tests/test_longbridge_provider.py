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

    def test_zero_placeholders_do_not_overwrite_valid_quote_fields(self):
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
                open=0,
                high=0,
                low=0,
                volume=0,
            ),
        )

        self.assertEqual(len(monitor.updates), 2)
        second = monitor.updates[-1]
        self.assertEqual(second["price"], 100.5)
        self.assertEqual(second["open_price"], 98.0)
        self.assertEqual(second["high"], 101.0)
        self.assertEqual(second["low"], 97.5)
        self.assertEqual(second["volume"], 0.0)

    def test_zero_last_done_is_ignored_instead_of_sent_to_monitor(self):
        provider = LongbridgeLiveProvider()
        monitor = RecordingMonitor()
        provider.register_monitor("AAPL", monitor)
        timestamp = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)

        self.assertIsNone(provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=timestamp, last_done=0, high=0, low=0),
        ))
        self.assertEqual(monitor.updates, [])

        result = provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(timestamp=timestamp, last_done=100.0),
        )
        self.assertIsNotNone(result)
        self.assertEqual(len(monitor.updates), 1)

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
