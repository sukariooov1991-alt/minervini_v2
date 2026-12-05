import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from minervini_v2.data.longbridge_provider import LongbridgeLiveProvider


class FakeMonitor:
    def __init__(self):
        self.updates = []

    def update_live(self, **kwargs):
        self.updates.append(kwargs)
        return {"last_price": kwargs["price"]}


class LongbridgeQuoteDispatchTests(unittest.TestCase):
    def test_quote_push_updates_raw_price_and_entry_monitor(self):
        alerts = []
        raw_quotes = []
        monitor = FakeMonitor()
        provider = LongbridgeLiveProvider(on_alert=lambda symbol, alert: alerts.append((symbol, alert)))
        provider.on_quote = lambda symbol, quote: raw_quotes.append((symbol, quote))
        provider.register_monitor("AAPL", monitor)

        timestamp = datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc)
        alert = provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="100.50",
                timestamp=timestamp,
                open="100.00",
                high="101.00",
                low="99.00",
                volume=1000,
            ),
        )

        self.assertEqual(alert["last_price"], 100.5)
        self.assertEqual(raw_quotes[0][0], "AAPL")
        self.assertEqual(raw_quotes[0][1]["price"], 100.5)
        self.assertEqual(monitor.updates[0]["price"], 100.5)
        self.assertEqual(monitor.updates[0]["high"], 101.0)
        self.assertEqual(monitor.updates[0]["low"], 99.0)
        self.assertEqual(monitor.updates[0]["volume"], 1000.0)
        self.assertEqual(alerts[0][0], "AAPL")

    def test_sparse_quote_uses_cached_fields_and_old_ticks_are_ignored(self):
        raw_quotes = []
        monitor = FakeMonitor()
        provider = LongbridgeLiveProvider()
        provider.on_quote = lambda symbol, quote: raw_quotes.append((symbol, quote))
        provider.register_monitor("AAPL", monitor)

        first_timestamp = datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc)
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="100.50",
                timestamp=first_timestamp,
                open="100.00",
                high="101.00",
                low="99.00",
                volume=1000,
            ),
        )
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="100.75",
                timestamp=datetime(2026, 3, 25, 15, 1, tzinfo=timezone.utc),
            ),
        )

        self.assertEqual(len(monitor.updates), 2)
        self.assertEqual(monitor.updates[-1]["price"], 100.75)
        self.assertEqual(monitor.updates[-1]["high"], 101.0)
        self.assertEqual(monitor.updates[-1]["low"], 99.0)
        self.assertEqual(monitor.updates[-1]["volume"], 1000.0)
        self.assertEqual(len(raw_quotes), 2)

        ignored = provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="98.00",
                timestamp=datetime(2026, 3, 25, 15, 0, 30, tzinfo=timezone.utc),
            ),
        )
        self.assertIsNone(ignored)
        self.assertEqual(len(monitor.updates), 2)
        self.assertEqual(len(raw_quotes), 2)


if __name__ == "__main__":
    unittest.main()
