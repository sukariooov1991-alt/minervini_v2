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
        self.assertEqual(monitor.updates[0]["session"], "REGULAR")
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


    def test_volume_only_push_is_dispatched_and_recalculates_with_cached_price(self):
        volumes = []
        alerts = []
        monitor = FakeMonitor()
        provider = LongbridgeLiveProvider(
            on_alert=lambda symbol, alert: alerts.append((symbol, alert))
        )
        provider.on_volume = lambda symbol, payload: volumes.append((symbol, payload))
        provider.register_monitor("AAPL", monitor)

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="100.50",
                timestamp=datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc),
                open="100.00",
                high="101.00",
                low="99.00",
                volume=1000,
            ),
        )
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                timestamp=datetime(2026, 3, 25, 15, 1, tzinfo=timezone.utc),
                volume=1250,
            ),
        )

        self.assertEqual(len(volumes), 2)
        self.assertEqual(volumes[0][1]["volume"], 1000.0)
        self.assertEqual(volumes[1][0], "AAPL")
        self.assertEqual(volumes[1][1]["volume"], 1250.0)
        self.assertEqual(len(monitor.updates), 2)
        self.assertEqual(monitor.updates[-1]["price"], 100.5)
        self.assertEqual(monitor.updates[-1]["volume"], 1250.0)
        self.assertEqual(alerts[-1][0], "AAPL")

    def test_price_and_volume_callbacks_are_independent(self):
        prices = []
        volumes = []
        provider = LongbridgeLiveProvider()
        provider.on_price = lambda symbol, payload: prices.append((symbol, payload))
        provider.on_volume = lambda symbol, payload: volumes.append((symbol, payload))

        provider.dispatch_quote(
            "MSFT.US",
            SimpleNamespace(
                last_done="420.25",
                timestamp=datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc),
            ),
        )
        provider.dispatch_quote(
            "MSFT.US",
            SimpleNamespace(
                volume=250000,
                timestamp=datetime(2026, 3, 25, 15, 1, tzinfo=timezone.utc),
            ),
        )

        self.assertEqual(len(prices), 1)
        self.assertEqual(prices[0][1]["price"], 420.25)
        self.assertEqual(len(volumes), 1)
        self.assertEqual(volumes[0][1]["volume"], 250000.0)

    def test_quote_sequence_prevents_price_rollback_with_same_timestamp(self):
        prices = []
        provider = LongbridgeLiveProvider()
        provider.on_price = lambda symbol, payload: prices.append(payload["price"])
        timestamp = datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc)

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(last_done="100.25", timestamp=timestamp, sequence=100),
        )
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(last_done="100.50", timestamp=timestamp, sequence=102),
        )
        # A delayed push with an older sequence must not roll the UI back.
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(last_done="100.30", timestamp=timestamp, sequence=101),
        )

        self.assertEqual(prices, [100.25, 100.50])

    def test_quote_sequence_can_restart_on_a_new_trading_session(self):
        prices = []
        provider = LongbridgeLiveProvider()
        provider.on_price = lambda symbol, payload: prices.append(payload["price"])

        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="100.25",
                timestamp=datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc),
                sequence=999,
            ),
        )
        # A later session may restart its per-stream sequence counter.
        provider.dispatch_quote(
            "AAPL.US",
            SimpleNamespace(
                last_done="101.00",
                timestamp=datetime(2026, 3, 26, 15, 0, tzinfo=timezone.utc),
                sequence=1,
            ),
        )

        self.assertEqual(prices, [100.25, 101.0])

    def test_unsubscribe_failure_is_reported_and_subscription_is_retained(self):
        class FakeContext:
            def unsubscribe(self, symbols, sub_types):
                raise RuntimeError("provider unavailable")

        provider = LongbridgeLiveProvider()
        provider._context = FakeContext()
        provider._sub_type = "Quote"
        provider._subscribed_symbols.add("AAPL.US")

        with self.assertRaisesRegex(RuntimeError, "AAPL.US"):
            provider.unsubscribe("AAPL")

        # Keep local state truthful so the app does not claim that the
        # provider released a subscription which it failed to cancel.
        self.assertIn("AAPL.US", provider._subscribed_symbols)

    def test_subscribe_many_batches_unique_symbols_once(self):
        class FakeContext:
            def __init__(self):
                self.subscribe_calls = []

            def subscribe(self, symbols, sub_types):
                self.subscribe_calls.append((list(symbols), list(sub_types)))

        provider = LongbridgeLiveProvider()
        context = FakeContext()
        provider._context = context
        provider._sub_type = "Quote"
        provider.register_monitor("AAPL", FakeMonitor())
        provider.register_monitor("NVDA", FakeMonitor())

        accepted = provider.subscribe_many(["AAPL", "NVDA", "AAPL"])

        self.assertEqual(set(accepted), {"AAPL", "NVDA"})
        self.assertEqual(len(context.subscribe_calls), 1)
        self.assertEqual(
            context.subscribe_calls[0][0],
            ["AAPL.US", "NVDA.US"],
        )
        provider.subscribe_many(["AAPL", "NVDA"])
        self.assertEqual(len(context.subscribe_calls), 1)


if __name__ == "__main__":
    unittest.main()
