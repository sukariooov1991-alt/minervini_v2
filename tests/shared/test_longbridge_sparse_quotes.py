import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from unittest.mock import patch

from minervini_v2.data.longbridge_provider import LongbridgeLiveProvider


class RecordingMonitor:
    def __init__(self):
        self.calls = []

    def update_live(self, **kwargs):
        self.calls.append(kwargs)
        return {"latest_alert": {"last_price": kwargs["price"], "last_volume": kwargs["volume"]}}


class LongbridgeSparseQuoteTests(unittest.TestCase):
    def setUp(self):
        self.provider = LongbridgeLiveProvider()
        self.monitor = RecordingMonitor()
        self.provider._monitors["AAPL.US"] = self.monitor
        self.receive_time = datetime(2026, 12, 18, 1, 0, tzinfo=ZoneInfo("America/New_York"))
        self.stale_price_time = datetime(2026, 12, 17, 21, 0, tzinfo=timezone.utc)

    def test_sparse_overnight_volume_update_is_not_rejected_by_stale_price_timestamp(self):
        first = SimpleNamespace(
            last_done="100.00",
            open="99.00",
            high="101.00",
            low="98.00",
            volume=1000,
            timestamp=self.stale_price_time,
            sequence=None,
            tag=0,
        )
        volume_only = SimpleNamespace(
            last_done=None,
            open=None,
            high=None,
            low=None,
            volume=1100,
            timestamp=self.stale_price_time,
            sequence=None,
            tag=0,
        )
        with patch("minervini_v2.data.longbridge_provider.now_et", return_value=self.receive_time):
            self.provider.dispatch_quote("AAPL.US", first)
            result = self.provider.dispatch_quote("AAPL.US", volume_only)

        self.assertIsNotNone(result)
        self.assertEqual(len(self.monitor.calls), 2)
        self.assertEqual(self.monitor.calls[-1]["price"], 100.0)
        self.assertEqual(self.monitor.calls[-1]["volume"], 1100.0)
        self.assertEqual(self.monitor.calls[-1]["session"], "OVERNIGHT")
        self.assertEqual(self.monitor.calls[-1]["timestamp"].date().isoformat(), "2026-12-18")
        self.assertEqual(
            self.monitor.calls[-1]["quote_timestamp"].date().isoformat(),
            "2026-12-17",
        )

    def test_missing_open_is_not_mistaken_for_the_first_quote_price(self):
        first = SimpleNamespace(
            last_done="100.00", open=None, high="101.00", low="99.00",
            volume=1000, timestamp=self.stale_price_time, sequence=1, tag=0,
        )
        open_update = SimpleNamespace(
            last_done=None, open="98.50", high=None, low=None,
            volume=None, timestamp=self.stale_price_time, sequence=2, tag=0,
        )
        with patch("minervini_v2.data.longbridge_provider.now_et", return_value=self.receive_time):
            self.provider.dispatch_quote("AAPL.US", first)
            self.provider.dispatch_quote("AAPL.US", open_update)
        self.assertEqual(self.monitor.calls[0]["open_price"], None)
        self.assertEqual(self.monitor.calls[1]["open_price"], 98.5)

    def test_older_price_is_ignored_without_dropping_the_session_volume_cache(self):
        first = SimpleNamespace(
            last_done="100.00", open="99.00", high="101.00", low="98.00",
            volume=1000, timestamp=self.stale_price_time, sequence=None, tag=0,
        )
        older = SimpleNamespace(
            last_done="99.00", open=None, high=None, low=None,
            volume=900, timestamp=datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc),
            sequence=None, tag=0,
        )
        with patch("minervini_v2.data.longbridge_provider.now_et", return_value=self.receive_time):
            self.provider.dispatch_quote("AAPL.US", first)
            result = self.provider.dispatch_quote("AAPL.US", older)

        self.assertIsNone(result)
        self.assertEqual(len(self.monitor.calls), 1)
        self.assertEqual(self.provider._latest_fields["AAPL.US"]["last_done"], 100.0)
        self.assertEqual(self.provider._latest_fields["AAPL.US"]["volume"], 1000.0)

    def test_newer_sequence_wins_and_revised_after_close_can_correct_cumulative_volume(self):
        first = SimpleNamespace(
            last_done="100.00", open="99.00", high="101.00", low="98.00",
            volume=1000, timestamp=self.stale_price_time, sequence=10, tag=0,
        )
        older_sequence = SimpleNamespace(
            last_done="102.00", open=None, high=None, low=None,
            volume=1200, timestamp=self.stale_price_time, sequence=9, tag=0,
        )
        revised = SimpleNamespace(
            last_done=None, open=None, high=None, low=None,
            volume=900, timestamp=self.stale_price_time, sequence=11, tag=1,
        )
        with patch("minervini_v2.data.longbridge_provider.now_et", return_value=self.receive_time):
            self.provider.dispatch_quote("AAPL.US", first)
            ignored = self.provider.dispatch_quote("AAPL.US", older_sequence)
            corrected = self.provider.dispatch_quote("AAPL.US", revised)

        self.assertIsNone(ignored)
        self.assertIsNotNone(corrected)
        self.assertEqual(len(self.monitor.calls), 2)
        self.assertEqual(self.monitor.calls[-1]["volume"], 900.0)
        self.assertEqual(self.provider._latest_fields["AAPL.US"]["last_done"], 100.0)


if __name__ == "__main__":
    unittest.main()
