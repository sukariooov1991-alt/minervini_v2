import unittest
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from minervini_v2.analysis.market_filter import check_market_regime
from minervini_v2.analysis.pipeline import evaluate_stock
from minervini_v2.analysis.stage1 import analyze_institutional_accumulation
from minervini_v2.data.longbridge_provider import LongbridgeLiveProvider
from minervini_v2.scanner import MinerviniScanner
from minervini_v2.data.market_time import ET, session_for_time


class FakeQuoteContext:
    def __init__(self):
        self.active = set()
        self.closed = False

    def subscribe(self, symbols, sub_types):
        self.active.update(symbols)

    def unsubscribe(self, symbols, sub_types):
        self.active.difference_update(symbols)

    def subscriptions(self):
        return [SimpleNamespace(symbol=symbol) for symbol in sorted(self.active)]

    def close(self):
        self.closed = True


class MarketSessionTests(unittest.TestCase):
    def test_sunday_daytime_is_closed_and_sunday_night_is_overnight(self):
        self.assertEqual(
            session_for_time(datetime(2026, 12, 13, 10, 0, tzinfo=ET)),
            "CLOSED",
        )
        self.assertEqual(
            session_for_time(datetime(2026, 12, 13, 21, 30, tzinfo=ET)),
            "OVERNIGHT",
        )

    def test_early_close_and_holiday_sessions(self):
        self.assertEqual(
            session_for_time(datetime(2026, 12, 24, 14, 0, tzinfo=ET)),
            "AFTER_HOURS",
        )
        self.assertEqual(
            session_for_time(datetime(2026, 12, 24, 18, 0, tzinfo=ET)),
            "CLOSED",
        )
        self.assertEqual(
            session_for_time(datetime(2026, 12, 25, 10, 0, tzinfo=ET)),
            "CLOSED",
        )


class MarketDiagnosticTests(unittest.TestCase):
    def test_insufficient_index_data_is_unknown_not_bearish(self):
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        result = check_market_regime(empty)
        self.assertEqual(result["regime"], "UNKNOWN")
        self.assertIsNone(result["market_favorable"])

    def test_unavailable_market_context_does_not_create_warning(self):
        dates = pd.bdate_range(end="2026-12-11", periods=260)
        close = np.linspace(30.0, 80.0, len(dates))
        frame = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )
        result = evaluate_stock("SMOKE", frame, index_df=None)
        self.assertIsNone(result["market_filter"]["market_favorable"])
        self.assertFalse(result["market_warning"])


class LongbridgeSubscriptionTests(unittest.TestCase):
    def test_subscription_state_is_verified_and_restored_after_disconnect(self):
        provider = LongbridgeLiveProvider()
        context = FakeQuoteContext()
        provider._context = context
        provider._sub_type = object()
        provider.register_monitor("AAPL", object())

        self.assertEqual(provider.subscribe_many(["AAPL"]), ["AAPL"])
        self.assertIn("AAPL.US", context.active)

        # Longbridge subscriptions are connection-scoped. Simulate a reconnect
        # that has cleared the server-side subscription list.
        context.active.clear()
        provider._reconcile_subscriptions()
        self.assertIn("AAPL.US", context.active)

        provider.unsubscribe("AAPL")
        self.assertNotIn("AAPL.US", context.active)
        provider.close()


class ScannerCardMappingTests(unittest.TestCase):
    def test_accumulation_diagnostic_is_exposed_from_pipeline_result(self):
        scanner = MinerviniScanner()
        diagnostic = {
            "status": "UP_WEEKS_AVERAGE_VOLUME_HIGHER",
            "qualification_role": "diagnostic_only",
        }
        scanner.results["AAPL"] = {
            "stage": "WAITING",
            "institutional_accumulation": diagnostic,
            "stage1": {},
            "stage2": {},
            "vcp": {},
            "pullback": {},
        }
        try:
            card = scanner.build_card_for_symbol("AAPL")
            self.assertEqual(card["stage1_accumulation"], diagnostic)
        finally:
            scanner.close()


class InstitutionalAccumulationDiagnosticTests(unittest.TestCase):
    def test_reports_daily_and_weekly_demand_supply_evidence_without_qualifying(self):
        dates = pd.bdate_range(end="2026-12-11", periods=120)
        close = np.full(len(dates), 50.0)
        volume = np.full(len(dates), 1_000_000.0)
        # Create several higher-volume up sessions, then a heavier-volume
        # down session to exercise the follow-through warning metric.
        for i in range(60, 100):
            close[i] = close[i - 1] * (1.006 if i % 3 else 0.998)
        volume[70] = 2_500_000.0
        close[70] = close[69] * 1.04
        volume[72] = 3_000_000.0
        close[72] = close[71] * 0.97
        for i in range(100, len(dates)):
            close[i] = close[i - 1] * (1.002 if i % 2 else 0.999)
        frame = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": volume,
            },
            index=dates,
        )

        result = analyze_institutional_accumulation(frame)

        self.assertEqual(result["qualification_role"], "diagnostic_only")
        self.assertFalse(result["institutional_buying_confirmed"])
        self.assertIn("daily_evidence", result)
        self.assertIn("up_days_on_above_prior_50_session_volume", result["daily_evidence"])
        self.assertIn("demand_days_followed_by_heavier_down_volume_within_5_sessions", result["daily_evidence"])
        self.assertIn("up_weeks_on_above_average_volume", result)
        self.assertIn("institutional ownership", " ".join(result["methodology_notes"]).lower())


if __name__ == "__main__":
    unittest.main()
