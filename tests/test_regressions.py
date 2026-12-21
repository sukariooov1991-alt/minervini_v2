import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.ai.gemini_auditor import _build_interaction_request_body, _build_prompt
from minervini_v2.analysis.market_filter import check_market_regime
from minervini_v2.analysis.pipeline import evaluate_stock
from minervini_v2.analysis.vcp import analyze_vcp
from minervini_v2.analysis.accumulation import (
    analyze_institutional_accumulation,
    _completed_weekly_bars,
)
from minervini_v2.analysis.trend_template import analyze_trend_template, _weekly_bars
from minervini_v2.data.longbridge_provider import LongbridgeLiveProvider
from minervini_v2.server import _origin_is_allowed
from minervini_v2.data.yahoo_provider import _yahoo_symbol, fetch_yahoo, fetch_yahoo_quarterly_fundamentals
from minervini_v2.scanner import MinerviniScanner, _card_status_label
from minervini_v2.data.market_time import ET, session_for_time


class WebSocketOriginGuardTests(unittest.TestCase):
    def test_same_host_websocket_origin_is_allowed(self):
        handler = SimpleNamespace(headers={
            "Origin": "https://scanner.example.com",
            "Host": "scanner.example.com",
        })
        self.assertTrue(_origin_is_allowed(handler))

    def test_cross_host_websocket_origin_is_rejected(self):
        handler = SimpleNamespace(headers={
            "Origin": "https://attacker.example",
            "Host": "scanner.example.com",
        })
        self.assertFalse(_origin_is_allowed(handler))

    def test_non_browser_websocket_without_origin_remains_supported(self):
        handler = SimpleNamespace(headers={"Host": "scanner.example.com"})
        self.assertTrue(_origin_is_allowed(handler))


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
    def test_market_regime_rejects_invalid_index_ohlc_instead_of_scoring_it(self):
        dates = pd.bdate_range("2025-01-02", periods=260)
        close = np.linspace(100.0, 150.0, len(dates))
        index_data = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(close), 100_000.0),
        }, index=dates)
        index_data.iloc[100, index_data.columns.get_loc("high")] = 1.0
        result = check_market_regime(index_data)
        self.assertEqual(result["regime"], "UNKNOWN")
        self.assertIsNone(result["market_favorable"])
        self.assertIn("failed validation", result["reasons"][0])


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
        with patch(
            "minervini_v2.analysis.pipeline.fetch_yahoo_quarterly_fundamentals",
            side_effect=ValueError("mock quarterly fundamentals unavailable"),
        ):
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


class ProviderIntegrationContractTests(unittest.TestCase):
    def test_yahoo_class_share_symbols_are_normalized_for_yfinance(self):
        self.assertEqual(_yahoo_symbol("BRK.B"), "BRK-B")
        self.assertEqual(_yahoo_symbol("BF.B"), "BF-B")

    def test_yahoo_401_crumb_error_retries_with_normalized_share_class(self):
        sample = pd.DataFrame(
            {
                "Open": [100.0], "High": [101.0], "Low": [99.0],
                "Close": [100.5], "Volume": [1000],
            },
            index=pd.DatetimeIndex(["2026-12-11"]),
        )
        attempts = {"count": 0}

        class FakeTicker:
            def __init__(self, symbol):
                self.symbol = symbol
                self._price_history = SimpleNamespace(_last_error=None)

            def history(self, **kwargs):
                attempts["count"] += 1
                if attempts["count"] < 3:
                    raise ValueError("HTTP 401 Invalid Crumb")
                return sample

        with (
            patch("yfinance.Ticker", side_effect=FakeTicker) as ticker_factory,
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
            patch("minervini_v2.data.yahoo_provider._extend_yahoo_cooldown"),
            patch("minervini_v2.data.yahoo_provider.time.sleep"),
        ):
            result = fetch_yahoo("BRK.B", period="3y")

        self.assertEqual(attempts["count"], 3)
        self.assertEqual(ticker_factory.call_args_list[-1].args[0], "BRK-B")
        self.assertEqual(float(result["Close"].iloc[-1]), 100.5)

    def test_quarterly_fundamentals_maps_margins_and_eps_surprises(self):
        periods = pd.to_datetime([
            "2025-06-30", "2025-09-30", "2025-12-31",
            "2026-03-31", "2026-06-30",
        ])
        statement = pd.DataFrame(
            {
                periods[0]: [100.0, 1.0, 40.0, 10.0, 7.0],
                periods[1]: [105.0, 1.1, 42.0, 11.0, 8.0],
                periods[2]: [110.0, 1.2, 44.0, 12.0, 9.0],
                periods[3]: [115.0, 1.3, 50.0, 14.0, 10.0],
                periods[4]: [120.0, 1.4, 55.0, 15.0, 11.0],
            },
            index=["Total Revenue", "Diluted EPS", "Gross Profit", "Operating Income", "Net Income"],
        )
        earnings = pd.DataFrame(
            {"epsActual": [1.0, 1.1, 1.2, 1.3, 1.4],
             "epsEstimate": [0.95, 1.12, 1.15, 1.25, 1.30]},
            index=pd.to_datetime([
                "2025-08-05", "2025-11-05", "2026-02-05",
                "2026-05-05", "2026-08-05",
            ]),
        )

        class FakeTicker:
            def __init__(self, symbol):
                self.symbol = symbol

            def get_income_stmt(self, freq="quarterly"):
                return statement

            def get_earnings_history(self):
                return earnings

        from minervini_v2.data import yahoo_provider

        with yahoo_provider._FUNDAMENTALS_CACHE_LOCK:
            yahoo_provider._FUNDAMENTALS_CACHE.pop("TEST", None)
        with (
            patch("yfinance.Ticker", side_effect=FakeTicker),
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
        ):
            result = fetch_yahoo_quarterly_fundamentals("TEST")

        self.assertAlmostEqual(float(result["gross_profit"].iloc[-1]), 55.0)
        surprises = result.attrs["earnings_surprises"]
        self.assertEqual(len(surprises), 5)
        self.assertAlmostEqual(float(surprises["surprise_pct"].iloc[-1]), (1.4 / 1.3 - 1) * 100)

    def test_quarterly_fundamentals_401_retries_with_normalized_share_class(self):
        periods = pd.to_datetime([
            "2025-06-30", "2025-09-30", "2025-12-31",
            "2026-03-31", "2026-06-30",
        ])
        statement = pd.DataFrame(
            {
                periods[0]: [100.0, 1.0],
                periods[1]: [105.0, 1.1],
                periods[2]: [110.0, 1.2],
                periods[3]: [115.0, 1.3],
                periods[4]: [120.0, 1.4],
            },
            index=["Total Revenue", "Diluted EPS"],
        )
        earnings = pd.DataFrame(
            {"epsActual": [1.0, 1.1, 1.2, 1.3, 1.4]},
            index=pd.to_datetime([
                "2025-08-05", "2025-11-05", "2026-02-05",
                "2026-05-05", "2026-08-05",
            ]),
        )
        attempts = {"count": 0}

        class FakeTicker:
            def __init__(self, symbol):
                self.symbol = symbol

            def get_income_stmt(self, freq="quarterly"):
                if freq != "quarterly":
                    return pd.DataFrame()
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise ValueError("HTTP 401 Invalid Crumb")
                return statement

            def get_earnings_history(self):
                return earnings

        from minervini_v2.data import yahoo_provider

        with yahoo_provider._FUNDAMENTALS_CACHE_LOCK:
            yahoo_provider._FUNDAMENTALS_CACHE.pop("BRK-B", None)
        with (
            patch("yfinance.Ticker", side_effect=FakeTicker) as ticker_factory,
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
            patch("minervini_v2.data.yahoo_provider._extend_yahoo_cooldown"),
            patch("minervini_v2.data.yahoo_provider.time.sleep"),
        ):
            result = fetch_yahoo_quarterly_fundamentals("BRK.B")

        self.assertEqual(attempts["count"], 2)
        self.assertEqual(ticker_factory.call_args_list[-1].args[0], "BRK-B")
        self.assertEqual(result["reported_at"].iloc[-1], pd.Timestamp("2026-08-05"))

    def test_yahoo_429_uses_shared_cooldown_before_retry(self):
        sample = pd.DataFrame(
            {
                "Open": [100.0], "High": [101.0], "Low": [99.0],
                "Close": [100.5], "Volume": [1000],
            },
            index=pd.DatetimeIndex(["2026-12-11"]),
        )
        attempts = {"count": 0}

        class FakeTicker:
            def __init__(self, symbol):
                self.symbol = symbol

            def history(self, **kwargs):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise ValueError("HTTP 429 Too Many Requests")
                return sample

        with (
            patch("yfinance.Ticker", side_effect=FakeTicker),
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
            patch("minervini_v2.data.yahoo_provider._extend_yahoo_cooldown") as cooldown,
            patch("minervini_v2.data.yahoo_provider.time.sleep"),
        ):
            result = fetch_yahoo("AAPL", period="3y")

        self.assertEqual(attempts["count"], 2)
        cooldown.assert_called_once()
        self.assertEqual(cooldown.call_args.args[0], 30)
        self.assertEqual(float(result["Close"].iloc[-1]), 100.5)

    def test_installed_longbridge_sdk_exposes_used_quote_api(self):
        from longbridge.openapi import Config, QuoteContext, SubType

        self.assertTrue(callable(Config.from_apikey_env))
        self.assertTrue(hasattr(QuoteContext, "subscribe"))
        self.assertTrue(hasattr(QuoteContext, "subscriptions"))
        self.assertTrue(hasattr(QuoteContext, "set_on_quote"))
        self.assertTrue(hasattr(SubType, "Quote"))


class LongbridgeLiveQuoteDispatchTests(unittest.TestCase):
    def test_price_and_sparse_volume_pushes_recalculate_the_monitor(self):
        class FakeMonitor:
            def __init__(self):
                self.calls = []

            def update_live(self, **kwargs):
                self.calls.append(kwargs)
                return {"stage": "WAITING"}

        provider = LongbridgeLiveProvider()
        monitor = FakeMonitor()
        provider.register_monitor("AAPL", monitor)
        price_events = []
        provider.on_price = lambda symbol, payload: price_events.append((symbol, payload))
        current = datetime(2026, 12, 14, 10, 0, tzinfo=ET)
        first_timestamp = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)

        try:
            with patch("minervini_v2.data.longbridge_provider.now_et", return_value=current):
                provider.dispatch_quote(
                    "AAPL.US",
                    SimpleNamespace(
                        last_done=100.0, open=99.0, high=101.0, low=98.0,
                        volume=1000, timestamp=first_timestamp, sequence=1,
                    ),
                )
                provider.dispatch_quote(
                    "AAPL.US",
                    SimpleNamespace(
                        volume=1100, timestamp=first_timestamp + timedelta(minutes=1),
                        sequence=2,
                    ),
                )

            self.assertEqual(len(monitor.calls), 2)
            self.assertEqual(monitor.calls[0]["price"], 100.0)
            self.assertEqual(monitor.calls[0]["volume"], 1000.0)
            self.assertEqual(monitor.calls[1]["price"], 100.0)
            self.assertEqual(monitor.calls[1]["volume"], 1100.0)
            self.assertTrue(monitor.calls[1]["volume_available"])
            self.assertEqual(len(price_events), 1)
            self.assertEqual(price_events[0][0], "AAPL")
        finally:
            provider.close()


    def test_received_live_quote_confirms_subscription_state_on_card(self):
        scanner = object.__new__(MinerviniScanner)
        scanner.results = {"AAPL": {"stage": "WAITING", "live_monitor_subscribed": False}}
        scanner.live_monitors = {}
        scanner._stock_data = {}
        scanner.on_live_alert = None
        scanner._handle_live_alert("AAPL", {
            "latest_alert": {"last_price": 100.0, "price_is_live": True}
        })
        result = scanner.results["AAPL"]
        self.assertTrue(result["live_monitor_created"])
        self.assertTrue(result["live_monitor_subscribed"])
        self.assertNotIn("live_monitor_error", result)

class CardStatusLabelTests(unittest.TestCase):
    def test_failed_qualification_is_not_hidden_by_live_subscription(self):
        label = _card_status_label(
            "WEINSTEIN_NOT_STAGE2", False, True, True, True, "STAGE_3"
        )
        self.assertEqual(label, "تشخيص Weinstein: STAGE 3 — لا ينتقل إلى Trend Template")

    def test_waiting_candidate_status_explains_vcp_or_pullback(self):
        label = _card_status_label("WAITING", False, True, True, True)
        self.assertEqual(label, "مراقبة لحظية — بانتظار VCP أو Pullback")

    def test_ready_status_distinguishes_subscription_without_first_quote(self):
        label = _card_status_label(
            "READY_FOR_LIVE_MONITORING", True, True, True, False
        )
        self.assertEqual(label, "جاهز — الاشتراك مقبول وبانتظار أول سعر")


class ScannerCardMappingTests(unittest.TestCase):
    def test_retained_setup_is_not_reported_as_currently_qualified_after_gate_failure(self):
        scanner = MinerviniScanner()
        scanner._stock_data["AAPL"] = Stage2SourceAlignmentTests.rising_history(periods=260)
        scanner.results["AAPL"] = {
            "stage": "TREND_TEMPLATE_FAILED",
            "setup_path": "VCP_PATH",
            "retained_setup_path": "VCP_PATH",
            "weinstein_gate_passed": True,
            "weinstein": {"available": True, "stage": "STAGE_2", "is_confirmed": True},
            "trend_template": {"passed": False, "status": "TREND_TEMPLATE_NOT_CONFIRMED", "criteria": {}, "metrics": {}},
            "fundamentals": {"available": True, "passed": True, "conditions": {}, "metrics": {}},
            "vcp": {"is_vcp": True, "pattern_state": "VCP_BREAKOUT", "conditions": {}, "breakout": {}},
            "pullback": {},
            "setup_candidates": [],
            "latest_alert": {},
        }
        try:
            card = scanner.build_card_for_symbol("AAPL")
            self.assertFalse(card["confirmed"])
            self.assertFalse(card["vcp_ok"])
            self.assertIsNone(card["setup_path"])
            self.assertEqual(card["retained_setup_path"], "VCP_PATH")
        finally:
            scanner.close()

    def test_stale_fallback_card_cannot_keep_old_green_qualification_flags(self):
        scanner = MinerviniScanner()
        scanner._saved_cards["AAPL"] = {
            "symbol": "AAPL",
            "stage": "READY_FOR_LIVE_MONITORING",
            "setup_path": "VCP_PATH",
            "confirmed": True,
            "trend_template_ok": True,
            "vcp_ok": True,
            "pullback_ok": False,
            "valid_plan": True,
            "stop_loss": 95.0,
            "entry_zone_low": 100.0,
            "target": 110.0,
        }
        scanner.results["AAPL"] = {
            "stage": "DATA_ERROR",
            "reason": "Yahoo refresh failed",
            "latest_alert": {},
            "data_quality": {},
        }
        try:
            card = scanner.build_card_for_symbol("AAPL")
            self.assertEqual(card["stage"], "STALE_DATA")
            self.assertFalse(card["confirmed"])
            self.assertFalse(card["trend_template_ok"])
            self.assertFalse(card["vcp_ok"])
            self.assertFalse(card["pullback_ok"])
            self.assertFalse(card["valid_plan"])
            self.assertIsNone(card["setup_path"])
            self.assertEqual(card["retained_setup_path"], "VCP_PATH")
            self.assertIsNone(card["stop_loss"])
        finally:
            scanner.close()

    def test_accumulation_diagnostic_is_exposed_from_pipeline_result(self):
        scanner = MinerviniScanner()
        diagnostic = {
            "status": "UP_WEEKS_AVERAGE_VOLUME_HIGHER",
            "qualification_role": "diagnostic_only",
        }
        scanner.results["AAPL"] = {
            "stage": "WAITING",
            "institutional_accumulation": diagnostic,
            "trend_template": {},
            "vcp": {},
            "pullback": {},
        }
        try:
            card = scanner.build_card_for_symbol("AAPL")
            self.assertEqual(card["institutional_accumulation"], diagnostic)
        finally:
            scanner.close()


class GeminiStructuredOutputRequestTests(unittest.TestCase):
    def test_interactions_request_uses_documented_json_response_format(self):
        schema = {"type": "object", "properties": {"status": {"type": "string"}}}
        body = _build_interaction_request_body("gemini-3.8-flash", "audit prompt", schema)
        self.assertEqual(body["response_format"]["type"], "text")
        self.assertEqual(body["response_format"]["mime_type"], "application/json")
        self.assertEqual(body["response_format"]["schema"], schema)


class Stage2SourceAlignmentTests(unittest.TestCase):
    @staticmethod
    def rising_history(end="2026-12-11", periods=251):
        dates = pd.bdate_range(end=end, periods=periods)
        close = np.linspace(100.0, 120.0, periods)
        return pd.DataFrame(
            {
                "open": close,
                "high": close,
                "low": np.full(periods, 100.0),
                "close": close,
                "volume": np.full(periods, 1_000_000.0),
            },
            index=dates,
        )

    def test_trend_template_uses_30_percent_advance_not_25(self):
        frame = self.rising_history(periods=252)
        at_25 = analyze_trend_template(
            frame, current_price=125.0, current_high=125.0,
            current_low=125.0, include_current_range=False,
        )
        at_30 = analyze_trend_template(
            frame, current_price=130.0, current_high=130.0,
            current_low=130.0, include_current_range=False,
        )
        criterion = "6_price_at_least_30_percent_above_52w_low"
        self.assertFalse(at_25["criteria"][criterion])
        self.assertTrue(at_30["criteria"][criterion])
        self.assertEqual(at_25["total_criteria"], 7)
        self.assertEqual(len(at_25["criteria"]), 7)
        self.assertFalse(any("relative_strength" in key for key in at_25["criteria"]))
        self.assertIn("absolute_advance_from_52w_low", at_30["component_scores"])
        self.assertNotIn("price_strength", at_30["component_scores"])

    def test_live_moving_averages_include_current_price(self):
        frame = self.rising_history(periods=252)
        live_price = 200.0
        result = analyze_trend_template(
            frame, current_price=live_price, current_high=live_price,
            current_low=live_price, include_current_range=False,
        )
        self.assertAlmostEqual(
            result["metrics"]["ma50"],
            (frame["close"].tail(49).sum() + live_price) / 50,
            places=4,
        )
        self.assertAlmostEqual(
            result["metrics"]["ma150"],
            (frame["close"].tail(149).sum() + live_price) / 150,
            places=4,
        )
        self.assertAlmostEqual(
            result["metrics"]["ma200"],
            (frame["close"].tail(199).sum() + live_price) / 200,
            places=4,
        )
        self.assertEqual(result["metrics"]["ma200_slope_lookback_sessions"], 21)

    def test_extended_hours_range_uses_all_252_completed_sessions(self):
        frame = self.rising_history(periods=252)
        frame.iloc[0, frame.columns.get_loc("low")] = 90.0
        live_price = 200.0
        result = analyze_trend_template(
            frame, current_price=live_price, current_high=live_price,
            current_low=live_price, include_current_range=False,
        )
        self.assertEqual(result["metrics"]["low_52w"], 90.0)
        self.assertEqual(result["metrics"]["high_52w"], 120.0)

    def test_live_price_replaces_existing_completed_session_close(self):
        frame = self.rising_history(periods=252)
        live_price = 200.0
        result = analyze_trend_template(
            frame, current_price=live_price, current_high=live_price,
            current_low=live_price, include_current_range=False,
            live_bar_in_frame=True,
        )
        expected_ma50 = (frame["close"].tail(50).sum() - frame["close"].iloc[-1] + live_price) / 50
        expected_ma200 = (frame["close"].tail(200).sum() - frame["close"].iloc[-1] + live_price) / 200
        self.assertAlmostEqual(result["metrics"]["ma50"], expected_ma50, places=4)
        self.assertAlmostEqual(result["metrics"]["ma200"], expected_ma200, places=4)
        self.assertEqual(result["metrics"]["daily_bars"], 252)
        self.assertTrue(result["metrics"]["live_bar_in_frame"])

    def test_four_to_five_month_ma200_rise_is_reported_as_non_gating_context(self):
        result = analyze_trend_template(self.rising_history(periods=350))
        self.assertEqual(result["metrics"]["ma200_preferred_slope_lookback_sessions"], 100)
        self.assertGreater(result["metrics"]["ma200_preferred_slope_pct"], 0)
        self.assertTrue(result["metrics"]["ma200_preferred_uptrend"])
        self.assertNotIn("ma200_preferred_uptrend", result["criteria"])

    def test_completed_final_week_is_kept_but_incomplete_week_is_dropped(self):
        completed = self.rising_history(end="2026-12-11", periods=80)
        incomplete = self.rising_history(end="2026-12-10", periods=80)
        self.assertEqual(_weekly_bars(completed, True).index[-1].date().isoformat(), "2026-12-11")
        self.assertLess(_weekly_bars(incomplete, True).index[-1].date().isoformat(), "2026-12-11")
        stage1_completed = completed.rename(columns={name: name.title() for name in completed.columns})
        stage1_incomplete = incomplete.rename(columns={name: name.title() for name in incomplete.columns})
        self.assertEqual(_completed_weekly_bars(stage1_completed).index[-1].date().isoformat(), "2026-12-11")
        self.assertLess(_completed_weekly_bars(stage1_incomplete).index[-1].date().isoformat(), "2026-12-11")


class PipelineSetupConfirmationTests(unittest.TestCase):
    def test_confirmed_setup_is_not_hidden_by_project_risk_plan_failure(self):
        dates = pd.bdate_range(end="2026-12-11", periods=260)
        close = np.linspace(50.0, 100.0, len(dates))
        frame = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )
        trend_template = {"passed": True, "score": 7, "total_criteria": 7, "status": "TREND_TEMPLATE_CONFIRMED"}
        candidate = {
            "path": "VCP_PATH",
            "kwargs": {"setup_type": "VCP"},
            "plan_valid": False,
            "rank": (0, 0, 0.0, -12.0),
            "entry_preview": {"valid_plan": False, "status": "Invalid_Plan"},
        }
        with (
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value={
                "stage": "STAGE_2", "label": "Stage 2", "available": True,
                "is_confirmed": True, "stage_results": {},
            }),
            patch("minervini_v2.analysis.pipeline.check_trend_template", return_value=trend_template),
            patch("minervini_v2.analysis.pipeline.fetch_yahoo_quarterly_fundamentals", return_value=pd.DataFrame()),
            patch("minervini_v2.analysis.pipeline.evaluate_fundamentals", return_value={
                "available": True, "passed": True, "score": 100,
                "conditions": {"eps": True, "sales": True}, "metrics": {},
            }),
            patch("minervini_v2.analysis.pipeline.analyze_institutional_accumulation", return_value={"qualification_role": "diagnostic_only"}),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={"is_vcp": True, "pattern_state": "VCP_BREAKOUT"}),
            patch("minervini_v2.analysis.pipeline.detect_pullback", return_value=SimpleNamespace(to_dict=lambda: {"pullback_active": False, "resume_signal": False})),
            patch("minervini_v2.analysis.pipeline._setup_entry_candidates", return_value=[candidate]),
        ):
            result = evaluate_stock(
                "TEST", frame, index_df=None, market_session="CLOSED",
                allow_completed_signal_confirmation=True,
            )
        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertEqual(result["setup_path"], "VCP_PATH")
        self.assertFalse(result["entry_preview"]["valid_plan"])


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




    def test_gemini_vcp_audit_uses_the_same_successive_volume_rule(self):
        prompt = _build_prompt(
            "TEST",
            pd.DataFrame(),
            {"trend_template": {}, "vcp": {}, "pullback": {}},
        )
        self.assertIn(
            "final contraction's average volume is below both the first contraction's average volume and the average Volume of prior.tail(50)",
            prompt,
        )
        self.assertIn(
            "volume_multiple_required",
            prompt,
        )
        self.assertIn(
            "20 bars before the latest bar",
            prompt,
        )
        self.assertIn(
            ">= the configured breakout volume multiple",
            prompt,
        )
        self.assertNotIn("relative-strength rating", prompt.lower())



class DashboardStage2LabelTests(unittest.TestCase):
    def test_dashboard_translates_the_two_first_current_trend_template_criteria(self):
        dashboard = (
            Path(__file__).resolve().parents[1]
            / "minervini_v2"
            / "web"
            / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn('"1_price_above_ma150_and_ma200"', dashboard)
        self.assertIn('"2_ma150_above_ma200"', dashboard)
        self.assertIn('STAGE_1: "المرحلة الأولى — بناء القاعدة"', dashboard)
        self.assertNotIn('item.vcp_ok === true || item.setup_path === "VCP_PATH"', dashboard)
        self.assertNotIn('item.pullback_ok === true || item.setup_path === "PULLBACK_PATH"', dashboard)
        self.assertIn("A browser snapshot is historical context only", dashboard)
        self.assertIn("retained_setup_path: item.setup_path || item.retained_setup_path || null", dashboard)


    def test_trend_template_rejects_multiple_intraday_bars_per_session(self):
        dates = pd.bdate_range("2025-01-02", periods=252)
        intraday_index = pd.DatetimeIndex([
            timestamp + pd.Timedelta(hours=hour)
            for timestamp in dates for hour in (10, 15)
        ])
        close = np.linspace(40.0, 100.0, len(intraday_index))
        frame = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(close), 100_000.0),
        }, index=intraday_index)
        with self.assertRaisesRegex(ValueError, "multiple bars"):
            analyze_trend_template(frame)

class VCPVolumeContractionTests(unittest.TestCase):
    def test_intermediate_volume_rebound_is_diagnostic_not_a_hard_gate(self):
        dates = pd.bdate_range(end="2026-12-11", periods=90)
        frame = pd.DataFrame(
            {
                "open": np.full(90, 50.0),
                "high": np.full(90, 51.0),
                "low": np.full(90, 49.0),
                "close": np.full(90, 50.0),
                "volume": np.full(90, 1_000_000.0),
            },
            index=dates,
        )
        contractions = [
            {"high_index": 5, "low_index": 10, "high_date": str(dates[5]),
             "low_date": str(dates[10]), "high_price": 60.0, "low_price": 48.0,
             "depth_pct": 20.0, "average_volume": 900_000.0, "volume": 4_500_000.0},
            {"high_index": 15, "low_index": 20, "high_date": str(dates[15]),
             "low_date": str(dates[20]), "high_price": 55.0, "low_price": 49.5,
             "depth_pct": 10.0, "average_volume": 700_000.0, "volume": 3_500_000.0},
            {"high_index": 25, "low_index": 30, "high_date": str(dates[25]),
             "low_date": str(dates[30]), "high_price": 53.0, "low_price": 50.35,
             "depth_pct": 5.0, "average_volume": 800_000.0, "volume": 4_000_000.0},
        ]
        with patch("minervini_v2.analysis.vcp._contraction_sequence", return_value=contractions):
            result = analyze_vcp(frame)
        self.assertTrue(result["conditions"]["contract"])
        self.assertTrue(result["conditions"]["dry"])
        self.assertFalse(result["volume_contraction"]["successive_average_volumes_decline"])
        self.assertTrue(result["volume_contraction"]["final_contraction_below_first"])

    def test_final_contraction_above_50_session_average_fails_dry_up(self):
        dates = pd.bdate_range(end="2026-12-11", periods=90)
        frame = pd.DataFrame(
            {
                "open": np.full(90, 50.0),
                "high": np.full(90, 51.0),
                "low": np.full(90, 49.0),
                "close": np.full(90, 50.0),
                "volume": np.full(90, 1_000_000.0),
            },
            index=dates,
        )
        contractions = [
            {"high_index": 5, "low_index": 10, "high_date": str(dates[5]),
             "low_date": str(dates[10]), "high_price": 60.0, "low_price": 48.0,
             "depth_pct": 20.0, "average_volume": 900_000.0, "volume": 4_500_000.0},
            {"high_index": 15, "low_index": 20, "high_date": str(dates[15]),
             "low_date": str(dates[20]), "high_price": 55.0, "low_price": 49.5,
             "depth_pct": 10.0, "average_volume": 700_000.0, "volume": 3_500_000.0},
            {"high_index": 25, "low_index": 30, "high_date": str(dates[25]),
             "low_date": str(dates[30]), "high_price": 53.0, "low_price": 50.35,
             "depth_pct": 5.0, "average_volume": 1_200_000.0, "volume": 6_000_000.0},
        ]
        with patch("minervini_v2.analysis.vcp._contraction_sequence", return_value=contractions):
            result = analyze_vcp(frame)
        self.assertTrue(result["conditions"]["contract"])
        self.assertFalse(result["conditions"]["dry"])


    def test_monotonically_declining_contraction_volume_passes_volume_test(self):
        dates = pd.bdate_range(end="2026-12-11", periods=90)
        frame = pd.DataFrame(
            {
                "open": np.full(90, 50.0),
                "high": np.full(90, 51.0),
                "low": np.full(90, 49.0),
                "close": np.full(90, 50.0),
                "volume": np.full(90, 1_000_000.0),
            },
            index=dates,
        )
        contractions = [
            {"high_index": 5, "low_index": 10, "high_date": str(dates[5]),
             "low_date": str(dates[10]), "high_price": 60.0, "low_price": 48.0,
             "depth_pct": 20.0, "average_volume": 900_000.0, "volume": 4_500_000.0},
            {"high_index": 15, "low_index": 20, "high_date": str(dates[15]),
             "low_date": str(dates[20]), "high_price": 55.0, "low_price": 49.5,
             "depth_pct": 10.0, "average_volume": 700_000.0, "volume": 3_500_000.0},
            {"high_index": 25, "low_index": 30, "high_date": str(dates[25]),
             "low_date": str(dates[30]), "high_price": 53.0, "low_price": 50.35,
             "depth_pct": 5.0, "average_volume": 600_000.0, "volume": 3_000_000.0},
        ]
        with patch("minervini_v2.analysis.vcp._contraction_sequence", return_value=contractions):
            result = analyze_vcp(frame)
        self.assertTrue(result["conditions"]["contract"])
        self.assertTrue(result["conditions"]["dry"])


    def test_vcp_breakout_requires_configured_volume_expansion_multiple(self):
        dates = pd.bdate_range(end="2026-12-11", periods=90)
        frame = pd.DataFrame(
            {
                "open": np.full(90, 50.0),
                "high": np.full(90, 51.0),
                "low": np.full(90, 49.0),
                "close": np.full(90, 50.0),
                "volume": np.full(90, 1_000_000.0),
            },
            index=dates,
        )
        frame.iloc[-1, frame.columns.get_loc("open")] = 51.0
        frame.iloc[-1, frame.columns.get_loc("high")] = 53.0
        frame.iloc[-1, frame.columns.get_loc("low")] = 50.0
        frame.iloc[-1, frame.columns.get_loc("close")] = 52.0
        frame.iloc[-1, frame.columns.get_loc("volume")] = 1_200_000.0
        contractions = [
            {"high_index": 5, "low_index": 10, "high_date": str(dates[5]),
             "low_date": str(dates[10]), "high_price": 60.0, "low_price": 48.0,
             "depth_pct": 20.0, "average_volume": 900_000.0, "volume": 4_500_000.0},
            {"high_index": 15, "low_index": 20, "high_date": str(dates[15]),
             "low_date": str(dates[20]), "high_price": 55.0, "low_price": 49.5,
             "depth_pct": 10.0, "average_volume": 700_000.0, "volume": 3_500_000.0},
            {"high_index": 25, "low_index": 30, "high_date": str(dates[25]),
             "low_date": str(dates[30]), "high_price": 53.0, "low_price": 50.35,
             "depth_pct": 5.0, "average_volume": 600_000.0, "volume": 3_000_000.0},
        ]
        with patch("minervini_v2.analysis.vcp._contraction_sequence", return_value=contractions):
            default_result = analyze_vcp(frame)
            lower_threshold_result = analyze_vcp(frame, breakout_volume_multiple=1.1)
        self.assertFalse(default_result["breakout"]["confirmed"])
        self.assertFalse(default_result["breakout"]["volume_expanding_vs_reference"])
        self.assertTrue(lower_threshold_result["breakout"]["confirmed"])



if __name__ == "__main__":
    unittest.main()
