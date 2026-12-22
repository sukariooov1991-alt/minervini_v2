import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock
from minervini_v2.analysis.minervini.fundamentals import evaluate_eps_growth
from minervini_v2.scanner import MinerviniScanner


def _daily_frame():
    dates = pd.bdate_range("2025-01-01", periods=260)
    close = np.linspace(40.0, 80.0, len(dates))
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(dates), 500_000.0),
        },
        index=dates,
    )


class IndependentStrategyPipelineTests(unittest.TestCase):
    def test_minervini_does_not_run_or_depend_on_Weinstein(self):
        frame = _daily_frame()
        market = {"regime": "BULLISH", "market_favorable": True}
        trend = {"passed": True, "score": 7, "total_criteria": 7, "status": "PASSED"}
        fundamentals = {"available": True, "passed": True, "conditions": {"eps": True}, "metrics": {}, "total_criteria": 1}
        pullback = SimpleNamespace(
            to_dict=lambda: {"pullback_active": False, "resume_signal": False, "evaluated": True},
            resume_signal=False,
        )
        with (
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", side_effect=AssertionError("Weinstein must not run")),
            patch("minervini_v2.analysis.pipeline.check_trend_template", return_value=trend),
            patch("minervini_v2.analysis.pipeline.evaluate_eps_growth", return_value=fundamentals) as eps,
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={"is_vcp": False, "pattern_state": "VCP_WAITING_BREAKOUT", "evaluated": True}),
            patch("minervini_v2.analysis.pipeline.detect_pullback", return_value=pullback),
        ):
            result = evaluate_stock(
                "TEST", frame, index_df=None, strategy="MINERVINI",
                quarterly_fundamentals=pd.DataFrame(),
                market_context_override=market,
            )

        self.assertEqual(result["strategy"], "MINERVINI")
        self.assertIsNone(result["weinstein"])
        self.assertTrue(result["trend_template"]["passed"])
        self.assertEqual(result["market_filter"], market)
        eps.assert_called_once()
        self.assertEqual(result["fundamentals"]["total_criteria"], 1)
        self.assertEqual(list(result["fundamentals"]["conditions"]), ["eps"])

    def test_weinstein_does_not_run_minervini_filters(self):
        frame = _daily_frame()
        market = {"regime": "SIDEWAYS", "market_favorable": None}
        diagnosis = {
            "stage": "STAGE_3",
            "label": "Stage 3 — topping",
            "available": True,
            "is_confirmed": True,
            "classification_status": "CONFIRMED",
            "stage_results": {"STAGE_3": {"is_stage": True, "score": 80}},
            "reason": "Topping structure confirmed",
        }
        with (
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value=diagnosis),
            patch("minervini_v2.analysis.pipeline.check_trend_template", side_effect=AssertionError("Trend Template must not run")),
            patch("minervini_v2.analysis.pipeline.evaluate_eps_growth", side_effect=AssertionError("EPS must not run")),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", side_effect=AssertionError("VCP must not run")),
            patch("minervini_v2.analysis.pipeline.detect_pullback", side_effect=AssertionError("Pullback must not run")),
        ):
            result = evaluate_stock(
                "TEST", frame, index_df=None, strategy="WEINSTEIN",
                market_context_override=market,
            )

        self.assertEqual(result["strategy"], "WEINSTEIN")
        self.assertEqual(result["stage"], "WEINSTEIN_STAGE_3")
        self.assertEqual(result["weinstein"], diagnosis)
        self.assertIsNone(result["trend_template"])
        self.assertNotIn("fundamentals", result)
        self.assertEqual(result["market_filter"], market)

    def test_switching_strategy_rebuilds_monitors_and_clears_previous_snapshots(self):
        scanner = MinerviniScanner()
        old_monitor, new_monitor = object(), object()
        try:
            scanner._stock_data["TEST"] = _daily_frame()
            scanner.results["TEST"] = {"strategy": "MINERVINI", "stage": "WAITING"}
            scanner._saved_cards["TEST"] = {"strategy": "MINERVINI", "symbol": "TEST"}
            scanner._dismissed_symbols.add("TEST")
            scanner.live_monitors["TEST"] = old_monitor
            scanner.longbridge.register_monitor("TEST", old_monitor)
            scanner.longbridge._subscribed_symbols.add(scanner.longbridge.normalize_symbol("TEST"))

            def evaluate(symbol, frame):
                scanner.results[symbol] = {
                    "symbol": symbol, "strategy": "WEINSTEIN", "stage": "WEINSTEIN_STAGE_3"
                }

            with (
                patch.object(scanner, "_evaluate_loaded_symbol", side_effect=evaluate) as evaluate_mock,
                patch("minervini_v2.scanner._WaitingCandidateMonitor", return_value=new_monitor),
                patch.object(scanner.longbridge, "subscribe_many", return_value=[]),
                patch.object(scanner, "to_ui_cards", return_value=[]),
            ):
                scanner.set_strategy("WEINSTEIN")

            self.assertEqual(scanner.strategy, "WEINSTEIN")
            self.assertEqual(scanner._saved_cards, {})
            self.assertEqual(scanner._dismissed_symbols, set())
            evaluate_mock.assert_called_once_with("TEST", scanner._stock_data["TEST"])
            self.assertIs(scanner.live_monitors["TEST"], new_monitor)
            self.assertIs(scanner.longbridge.get_monitor("TEST"), new_monitor)
            self.assertEqual(scanner.results["TEST"]["strategy"], "WEINSTEIN")
            self.assertNotIn("weinstein_gate_passed", scanner.results["TEST"])
            self.assertTrue(scanner.results["TEST"]["live_monitor_subscribed"])
        finally:
            scanner.close()

    def test_strategy_switch_without_history_never_keeps_previous_strategy_result(self):
        scanner = MinerviniScanner()
        try:
            scanner.results["TEST"] = {
                "symbol": "TEST", "strategy": "MINERVINI",
                "stage": "READY_FOR_LIVE_MONITORING", "setup_path": "VCP_PATH",
            }
            scanner._card_order.append("TEST")
            with (
                patch.object(scanner.longbridge, "subscribe_many", return_value=[]),
                patch.object(scanner, "to_ui_cards", return_value=[]),
            ):
                scanner.set_strategy("WEINSTEIN")
            result = scanner.results["TEST"]
            self.assertEqual(result["strategy"], "WEINSTEIN")
            self.assertEqual(result["stage"], "DATA_ERROR")
            self.assertIsNone(result["setup_path"])
            self.assertIsNone(result["weinstein"])
            self.assertNotIn("weinstein_gate_passed", result)
            self.assertEqual(type(scanner.live_monitors["TEST"]).__name__, "_QuoteOnlyMonitor")
        finally:
            scanner.close()

    def test_live_callbacks_from_previous_strategy_cannot_overwrite_current_card(self):
        scanner = MinerviniScanner()
        try:
            scanner.strategy = "WEINSTEIN"
            scanner.results["TEST"] = {
                "symbol": "TEST", "strategy": "WEINSTEIN", "stage": "WEINSTEIN_STAGE_3"
            }
            scanner._handle_live_alert("TEST", {
                "strategy": "MINERVINI", "stage": "READY_FOR_LIVE_MONITORING",
                "setup_path": "VCP_PATH",
            })
            scanner._handle_live_alert("TEST", SimpleNamespace(to_dict=lambda: {"last_price": 99.0}))
            self.assertEqual(scanner.results["TEST"]["stage"], "WEINSTEIN_STAGE_3")
            self.assertNotIn("setup_path", scanner.results["TEST"])
            self.assertNotIn("latest_alert", scanner.results["TEST"])
        finally:
            scanner.close()


class FundamentalsQualificationTests(unittest.TestCase):
    # Revenue support and annual EPS are both part of this qualification path.
    def test_eps_growth_requires_revenue_support_and_annual_eps_growth(self):
        periods = pd.to_datetime([
            "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"
        ])
        frame = pd.DataFrame({
            "period": periods,
            "reported_at": periods + pd.Timedelta(days=30),
            "eps": [1.0, 1.1, 1.0, 1.2, 1.5],
            "revenue": [100.0, 110.0, 108.0, 115.0, 130.0],
        })
        frame.attrs["annual_data"] = pd.DataFrame({
            "period": pd.to_datetime(["2023-12-31", "2024-12-31"]),
            "eps": [2.0, 3.0],
            "revenue": [400.0, 450.0],
        })
        result = evaluate_eps_growth(frame, as_of_date="2025-05-15")
        self.assertTrue(result["passed"])
        self.assertTrue(result["conditions"]["quarterly_revenue_yoy_growth_supports_eps"])
        self.assertTrue(result["conditions"]["annual_eps_growth_positive"])


if __name__ == "__main__":
    unittest.main()
