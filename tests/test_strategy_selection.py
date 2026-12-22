import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock
from minervini_v2.analysis.fundamentals import evaluate_fundamentals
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

    def test_switching_strategy_clears_previous_strategy_snapshots(self):
        scanner = MinerviniScanner()
        try:
            scanner._stock_data["TEST"] = _daily_frame()
            scanner.results["TEST"] = {"strategy": "MINERVINI", "stage": "WAITING"}
            scanner._saved_cards["TEST"] = {"strategy": "MINERVINI", "symbol": "TEST"}
            with patch.object(scanner, "_evaluate_loaded_symbol") as evaluate:
                scanner.set_strategy("WEINSTEIN")
            self.assertEqual(scanner.strategy, "WEINSTEIN")
            self.assertEqual(scanner._saved_cards, {})
            evaluate.assert_called_once_with("TEST", scanner._stock_data["TEST"])
        finally:
            scanner.close()


class EpsOnlyQualificationTests(unittest.TestCase):
    def test_eps_can_pass_without_revenue_growth_gate(self):
        periods = pd.to_datetime([
            "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"
        ])
        frame = pd.DataFrame({
            "period": periods,
            "reported_at": periods + pd.Timedelta(days=30),
            "eps": [1.0, 1.1, 1.0, 1.2, 1.5],
            "revenue": [100.0, 95.0, 90.0, 85.0, 80.0],
        })
        result = evaluate_fundamentals(
            frame, as_of_date="2025-05-15", require_sales_growth=False
        )
        self.assertTrue(result["passed"])
        self.assertEqual(
            list(result["conditions"]),
            ["quarterly_eps_yoy_growth_meets_threshold"],
        )
        self.assertLess(result["metrics"]["sales_yoy_growth_pct"], 0)


if __name__ == "__main__":
    unittest.main()
