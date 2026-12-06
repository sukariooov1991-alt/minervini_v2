import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock
from minervini_v2.scanner import MinerviniScanner


class DiagnosticVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "open": [99.5] * 80,
                "high": [100.5] * 80,
                "low": [99.0] * 80,
                "close": [100.0] * 80,
                "volume": [1000.0] * 80,
            },
            index=pd.date_range("2026-01-01", periods=80, freq="B"),
        )

    def test_setup_detectors_run_even_when_trend_template_fails(self):
        pullback = SimpleNamespace(
            pullback_active=False,
            resume_signal=False,
            resume_reason="No pullback signal",
            to_dict=lambda: {
                "pullback_active": False,
                "resume_signal": False,
                "resume_reason": "No pullback signal",
            },
        )
        with (
            patch(
                "minervini_v2.analysis.pipeline.check_market_regime",
                return_value={"regime": "UNKNOWN", "market_favorable": False},
            ),
            patch(
                "minervini_v2.analysis.pipeline.find_prior_stage1_base",
                return_value={"passed": False, "status": "INSUFFICIENT_DATA", "reason": "Need more bars"},
            ),
            patch(
                "minervini_v2.analysis.pipeline.check_trend_template",
                return_value={"passed": False, "score": 3, "total_criteria": 7},
            ),
            patch(
                "minervini_v2.analysis.pipeline.analyze_vcp",
                return_value={"is_vcp": False, "pattern_state": "NO_VCP_DETECTED", "reason": "No contraction"},
            ) as vcp_detector,
            patch(
                "minervini_v2.analysis.pipeline.detect_pullback",
                return_value=pullback,
            ) as pullback_detector,
        ):
            result = evaluate_stock("TEST", self.frame, None)

        self.assertEqual(result["stage"], "TREND_TEMPLATE_FAILED")
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(result["vcp"]["pattern_state"], "NO_VCP_DETECTED")
        self.assertEqual(result["pullback"]["resume_reason"], "No pullback signal")
        vcp_detector.assert_called_once()
        pullback_detector.assert_called_once()

    def test_failed_strategy_gates_still_produce_a_visible_card(self):
        scanner = MinerviniScanner()
        try:
            scanner.results["TEST"] = {
                "symbol": "TEST",
                "stage": "TREND_TEMPLATE_FAILED",
                "diagnostic_only": True,
                "reason": "Trend Template score 3/7",
                "stage1": {"passed": False, "status": "INSUFFICIENT_DATA", "reason": "Need more bars"},
                "trend_template": {"passed": False, "score": 3, "total_criteria": 7, "score_text": "3/7"},
                "vcp": {"is_vcp": False, "pattern_state": "NO_VCP_DETECTED", "reason": "No contraction"},
                "pullback": {"pullback_active": False, "resume_signal": False, "resume_reason": "No pullback signal"},
                "market_filter": {"regime": "UNKNOWN", "market_favorable": False},
            }
            card = scanner.build_card_for_symbol("TEST")
            self.assertIsNotNone(card)
            self.assertTrue(card["diagnostic_only"])
            self.assertEqual(card["status_label"], "تشخيص فقط — غير مؤهل")
            self.assertFalse(card["confirmed"])
        finally:
            scanner.close()

    def test_diagnostic_card_keeps_last_completed_daily_close_and_volume(self):
        scanner = MinerviniScanner()
        try:
            scanner.results["TEST"] = {
                "symbol": "TEST",
                "stage": "TREND_TEMPLATE_FAILED",
                "diagnostic_only": True,
                "reason": "Trend Template score 3/7",
                "stage1": {"passed": False, "status": "INSUFFICIENT_DATA", "reason": "Need more bars"},
                "trend_template": {"passed": False, "score": 3, "total_criteria": 7, "score_text": "3/7"},
                "vcp": {"is_vcp": False, "pattern_state": "NO_VCP_DETECTED", "reason": "No contraction"},
                "pullback": {"pullback_active": False, "resume_signal": False, "resume_reason": "No pullback signal"},
                "market_filter": {"regime": "UNKNOWN", "market_favorable": False},
            }
            scanner._stock_data["TEST"] = self.frame
            card = scanner.build_card_for_symbol("TEST")
            self.assertEqual(card["reference_price"], 100.0)
            self.assertEqual(card["reference_volume"], 1000.0)
            self.assertEqual(card["price"], 100.0)
            self.assertEqual(card["volume"], 1000.0)
            self.assertTrue(card["reference_date"])
        finally:
            scanner.close()

    def test_data_error_also_produces_an_explicit_card(self):
        scanner = MinerviniScanner()
        try:
            scanner.results["BAD"] = {
                "symbol": "BAD",
                "stage": "DATA_ERROR",
                "reason": "Yahoo provider unavailable",
            }
            card = scanner.build_card_for_symbol("BAD")
            self.assertIsNotNone(card)
            self.assertEqual(card["status_label"], "خطأ في البيانات")
            self.assertIn("Yahoo provider unavailable", card["ready_subtitle"])
        finally:
            scanner.close()


if __name__ == "__main__":
    unittest.main()
