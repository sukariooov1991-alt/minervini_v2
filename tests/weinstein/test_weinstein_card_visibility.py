import unittest

import numpy as np
import pandas as pd

from minervini_v2.scanner import MinerviniScanner


def _daily_frame():
    dates = pd.bdate_range("2025-01-01", periods=260)
    close = np.linspace(40.0, 55.0, len(dates))
    return pd.DataFrame({
        "open": close * 0.999,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": np.full(len(dates), 100_000.0),
    }, index=dates)


class StrategyCardVisibilityTests(unittest.TestCase):
    def test_minervini_card_remains_visible_when_setup_filters_fail(self):
        scanner = MinerviniScanner()
        try:
            scanner._stock_data["TEST"] = _daily_frame()
            scanner.results["TEST"] = {
                "symbol": "TEST",
                "strategy": "MINERVINI",
                "stage": "TREND_TEMPLATE_FAILED",
                "trend_template": {
                    "passed": False, "score": 4, "total_criteria": 7,
                    "status": "FAILED", "conditions": {}, "metrics": {},
                },
                "fundamentals": {
                    "available": False, "passed": False, "status": "NOT_REACHED",
                    "conditions": {}, "metrics": {},
                },
                "vcp": {"is_vcp": False, "pattern_state": "NOT_REACHED", "evaluated": False},
                "pullback": {
                    "pullback_active": False, "resume_signal": False,
                    "status": "NOT_REACHED", "evaluated": False,
                },
                "weinstein": None,
                "market_filter": {"regime": "SIDEWAYS", "market_favorable": None},
                "setup_path": None,
                "latest_alert": {},
            }
            scanner._record_card_order("TEST")
            card = scanner.build_card_for_symbol("TEST")
            self.assertIsNotNone(card)
            self.assertEqual(card["strategy"], "MINERVINI")
            self.assertFalse(card["trend_template_ok"])
            self.assertFalse(card["vcp_ok"])
            self.assertFalse(card["pullback_ok"])
            self.assertEqual(card["market_filter"]["regime"], "SIDEWAYS")
        finally:
            scanner.close()

    def test_weinstein_stage4_card_remains_visible_without_minervini_sections(self):
        scanner = MinerviniScanner()
        try:
            scanner.strategy = "WEINSTEIN"
            scanner._stock_data["TEST"] = _daily_frame()
            scanner.results["TEST"] = {
                "symbol": "TEST",
                "strategy": "WEINSTEIN",
                "stage": "WEINSTEIN_STAGE_4",
                "weinstein": {
                    "stage": "STAGE_4",
                    "label": "Stage 4 — الاتجاه الهابط",
                    "available": True,
                    "is_confirmed": True,
                    "classification_status": "CONFIRMED",
                    "qualification_role": "strategy_diagnosis",
                    "stage_results": {"STAGE_4": {"available": True, "is_stage": True}},
                },
                "trend_template": None,
                "fundamentals": None,
                "vcp": {"is_vcp": False, "pattern_state": "NOT_REACHED", "evaluated": False},
                "pullback": {"status": "NOT_REACHED", "pullback_active": False, "resume_signal": False, "evaluated": False},
                "market_filter": {"regime": "BEARISH", "market_favorable": False},
                "setup_path": None,
                "latest_alert": {},
            }
            scanner._record_card_order("TEST")
            card = scanner.build_card_for_symbol("TEST")
            self.assertIsNotNone(card)
            self.assertEqual(card["strategy"], "WEINSTEIN")
            self.assertEqual(card["weinstein_stage"], "STAGE_4")
            self.assertTrue(card["weinstein_confirmed"])
            self.assertFalse(card["trend_template_evaluated"])
            self.assertEqual(card["trend_template_label"], "لم يتم التشغيل")
            self.assertFalse(card["fundamentals_evaluated"])
            self.assertFalse(card["vcp_evaluated"])
            self.assertFalse(card["pullback_evaluated"])
            self.assertEqual(card["market_filter"]["regime"], "BEARISH")
        finally:
            scanner.close()


if __name__ == "__main__":
    unittest.main()
