import unittest

import numpy as np
import pandas as pd

from minervini_v2.scanner import MinerviniScanner


class WeinsteinCardVisibilityTests(unittest.TestCase):
    def test_unavailable_or_failed_filters_do_not_hide_stock_card(self):
        dates = pd.bdate_range("2025-01-01", periods=30)
        close = np.linspace(20.0, 18.0, len(dates))
        scanner = MinerviniScanner()
        scanner._stock_data["TEST"] = pd.DataFrame(
            {"close": close, "volume": np.full(len(dates), 100_000.0)},
            index=dates,
        )
        scanner.results["TEST"] = {
            "symbol": "TEST",
            "stage": "STAGE2_FAILED",
            "stage1": {"passed": False, "status": "STAGE1_NOT_QUALIFIED"},
            "stage2": {
                "passed": False, "score": 2, "total_criteria": 7,
                "status": "STAGE2_FAILED", "criteria": {}, "metrics": {},
            },
            "weinstein": {
                "stage": "UNAVAILABLE", "label": "بيانات أسبوعية غير كافية",
                "available": False, "is_confirmed": False,
                "qualification_role": "qualification_gate", "stage_results": {},
            },
            "vcp": {"is_vcp": False, "pattern_state": "NO_VCP_DETECTED", "conditions": {}},
            "pullback": {"pullback_active": False, "resume_signal": False},
            "market_filter": {"market_favorable": None},
            "setup_path": None,
            "latest_alert": {},
        }
        scanner._record_card_order("TEST")
        try:
            card = scanner.build_card_for_symbol("TEST")
            self.assertIsNotNone(card)
            self.assertEqual(card["symbol"], "TEST")
            self.assertFalse(card["weinstein_evaluated"])
            self.assertEqual(card["weinstein_stage"], "UNAVAILABLE")
        finally:
            scanner.close()


if __name__ == "__main__":
    unittest.main()
