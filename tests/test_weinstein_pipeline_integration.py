import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock


class WeinsteinPipelineIntegrationTests(unittest.TestCase):
    def test_weinstein_is_reported_when_minervini_stage2_fails(self):
        dates = pd.bdate_range("2025-01-01", periods=260)
        close = np.linspace(40.0, 55.0, len(dates))
        frame = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": np.full(len(dates), 500_000.0),
            },
            index=dates,
        )
        stage2 = {
            "passed": False,
            "score": 3,
            "total_criteria": 7,
            "status": "STAGE2_FAILED",
            "criteria": {},
        }
        weinstein = {
            "stage": "STAGE_3",
            "label": "Stage 3 — التوزيع",
            "available": True,
            "is_confirmed": True,
            "qualification_role": "diagnostic_only",
            "stage_results": {"STAGE_3": {"is_stage": True, "score": 70}},
        }
        with (
            patch("minervini_v2.analysis.pipeline.evaluate_stage1_accumulation", return_value={"available": True}),
            patch("minervini_v2.analysis.pipeline.check_stage2", return_value=stage2) as trend_template,
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value=weinstein),
            patch("minervini_v2.analysis.pipeline.analyze_institutional_accumulation", return_value={"qualification_role": "diagnostic_only"}),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={"is_vcp": False}),
            patch(
                "minervini_v2.analysis.pipeline.detect_pullback",
                return_value=SimpleNamespace(
                    to_dict=lambda: {"pullback_active": False, "resume_signal": False}
                ),
            ),
            patch("minervini_v2.analysis.pipeline.check_market_regime", return_value={"market_favorable": None}),
        ):
            result = evaluate_stock("TEST", frame, index_df=None, market_session="CLOSED")

        self.assertEqual(result["stage"], "WEINSTEIN_NOT_STAGE2")
        self.assertEqual(result["weinstein"]["stage"], "STAGE_3")
        self.assertFalse(result["weinstein_gate_passed"])
        self.assertEqual(result["stage2"]["status"], "SKIPPED_WEINSTEIN_GATE")
        self.assertEqual(result["fundamentals"]["status"], "NOT_REACHED")
        trend_template.assert_not_called()
        self.assertTrue(result["diagnostic_only"])


if __name__ == "__main__":
    unittest.main()
