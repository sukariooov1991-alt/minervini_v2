import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock


class LiveCandidatePipelineTests(unittest.TestCase):
    def test_initial_trend_template_pass_is_preserved_during_live_recheck(self):
        initial_trend = {
            "status": "PASSED",
            "passed": True,
            "score": 7,
            "total_criteria": 7,
            "score_text": "7/7",
        }
        frame = pd.DataFrame(
            {
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [99.5],
                "volume": [1000],
            }
        )
        pullback_result = SimpleNamespace(
            to_dict=lambda: {"pullback_active": False}
        )
        with (
            patch(
                "minervini_v2.analysis.pipeline.check_market_regime",
                return_value={"market_favorable": True},
            ),
            patch(
                "minervini_v2.analysis.pipeline.check_trend_template"
            ) as trend_check,
            patch(
                "minervini_v2.analysis.pipeline.analyze_vcp",
                return_value={"pattern_state": "VCP_READY"},
            ),
            patch(
                "minervini_v2.analysis.pipeline.vcp_path_passed",
                return_value=True,
            ),
            patch(
                "minervini_v2.analysis.pipeline.detect_pullback",
                return_value=pullback_result,
            ),
            patch(
                "minervini_v2.analysis.pipeline.pullback_path_passed",
                return_value=False,
            ),
        ):
            result = evaluate_stock(
                symbol="TEST",
                stock_df=frame,
                index_df=frame,
                trend_template_override=initial_trend,
            )

        trend_check.assert_not_called()
        self.assertEqual(result["trend_template"]["score"], 7)
        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertEqual(result["setup_path"], "VCP_PATH")


if __name__ == "__main__":
    unittest.main()
