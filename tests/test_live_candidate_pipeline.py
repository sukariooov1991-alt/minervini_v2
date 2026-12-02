import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock


class LiveCandidatePipelineTests(unittest.TestCase):
    def test_waiting_candidate_emits_live_quote_and_recalculated_entry_model(self):
        from minervini_v2.scanner import _WaitingCandidateMonitor

        class FakeLongbridge:
            def register_monitor(self, *args):
                pass

            def unregister_monitor(self, *args):
                pass

            def unsubscribe(self, *args):
                pass

        class FakeScanner:
            def __init__(self):
                self.results = {
                    "TEST": {"trend_template": {"passed": True, "score": 7}}
                }
                self.index_df = pd.DataFrame()
                self.breadth_pct = None
                self.market_status = {"market_favorable": True}
                self.live_monitors = {}
                self.longbridge = FakeLongbridge()
                self._stock_data = {}

        historical = pd.DataFrame(
            {
                "open": [99.0] * 60,
                "high": [101.0] * 60,
                "low": [98.0] * 60,
                "close": [100.0] * 60,
                "volume": [10000] * 60,
            },
            index=pd.date_range("2026-09-01", periods=60, freq="B"),
        )
        scanner = FakeScanner()
        monitor = _WaitingCandidateMonitor(scanner, "TEST", historical)
        live_alert = {
            "last_price": 102.5,
            "last_volume": 125000,
            "stop_loss": 95.0,
            "entry_zone_low": 101.0,
            "entry_zone_high": 106.0,
            "target": 115.0,
        }

        with (
            patch(
                "minervini_v2.scanner.evaluate_stock",
                return_value={
                    "symbol": "TEST",
                    "stage": "WAITING",
                    "setup_path": None,
                    "trend_template": {"passed": True, "score": 7},
                    "vcp": {},
                    "pullback": {},
                },
            ),
            patch(
                "minervini_v2.scanner.calculate_entry_alert",
                return_value=SimpleNamespace(to_dict=lambda: live_alert),
            ) as calculate_alert,
        ):
            result = monitor.update_live(
                timestamp=pd.Timestamp("2026-12-01T15:00:00Z"),
                price=102.5,
                high=103.0,
                low=99.0,
                volume=125000,
                open_price=100.0,
            )

        calculate_alert.assert_called_once()
        self.assertEqual(result["latest_alert"]["last_price"], 102.5)
        self.assertEqual(result["latest_alert"]["last_volume"], 125000)
        self.assertEqual(scanner.results["TEST"]["latest_alert"], live_alert)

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


    def test_pullback_confirmation_is_ready_even_when_market_is_cautious(self):
        frame = pd.DataFrame(
            {
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [1000.0],
            }
        )
        pullback_result = SimpleNamespace(
            to_dict=lambda: {"pullback_active": True}
        )
        market = {
            "market_favorable": False,
            "regime": "UPTREND_UNDER_PRESSURE",
        }
        with (
            patch(
                "minervini_v2.analysis.pipeline.check_market_regime",
                return_value=market,
            ),
            patch(
                "minervini_v2.analysis.pipeline.check_trend_template",
                return_value={"passed": True, "score": 7},
            ),
            patch(
                "minervini_v2.analysis.pipeline.analyze_vcp",
                return_value={"pattern_state": "NO_VCP_DETECTED"},
            ),
            patch(
                "minervini_v2.analysis.pipeline.vcp_path_passed",
                return_value=False,
            ),
            patch(
                "minervini_v2.analysis.pipeline.detect_pullback",
                return_value=pullback_result,
            ),
            patch(
                "minervini_v2.analysis.pipeline.pullback_path_passed",
                return_value=True,
            ),
        ):
            result = evaluate_stock(
                symbol="TEST",
                stock_df=frame,
                index_df=frame,
            )

        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertEqual(result["setup_path"], "PULLBACK_PATH")
        self.assertFalse(result["market_filter"]["market_favorable"])
        self.assertIn("cautious", result["reason"])


if __name__ == "__main__":
    unittest.main()
