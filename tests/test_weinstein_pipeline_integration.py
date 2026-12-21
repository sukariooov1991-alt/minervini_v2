import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from minervini_v2.analysis.pipeline import evaluate_stock


class WeinsteinPipelineIntegrationTests(unittest.TestCase):
    def test_weinstein_is_reported_when_minervini_trend_template_fails(self):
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
        trend_template = {
            "passed": False,
            "score": 3,
            "total_criteria": 7,
            "status": "TREND_TEMPLATE_FAILED",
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
            patch("minervini_v2.analysis.pipeline.check_trend_template", return_value=trend_template) as trend_template,
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value=weinstein),
            patch("minervini_v2.analysis.pipeline.analyze_institutional_accumulation", return_value={"qualification_role": "diagnostic_only"}),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={"is_vcp": False}) as vcp,
            patch(
                "minervini_v2.analysis.pipeline.detect_pullback",
                return_value=SimpleNamespace(
                    to_dict=lambda: {"pullback_active": False, "resume_signal": False}
                ),
            ) as pb,
            patch("minervini_v2.analysis.pipeline.check_market_regime", return_value={"market_favorable": None}),
        ):
            result = evaluate_stock("TEST", frame, index_df=None, market_session="CLOSED")

        self.assertEqual(result["stage"], "WEINSTEIN_NOT_STAGE2")
        self.assertEqual(result["weinstein"]["stage"], "STAGE_3")
        self.assertFalse(result["weinstein_gate_passed"])
        self.assertEqual(result["trend_template"]["status"], "SKIPPED_WEINSTEIN_GATE")
        self.assertEqual(result["fundamentals"]["status"], "NOT_REACHED")
        trend_template.assert_not_called()
        vcp.assert_not_called()
        pb.assert_not_called()
        self.assertEqual(result["vcp"]["pattern_state"], "NOT_REACHED")
        self.assertEqual(result["pullback"]["status"], "NOT_REACHED")
        self.assertTrue(result["diagnostic_only"])


    def test_live_regular_session_does_not_confirm_partial_daily_vcp_or_pullback(self):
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
        weinstein = {
            "stage": "STAGE_2",
            "available": True,
            "is_confirmed": True,
            "stage_results": {"STAGE_2": {"is_stage": True}},
        }
        trend_template = {"passed": True, "score": 7, "total_criteria": 7, "status": "PASSED"}
        pullback = SimpleNamespace(
            to_dict=lambda: {
                "pullback_active": True,
                "resume_candidate": True,
                "resume_signal": False,
            },
            resume_signal=False,
        )
        with (
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value=weinstein),
            patch("minervini_v2.analysis.pipeline.check_trend_template", return_value=trend_template),
            patch("minervini_v2.analysis.pipeline.analyze_institutional_accumulation", return_value={}),
            patch("minervini_v2.analysis.pipeline.evaluate_fundamentals", return_value={
                "available": True, "passed": True, "conditions": {}, "metrics": {}, "status": "PASSED"
            }),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={
                "is_vcp": False, "pattern_state": "VCP_WAITING_BREAKOUT", "breakout": {}
            }) as vcp,
            patch("minervini_v2.analysis.pipeline.detect_pullback", return_value=pullback) as pb,
            patch("minervini_v2.analysis.pipeline.check_market_regime", return_value={}),
            patch("minervini_v2.analysis.pipeline.fetch_yahoo_quarterly_fundamentals") as yahoo_fetch,
        ):
            result = evaluate_stock(
                "TEST",
                frame,
                index_df=None,
                market_session="REGULAR",
                allow_completed_signal_confirmation=False,
                quarterly_fundamentals=pd.DataFrame({"period": [pd.Timestamp("2025-03-31")]}),
            )

        self.assertEqual(result["stage"], "WAITING")
        vcp.assert_called_once()
        pb.assert_called_once()
        self.assertFalse(vcp.call_args.kwargs["allow_breakout"])
        self.assertFalse(pb.call_args.kwargs["allow_resume"])
        yahoo_fetch.assert_not_called()

    def test_stale_cached_daily_bars_cannot_confirm_new_vcp_or_pullback_signals(self):
        dates = pd.bdate_range("2025-01-01", periods=260)
        close = np.linspace(40.0, 55.0, len(dates))
        frame = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(dates), 500_000.0),
        }, index=dates)
        frame.attrs["data_stale"] = True
        frame.attrs["stale_sessions"] = 1
        weinstein = {
            "stage": "STAGE_2", "available": True, "is_confirmed": True,
            "stage_results": {"STAGE_2": {"is_stage": True}},
        }
        trend = {"passed": True, "score": 7, "total_criteria": 7, "status": "PASSED"}
        pullback = SimpleNamespace(
            to_dict=lambda: {"pullback_active": True, "resume_candidate": True, "resume_signal": False},
            resume_signal=False,
        )
        with (
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value=weinstein),
            patch("minervini_v2.analysis.pipeline.check_trend_template", return_value=trend),
            patch("minervini_v2.analysis.pipeline.analyze_institutional_accumulation", return_value={}),
            patch("minervini_v2.analysis.pipeline.evaluate_fundamentals", return_value={
                "available": True, "passed": True, "conditions": {}, "metrics": {}, "status": "PASSED"
            }),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={
                "is_vcp": False, "pattern_state": "VCP_WAITING_BREAKOUT", "breakout": {}
            }) as vcp,
            patch("minervini_v2.analysis.pipeline.detect_pullback", return_value=pullback) as pb,
            patch("minervini_v2.analysis.pipeline.check_market_regime", return_value={}),
        ):
            result = evaluate_stock(
                "TEST", frame, index_df=None, market_session="CLOSED",
                allow_completed_signal_confirmation=True,
                quarterly_fundamentals=pd.DataFrame({"period": [pd.Timestamp("2025-03-31")]}),
            )
        self.assertEqual(result["stage"], "WAITING")
        self.assertTrue(result["daily_signal_confirmation_blocked"])
        self.assertFalse(vcp.call_args.kwargs["allow_breakout"])
        self.assertFalse(pb.call_args.kwargs["allow_resume"])

    def test_unknown_market_session_does_not_confirm_daily_setup_signals(self):
        dates = pd.bdate_range("2025-01-01", periods=260)
        close = np.linspace(40.0, 55.0, len(dates))
        frame = pd.DataFrame({
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(len(dates), 500_000.0),
        }, index=dates)
        weinstein = {
            "stage": "STAGE_2", "available": True, "is_confirmed": True,
            "stage_results": {"STAGE_2": {"is_stage": True}},
        }
        trend = {"passed": True, "score": 7, "total_criteria": 7, "status": "PASSED"}
        pullback = SimpleNamespace(
            to_dict=lambda: {"pullback_active": False, "resume_signal": False},
            resume_signal=False,
        )
        with (
            patch("minervini_v2.analysis.pipeline.analyze_weinstein_stages", return_value=weinstein),
            patch("minervini_v2.analysis.pipeline.check_trend_template", return_value=trend),
            patch("minervini_v2.analysis.pipeline.analyze_institutional_accumulation", return_value={}),
            patch("minervini_v2.analysis.pipeline.evaluate_fundamentals", return_value={
                "available": True, "passed": True, "conditions": {}, "metrics": {}, "status": "PASSED"
            }),
            patch("minervini_v2.analysis.pipeline.analyze_vcp", return_value={
                "is_vcp": False, "pattern_state": "VCP_WAITING_BREAKOUT", "breakout": {}
            }) as vcp,
            patch("minervini_v2.analysis.pipeline.detect_pullback", return_value=pullback) as pb,
            patch("minervini_v2.analysis.pipeline.check_market_regime", return_value={}),
        ):
            result = evaluate_stock(
                "TEST", frame, index_df=None,
                quarterly_fundamentals=pd.DataFrame({"period": [pd.Timestamp("2025-03-31")]}),
            )
        self.assertEqual(result["stage"], "WAITING")
        self.assertFalse(vcp.call_args.kwargs["allow_breakout"])
        self.assertFalse(pb.call_args.kwargs["allow_resume"])

if __name__ == "__main__":
    unittest.main()
