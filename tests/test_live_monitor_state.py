import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.scanner import _WaitingCandidateMonitor, _restore_confirmed_setup_for_monitoring


class ConfirmedSetupPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.confirmed = {
            "setup_path": "PULLBACK_PATH",
            "setup_candidates": [{"path": "PULLBACK_PATH"}],
            "entry_preview": {"pivot_price": 50.0, "stop_loss": 47.0},
            "fundamentals": {"available": True, "passed": True},
        }

    def test_confirmed_setup_survives_regular_session_waiting_recheck(self):
        result = {"stage": "WAITING"}
        self.assertTrue(
            _restore_confirmed_setup_for_monitoring(result, self.confirmed, "REGULAR")
        )
        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertEqual(result["setup_path"], "PULLBACK_PATH")
        self.assertEqual(result["entry_preview"]["pivot_price"], 50.0)

    def test_confirmed_fundamentals_survive_temporary_provider_unavailability(self):
        result = {"stage": "FUNDAMENTALS_UNAVAILABLE"}
        self.assertTrue(
            _restore_confirmed_setup_for_monitoring(result, self.confirmed, "REGULAR")
        )
        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertTrue(result["fundamentals_gate_passed"])

    def test_weinstein_monitor_does_not_run_minervini_trend_template(self):
        scanner = SimpleNamespace(
            strategy="WEINSTEIN",
            results={
                "TEST": {
                    "strategy": "WEINSTEIN",
                    "stage": "WEINSTEIN_STAGE_3",
                    "trend_template": None,
                }
            }
        )
        frame = pd.DataFrame(
            {
                "open": [10.0, 10.1],
                "high": [10.5, 10.6],
                "low": [9.8, 9.9],
                "close": [10.2, 10.4],
                "volume": [1000.0, 1100.0],
            },
            index=pd.bdate_range("2026-01-02", periods=2),
        )
        with (
            patch("minervini_v2.scanner.get_cached_yahoo_quarterly_fundamentals", return_value=None),
            patch("minervini_v2.scanner.check_trend_template") as trend_check,
        ):
            monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)

        trend_check.assert_not_called()
        self.assertEqual(monitor.trend_template["status"], "NOT_APPLICABLE_WEINSTEIN_STRATEGY")

    def test_daily_refresh_does_not_erase_confirmed_setup_on_temporary_fundamentals_outage(self):
        monitor = object.__new__(_WaitingCandidateMonitor)
        monitor.symbol = "TEST"
        monitor.base_df = pd.DataFrame(
            {"open": [10.0, 10.0], "high": [11.0, 11.0], "low": [9.0, 9.0],
             "close": [10.0, 10.0], "volume": [100.0, 100.0]},
            index=pd.bdate_range("2026-01-02", periods=2),
        )
        monitor.scanner = SimpleNamespace(index_df=pd.DataFrame(), breadth_pct=None, market_status={}, strategy="MINERVINI")
        monitor.strategy = "MINERVINI"
        monitor.quarterly_fundamentals = None
        monitor.confirmed_setup = dict(self.confirmed)
        with patch(
            "minervini_v2.scanner.evaluate_stock",
            return_value={
                "stage": "FUNDAMENTALS_UNAVAILABLE",
                "weinstein_gate_passed": True,
                "trend_template": {"passed": True, "score": 7},
            },
        ):
            monitor._refresh_daily_qualification()
        self.assertEqual(monitor.confirmed_setup["setup_path"], "PULLBACK_PATH")
        self.assertEqual(monitor.confirmed_setup["entry_preview"]["pivot_price"], 50.0)

    def test_daily_refresh_preserves_confirmed_setup_when_upstream_gates_still_pass(self):
        monitor = object.__new__(_WaitingCandidateMonitor)
        monitor.symbol = "TEST"
        monitor.base_df = pd.DataFrame(
            {"open": [10.0, 10.0], "high": [11.0, 11.0], "low": [9.0, 9.0],
             "close": [10.0, 10.0], "volume": [100.0, 100.0]},
            index=pd.bdate_range("2026-01-02", periods=2),
        )
        monitor.scanner = SimpleNamespace(index_df=pd.DataFrame(), breadth_pct=None, market_status={}, strategy="MINERVINI")
        monitor.strategy = "MINERVINI"
        monitor.quarterly_fundamentals = pd.DataFrame()
        monitor.confirmed_setup = dict(self.confirmed)
        monitor.data_quality = {}
        monitor.strategy = "MINERVINI"
        monitor.weinstein_gate_passed = True
        monitor.trend_template = {"passed": True, "score": 7}
        with patch(
            "minervini_v2.scanner.evaluate_stock",
            return_value={
                "stage": "WAITING",
                "weinstein_gate_passed": True,
                "trend_template": {"passed": True, "score": 7},
                "fundamentals": {"available": True, "passed": True},
            },
        ):
            monitor._refresh_daily_qualification()
        self.assertEqual(monitor.confirmed_setup["setup_path"], "PULLBACK_PATH")
        self.assertEqual(monitor.confirmed_setup["entry_preview"]["pivot_price"], 50.0)

    def test_weinstein_strategy_does_not_retain_a_minervini_setup(self):
        result = {"strategy": "WEINSTEIN", "stage": "WEINSTEIN_STAGE_3"}
        self.assertFalse(
            _restore_confirmed_setup_for_monitoring(result, self.confirmed, "REGULAR")
        )
        self.assertNotIn("setup_path", result)


    def test_live_update_keeps_gate_advanced_by_completed_daily_refresh(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        dates = pd.bdate_range("2026-12-16", periods=2)
        frame = pd.DataFrame(
            {
                "open": [10.0, 10.1],
                "high": [10.5, 10.6],
                "low": [9.8, 9.9],
                "close": [10.2, 10.4],
                "volume": [1000.0, 1100.0],
            },
            index=dates,
        )
        scanner = SimpleNamespace(
            strategy="MINERVINI",
            results={"TEST": {"strategy": "MINERVINI", "stage": "WAITING"}},
            index_df=None,
            breadth_pct=None,
            market_status={},
            _stock_data={},
            _schedule_daily_refresh=lambda _symbol: None,
        )
        monitor = object.__new__(_WaitingCandidateMonitor)
        monitor.scanner = scanner
        monitor.symbol = "TEST"
        monitor.historical_df = frame.copy()
        monitor.base_df = frame.copy()
        monitor.current_df = frame.copy()
        monitor.data_quality = {}
        monitor.confirmed_setup = None
        monitor.quarterly_fundamentals = pd.DataFrame()
        monitor.fundamentals_future = None
        monitor.fundamentals_retry_after = 0.0
        monitor.fundamentals_error = None
        monitor.weinstein_gate_passed = True
        monitor.trend_template = {"passed": True, "score": 7}
        monitor.entry_monitor = None
        monitor.entry_monitor_kwargs = None
        monitor.daily_refresh_future = None
        monitor.daily_refresh_session_date = pd.Timestamp("2026-12-18")

        live_template = {"passed": True, "score": 7, "status": "TREND_TEMPLATE_CONFIRMED"}
        with (
            patch.object(
                _WaitingCandidateMonitor,
                "_session_date",
                return_value=pd.Timestamp("2026-12-18"),
            ),
            patch("minervini_v2.scanner.check_trend_template", return_value=live_template) as check_tt,
            patch(
                "minervini_v2.scanner.evaluate_stock",
                return_value={
                    "strategy": "MINERVINI",
                    "stage": "WAITING",
                    "trend_template": live_template,
                },
            ) as evaluate,
        ):
            monitor.update_live(
                timestamp=pd.Timestamp("2026-12-18 15:00", tz="UTC"),
                price=10.6,
                high=10.7,
                low=10.5,
                volume=1200.0,
                open_price=10.4,
                session="REGULAR",
                volume_available=True,
            )

        check_tt.assert_called_once()
        self.assertTrue(evaluate.call_args.kwargs["trend_template_override"]["passed"])


if __name__ == "__main__":
    unittest.main()
