import unittest

import numpy as np
import pandas as pd

from minervini_v2.analysis.minervini.entry_alerts import LiveEntryAlertMonitor, calculate_entry_alert
from minervini_v2.analysis.minervini.trade_plan import generate_trade_plan
from minervini_v2.scanner import _card_trade_plan_fields


def make_history(periods=70):
    dates = pd.bdate_range("2025-01-02", periods=periods)
    close = np.linspace(80.0, 100.0, periods)
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(periods, 1_000_000.0),
        },
        index=dates,
    )

class EntryPlanRegressionTests(unittest.TestCase):
    def test_entry_volume_baseline_excludes_same_session_signal_candle(self):
        history = make_history(periods=80)
        history.iloc[-1, history.columns.get_loc("volume")] = 1_410_000.0
        alert = calculate_entry_alert(
            history,
            indicator_df=history,
            setup_type="VCP",
            vcp_pivot_price=100.0,
            vcp_stop_price=98.0,
            market_session="REGULAR",
            volume_is_live=True,
        )
        self.assertAlmostEqual(alert.breakout_volume_ratio, 1.41, places=8)
        self.assertTrue(alert.volume_confirmed)

    def test_live_resistance_includes_most_recent_completed_session(self):
        history = make_history(periods=80)
        history.iloc[-1, history.columns.get_loc("high")] = 102.0
        live_date = history.index[-1] + pd.offsets.BDay(1)
        live = history.copy()
        live.loc[live_date] = {
            "open": 101.0,
            "high": 102.0,
            "low": 100.5,
            "close": 101.5,
            "volume": 1_410_000.0,
        }
        alert = calculate_entry_alert(
            live,
            indicator_df=history,
            setup_type="VCP",
            vcp_pivot_price=100.5,
            vcp_stop_price=98.5,
            market_session="REGULAR",
            volume_is_live=True,
        )
        self.assertEqual(alert.nearest_resistance, 102.0)
        self.assertAlmostEqual(alert.breakout_volume_ratio, 1.41, places=8)

    def test_later_exchange_open_replaces_initial_price_fallback(self):
        dates = pd.bdate_range("2026-01-02", periods=60)
        close = np.linspace(40.0, 60.0, len(dates))
        history = pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.full(len(close), 100_000.0),
        }, index=dates)
        monitor = LiveEntryAlertMonitor(history, "TEST", setup_type="PULLBACK")
        timestamp = pd.Timestamp("2026-12-18 15:00:00", tz="UTC")
        first = monitor._build_live_df(
            timestamp, price=100.0, high=101.0, low=99.0,
            volume=1000.0, open_price=None,
        )
        self.assertEqual(float(first.iloc[-1]["open"]), 100.0)
        second = monitor._build_live_df(
            timestamp + pd.Timedelta(minutes=1), price=100.5, high=101.0,
            low=98.5, volume=1100.0, open_price=98.5,
        )
        self.assertEqual(float(second.iloc[-1]["open"]), 98.5)


    def test_confirmed_pullback_entry_and_stop_do_not_drift_with_new_daily_bar(self):
        history = make_history()
        first = generate_trade_plan(
            history,
            setup_type="PULLBACK",
            pullback_entry_price=101.0,
            pullback_stop_loss=96.0,
        )
        changed = history.copy()
        changed.iloc[-1, changed.columns.get_loc("high")] = 125.0
        changed.iloc[-1, changed.columns.get_loc("low")] = 75.0
        second = generate_trade_plan(
            changed,
            setup_type="PULLBACK",
            pullback_entry_price=101.0,
            pullback_stop_loss=96.0,
        )
        self.assertTrue(first["valid_plan"])
        self.assertTrue(second["valid_plan"])
        self.assertEqual(first["entry"]["entry_price"], 101.0)
        self.assertEqual(second["entry"]["entry_price"], 101.0)
        self.assertEqual(first["risk_management"]["stop_loss"], 96.0)
        self.assertEqual(second["risk_management"]["stop_loss"], 96.0)

    def test_live_entry_alert_uses_completed_candles_for_atr(self):
        completed = make_history()
        live = completed.copy()
        live_date = completed.index[-1] + pd.offsets.BDay(1)
        live.loc[live_date] = {
            "open": 100.0,
            "high": 130.0,
            "low": 70.0,
            "close": 101.0,
            "volume": 2_000_000.0,
        }
        expected = generate_trade_plan(
            completed,
            setup_type="VCP",
            vcp_pivot_price=100.0,
            vcp_stop_price=98.0,
        )
        alert = calculate_entry_alert(
            df=live,
            indicator_df=completed,
            symbol="TEST",
            setup_type="VCP",
            vcp_pivot_price=100.0,
            vcp_stop_price=98.0,
            market_session="REGULAR",
            volume_is_live=True,
        )
        self.assertTrue(expected["valid_plan"])
        self.assertTrue(alert.valid_plan)
        self.assertAlmostEqual(
            alert.atr,
            expected["risk_management"]["atr"],
            places=10,
        )
        self.assertEqual(alert.last_price, 101.0)

    def test_boolean_risk_and_atr_parameters_are_rejected(self):
        history = make_history()
        risk = generate_trade_plan(history, setup_type="VCP", max_risk_pct=True)
        atr = generate_trade_plan(history, setup_type="VCP", atr_period=True)
        self.assertFalse(risk["valid_plan"])
        self.assertIn("booleans", risk["reason"])
        self.assertFalse(atr["valid_plan"])
        self.assertIn("atr_period", atr["reason"])


    def test_card_hides_trade_levels_when_plan_is_invalid(self):
        fields = _card_trade_plan_fields({
            "valid_plan": False,
            "status": "Invalid_Plan",
            "stop_loss": 95.0,
            "entry_zone_low": 100.0,
            "entry_zone_high": 105.0,
            "target": 110.0,
            "target_2": 115.0,
            "target_3": 120.0,
            "stop_distance_pct": 8.0,
            "trailing_stop_sma50": 90.0,
        })
        self.assertFalse(fields["valid_plan"])
        for key in (
            "stop_loss", "entry_zone_low", "entry_zone_high",
            "target", "target_2", "target_3", "risk_pct",
            "trailing_stop_sma50",
        ):
            self.assertIsNone(fields[key])
        self.assertEqual(fields["plan_status"], "Invalid_Plan")

    def test_card_keeps_trade_levels_when_plan_is_valid(self):
        fields = _card_trade_plan_fields({
            "valid_plan": True,
            "status": "In_Buy_Zone",
            "stop_loss": 95.0,
            "entry_zone_low": 100.0,
            "entry_zone_high": 105.0,
            "target": 110.0,
            "target_2": 115.0,
            "target_3": 120.0,
            "stop_distance_pct": 5.0,
            "trailing_stop_sma50": 92.0,
        })
        self.assertTrue(fields["valid_plan"])
        self.assertEqual(fields["stop_loss"], 95.0)
        self.assertEqual(fields["entry_zone_low"], 100.0)
        self.assertEqual(fields["entry_zone_high"], 105.0)
        self.assertEqual(fields["target"], 110.0)
        self.assertEqual(fields["target_2"], 115.0)
        self.assertEqual(fields["target_3"], 120.0)
        self.assertEqual(fields["risk_pct"], 5.0)
        self.assertEqual(fields["trailing_stop_sma50"], 92.0)

    def test_invalid_risk_plan_is_not_mislabeled_as_stop_loss_hit(self):
        data = make_history()
        data.iloc[-1, data.columns.get_loc("open")] = 90.0
        data.iloc[-1, data.columns.get_loc("high")] = 91.0
        data.iloc[-1, data.columns.get_loc("low")] = 89.0
        data.iloc[-1, data.columns.get_loc("close")] = 90.0
        alert = calculate_entry_alert(
            data,
            symbol="TEST",
            setup_type="VCP",
            max_risk_pct=7.0,
            vcp_pivot_price=110.0,
            vcp_stop_price=100.0,
        )
        self.assertFalse(alert.valid_plan)
        self.assertEqual(alert.alert_type, "INVALID_PLAN")


if __name__ == "__main__":
    unittest.main()
