import unittest

import pandas as pd

from minervini_v2.analysis.entry_alerts import LiveEntryAlertMonitor, calculate_entry_alert


class LiveEntryAlertMonitorTests(unittest.TestCase):
    def test_live_tick_recalculates_reference_plan_and_three_targets(self):
        index = pd.date_range("2026-01-01", periods=60, freq="B")
        frame = pd.DataFrame(
            {
                "open": [99.8] * 60,
                "high": [100.5] * 60,
                "low": [99.5] * 60,
                "close": [100.0] * 60,
                "volume": [1000.0] * 60,
            },
            index=index,
        )
        monitor = LiveEntryAlertMonitor(frame, "TEST", setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        alert = monitor.update_live(
            timestamp="2026-12-05T15:00:00Z",
            price=100.6,
            high=101.0,
            low=99.8,
            volume=1800,
            open_price=100.0,
        )

        self.assertTrue(alert.valid_plan)
        self.assertEqual(alert.setup_type, "VCP")
        self.assertLess(abs(alert.entry_zone_high - alert.entry_zone_low * 1.05), 0.02)
        self.assertGreater(alert.target_2, alert.target)
        self.assertGreater(alert.target_3, alert.target_2)
        self.assertGreater(alert.trailing_stop_sma50, 0)

    def test_volume_confirmation_uses_the_strategy_1_4x_threshold(self):
        index = pd.date_range("2026-01-01", periods=60, freq="B")
        frame = pd.DataFrame(
            {
                "open": [99.8] * 60,
                "high": [100.5] * 60,
                "low": [99.5] * 60,
                "close": [100.0] * 60,
                "volume": [1000.0] * 60,
            },
            index=index,
        )
        frame.iloc[-1, frame.columns.get_loc("volume")] = 1300.0
        below_threshold = calculate_entry_alert(frame, "TEST", setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        self.assertFalse(below_threshold.volume_confirmed)

        frame.iloc[-1, frame.columns.get_loc("volume")] = 1500.0
        above_threshold = calculate_entry_alert(frame, "TEST", setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        self.assertTrue(above_threshold.volume_confirmed)

    def test_after_hours_tick_preserves_completed_regular_session_extremes(self):
        index = pd.date_range(end="2026-03-25", periods=60, freq="B")
        frame = pd.DataFrame(
            {
                "open": [99.8] * 60,
                "high": [100.5] * 60,
                "low": [99.5] * 60,
                "close": [100.0] * 60,
                "volume": [1000.0] * 60,
            },
            index=index,
        )
        frame.iloc[-1, frame.columns.get_loc("open")] = 100.0
        frame.iloc[-1, frame.columns.get_loc("high")] = 110.0
        frame.iloc[-1, frame.columns.get_loc("low")] = 95.0
        frame.iloc[-1, frame.columns.get_loc("close")] = 108.0
        frame.iloc[-1, frame.columns.get_loc("volume")] = 500000.0

        monitor = LiveEntryAlertMonitor(frame, "TEST", setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        monitor.update_live(
            timestamp="2026-03-25T21:00:00Z",
            price=109.0,
            high=109.5,
            low=108.5,
            volume=510000,
            open_price=100.0,
        )

        daily_bar = monitor.current_df.loc[pd.Timestamp("2026-03-25")]
        self.assertEqual(float(daily_bar["open"]), 100.0)
        self.assertEqual(float(daily_bar["high"]), 110.0)
        self.assertEqual(float(daily_bar["low"]), 95.0)
        self.assertEqual(float(daily_bar["close"]), 109.0)
        self.assertEqual(float(daily_bar["volume"]), 510000.0)


if __name__ == "__main__":
    unittest.main()
