import unittest

import pandas as pd

from minervini_v2.analysis.entry_alerts import _detect_nearest_resistance


class NearestResistanceTests(unittest.TestCase):
    def test_lookback_includes_all_prior_bars_but_excludes_current_bar(self):
        # The resistance is on the oldest of the 60 prior bars. It must not
        # be dropped by an off-by-one slice, and today's high is not a
        # historical resistance candidate.
        highs = [15.0] + [9.0] * 59 + [19.0]
        frame = pd.DataFrame({"high": highs})

        resistance = _detect_nearest_resistance(
            df=frame,
            entry_price=10.0,
            target=20.0,
            lookback=60,
        )

        self.assertEqual(resistance, 15.0)


    def test_completed_daily_bar_is_included_in_initial_stop_and_atr(self):
        from minervini_v2.analysis.entry_alerts import calculate_entry_alert

        dates = pd.date_range("2026-08-01", periods=80, freq="B")
        frame = pd.DataFrame(
            {
                "open": [100.0] * 80,
                "high": [101.0] * 80,
                "low": [98.0] * 80,
                "close": [100.0] * 80,
                "volume": [100000.0] * 80,
            },
            index=dates,
        )
        frame.iloc[-1, frame.columns.get_loc("low")] = 97.0

        historical_alert = calculate_entry_alert(
            frame,
            pivot_price=100.0,
            exclude_latest_bar_from_stop=False,
        )
        live_style_alert = calculate_entry_alert(
            frame,
            pivot_price=100.0,
            exclude_latest_bar_from_stop=True,
        )

        self.assertLess(historical_alert.stop_loss, live_style_alert.stop_loss)
        self.assertGreater(historical_alert.atr, live_style_alert.atr)

    def test_live_intraday_low_does_not_loosen_structural_stop(self):
        from minervini_v2.analysis.entry_alerts import calculate_entry_alert

        dates = pd.date_range("2026-08-01", periods=80, freq="B")
        frame = pd.DataFrame(
            {
                "open": [100.0] * 80,
                "high": [101.0] * 80,
                "low": [98.0] * 80,
                "close": [100.0] * 80,
                "volume": [100000.0] * 80,
            },
            index=dates,
        )
        frame.iloc[-1, frame.columns.get_loc("low")] = 97.0
        first = calculate_entry_alert(frame, pivot_price=100.0)

        # Simulate a new live tick that makes a much lower intraday low.
        frame.iloc[-1, frame.columns.get_loc("low")] = 90.0
        second = calculate_entry_alert(frame, pivot_price=100.0)

        self.assertEqual(first.stop_loss, second.stop_loss)
        self.assertEqual(first.atr, second.atr)


if __name__ == "__main__":
    unittest.main()
