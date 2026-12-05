import unittest

import pandas as pd

from minervini_v2.analysis.trade_plan import generate_trade_plan


def make_frame():
    index = pd.date_range("2026-01-01", periods=60, freq="B")
    frame = pd.DataFrame(
        {
            "Open": [99.8] * 60,
            "High": [100.5] * 60,
            "Low": [99.5] * 60,
            "Close": [100.0] * 60,
            "Volume": [1000.0] * 60,
        },
        index=index,
    )
    return frame


class TradePlanReferenceTests(unittest.TestCase):
    def test_vcp_uses_detected_pivot_and_three_atr_targets(self):
        frame = make_frame()
        frame.iloc[-1, frame.columns.get_loc("High")] = 200.0
        frame.iloc[-1, frame.columns.get_loc("Low")] = 50.0

        plan = generate_trade_plan(frame, setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        self.assertTrue(plan["valid_plan"])
        self.assertAlmostEqual(plan["entry"]["entry_price"], 100.5)
        self.assertAlmostEqual(
            plan["risk_management"]["stop_loss"],
            99.5 * 0.98,
        )
        atr = plan["risk_management"]["atr_14"]
        entry = plan["entry"]["entry_price"]
        self.assertAlmostEqual(plan["targets"]["target_1"], round(entry + 1.5 * atr, 4))
        self.assertAlmostEqual(plan["targets"]["target_2"], round(entry + 2.5 * atr, 4), places=3)
        self.assertAlmostEqual(plan["targets"]["target_3"], round(entry + 4.0 * atr, 4), places=3)

    def test_vcp_plan_is_rejected_without_detected_pivot(self):
        plan = generate_trade_plan(make_frame(), setup_type="VCP")
        self.assertFalse(plan["valid_plan"])
        self.assertIn("detected VCP pivot", plan["reason"])

    def test_vcp_uses_detected_pivot_and_final_contraction_low(self):
        frame = make_frame()
        plan = generate_trade_plan(
            frame,
            setup_type="VCP",
            vcp_pivot_price=105.0,
            vcp_stop_price=100.0,
        )
        self.assertTrue(plan["valid_plan"], plan.get("reason"))
        self.assertAlmostEqual(plan["entry"]["entry_price"], 105.0)
        self.assertAlmostEqual(plan["risk_management"]["stop_loss"], 98.0)

    def test_unsorted_dated_candles_are_normalized_before_calculation(self):
        frame = make_frame()
        expected = generate_trade_plan(frame, setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        shuffled = frame.sample(frac=1, random_state=42)
        actual = generate_trade_plan(shuffled, setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)

        self.assertEqual(actual["entry"], expected["entry"])
        self.assertEqual(actual["risk_management"], expected["risk_management"])
        self.assertEqual(actual["targets"], expected["targets"])

    def test_pullback_uses_previous_high_and_two_day_low_stop(self):
        frame = make_frame()
        frame.iloc[-2, frame.columns.get_loc("High")] = 103.0
        frame.iloc[-2, frame.columns.get_loc("Low")] = 98.0
        frame.iloc[-1, frame.columns.get_loc("Low")] = 97.0

        plan = generate_trade_plan(frame, setup_type="PULLBACK")
        self.assertAlmostEqual(plan["entry"]["entry_price"], 103.0)
        self.assertAlmostEqual(plan["risk_management"]["stop_loss"], 97.0 * 0.98)

    def test_plan_is_invalid_when_risk_exceeds_seven_percent(self):
        frame = make_frame()
        frame.iloc[-12:-2, frame.columns.get_loc("Low")] = 90.0

        plan = generate_trade_plan(frame, setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=90.0)
        self.assertFalse(plan["valid_plan"])
        self.assertIn("exceeds the maximum", plan["reason"])

    def test_buy_zone_and_status(self):
        frame = make_frame()
        frame.iloc[-1, frame.columns.get_loc("Close")] = 100.7
        frame.iloc[-1, frame.columns.get_loc("High")] = 101.0
        plan = generate_trade_plan(frame, setup_type="VCP", vcp_pivot_price=100.5, vcp_stop_price=99.5)
        self.assertEqual(plan["status"], "In_Buy_Zone")
        self.assertAlmostEqual(
            plan["entry"]["buy_zone_max"],
            plan["entry"]["entry_price"] * 1.05,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
