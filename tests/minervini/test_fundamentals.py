import unittest
import pandas as pd

from minervini_v2.analysis.minervini.fundamentals import evaluate_eps_growth


class MinerviniFundamentalsTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "period": pd.date_range("2024-03-31", periods=12, freq="QE"),
            "reported_at": pd.date_range("2024-05-10", periods=12, freq="QE"),
            "eps": [0.50, 0.55, 0.60, 0.65, 0.70, 0.78, 0.88, 1.00, 1.10, 1.25, 1.45, 1.70],
            "revenue": [100, 102, 104, 106, 112, 116, 120, 125, 135, 145, 158, 175],
            "net_income": [10, 11, 11, 12, 12, 13, 14, 15, 16, 18, 20, 23],
            "gross_profit": [40, 41, 42, 43, 46, 48, 50, 53, 58, 63, 70, 79],
            "operating_income": [15, 15, 16, 16, 17, 18, 19, 20, 22, 24, 27, 31],
            "operating_cash_flow": [12, 12, 13, 13, 14, 15, 16, 17, 19, 21, 24, 28],
        })
        self.data.attrs["annual_data"] = pd.DataFrame({
            "period": pd.to_datetime(["2024-12-31", "2025-12-31", "2026-12-31"]),
            "eps": [2.0, 3.0, 4.5],
            "revenue": [400, 500, 650],
        })

    def test_quarterly_eps_must_be_supported_by_revenue_and_annual_eps(self):
        result = evaluate_eps_growth(self.data, as_of_date="2027-06-30")
        self.assertTrue(result["available"])
        self.assertTrue(result["passed"])
        self.assertGreater(result["metrics"]["eps_yoy_growth_pct"], 20)
        self.assertGreater(result["metrics"]["revenue_yoy_growth_pct"], 0)
        self.assertGreater(result["metrics"]["annual_eps_growth_pct"], 0)
        self.assertTrue(result["conditions"]["quarterly_revenue_yoy_growth_supports_eps"])

    def test_eps_growth_without_sales_growth_fails(self):
        data = self.data.copy()
        data["revenue"] = data["revenue"].astype(float)
        data.loc[data.index[-4:], "revenue"] = data.loc[data.index[-8:-4], "revenue"].to_numpy() * 0.95
        result = evaluate_eps_growth(data, as_of_date="2027-06-30")
        self.assertFalse(result["passed"])
        self.assertFalse(result["conditions"]["quarterly_revenue_yoy_growth_supports_eps"])

    def test_flat_sales_do_not_count_as_growth_support(self):
        data = self.data.copy()
        data["revenue"] = data["revenue"].astype(float)
        data.loc[data.index[-1], "revenue"] = data.loc[data.index[-5], "revenue"]
        result = evaluate_eps_growth(data, as_of_date="2027-06-30")
        self.assertFalse(result["passed"])
        self.assertFalse(result["conditions"]["quarterly_revenue_yoy_growth_supports_eps"])

    def test_missing_revenue_is_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "revenue"):
            evaluate_eps_growth(self.data.drop(columns=["revenue"]), as_of_date="2027-06-30")

    def test_annual_eps_growth_is_required(self):
        data = self.data.copy()
        data.attrs["annual_data"] = pd.DataFrame({
            "period": pd.to_datetime(["2025-12-31", "2026-12-31"]),
            "eps": [3.0, 2.0],
            "revenue": [400, 500],
        })
        result = evaluate_eps_growth(data, as_of_date="2027-06-30")
        self.assertFalse(result["passed"])
        self.assertFalse(result["conditions"]["annual_eps_growth_positive"])

    def test_acceleration_and_margin_diagnostics_are_exposed(self):
        result = evaluate_eps_growth(self.data, as_of_date="2027-06-30")
        self.assertIn("eps_growth_accelerating", result["conditions"])
        self.assertIn("gross_margin_expanding", result["conditions"])
        self.assertIn("cash_flow_supports_net_income", result["conditions"])

    def test_stale_or_missing_actual_report_date_fails_closed(self):
        data = self.data.copy()
        data.loc[data.index[-1], "reported_at"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "actual latest EPS release date"):
            evaluate_eps_growth(data, as_of_date="2027-06-30")
        with self.assertRaisesRegex(ValueError, "stale"):
            evaluate_eps_growth(self.data, as_of_date="2028-01-01")

    def test_insufficient_history_does_not_fake_annual_comparisons(self):
        with self.assertRaisesRegex(ValueError, "5 quarterly"):
            evaluate_eps_growth(self.data.tail(4), as_of_date="2027-06-30")


if __name__ == "__main__":
    unittest.main()
