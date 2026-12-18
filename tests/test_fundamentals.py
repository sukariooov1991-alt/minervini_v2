import unittest
import pandas as pd

from minervini_v2.analysis.fundamentals import evaluate_fundamentals


class FundamentalsGrowthTests(unittest.TestCase):
    def setUp(self):
        periods = pd.date_range("2025-03-31", periods=6, freq="QE")
        self.data = pd.DataFrame({
            "period": periods,
            "reported_at": periods + pd.Timedelta(days=35),
            "eps": [1.0, 1.1, 1.2, 1.3, 1.4, 1.6],
            "revenue": [100, 105, 110, 115, 120, 130],
        })

    def test_latest_quarter_compares_with_same_quarter_last_year(self):
        result = evaluate_fundamentals(
            self.data, as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=10, min_sales_yoy_growth_pct=10,
        )
        self.assertTrue(result["available"])
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["metrics"]["eps_yoy_growth_pct"], (1.6 / 1.1 - 1) * 100)
        self.assertAlmostEqual(result["metrics"]["sales_yoy_growth_pct"], (130 / 105 - 1) * 100)

    def test_ambiguous_release_date_fails_closed(self):
        data = self.data.copy()
        data.loc[5, "reported_at"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "release date is unavailable"):
            evaluate_fundamentals(data, as_of_date="2026-12-18")

    def test_acceleration_is_reported_but_not_required_by_default(self):
        result = evaluate_fundamentals(
            self.data, as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=10, min_sales_yoy_growth_pct=10,
        )
        self.assertIn("eps_growth_acceleration_pp", result["metrics"])
        self.assertNotIn("eps_growth_accelerating", result["conditions"])


if __name__ == "__main__":
    unittest.main()
