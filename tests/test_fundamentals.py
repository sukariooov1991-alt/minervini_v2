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

    def test_ttm_growth_margins_and_surprises_are_diagnostics_not_gates(self):
        periods = pd.to_datetime([
            "2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30",
            "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30",
        ])
        data = pd.DataFrame({
            "period": periods,
            "reported_at": periods + pd.Timedelta(days=35),
            "eps": [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6],
            "revenue": [80, 90, 100, 105, 110, 120, 130, 140],
            "gross_profit": [32, 36, 40, 42, 44, 50, 55, 60],
            "operating_income": [8, 9, 10, 11, 12, 14, 15, 17],
            "net_income": [5, 6, 7, 8, 9, 10, 11, 12],
        })
        data.attrs["earnings_surprises"] = pd.DataFrame({
            "reported_at": pd.to_datetime([
                "2025-08-05", "2025-11-05", "2026-02-05", "2026-08-05",
            ]),
            "actual": [1.0, 1.1, 1.2, 1.4],
            "estimate": [0.98, 1.11, 1.15, 1.3],
            "surprise_pct": [2.0, -1.0, 3.0, 4.0],
        })
        result = evaluate_fundamentals(
            data, as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=20, min_sales_yoy_growth_pct=20,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["total_criteria"], 2)
        self.assertIsNotNone(result["metrics"]["ttm_eps_yoy_growth_pct"])
        self.assertIsNotNone(result["metrics"]["gross_margin_pct"])
        self.assertEqual(result["metrics"]["positive_eps_surprises_last_4q"], 3)
        self.assertEqual(result["metrics"]["eps_surprises_available_last_4q"], 4)
        self.assertNotIn("ttm_eps_yoy_growth_pct", result["conditions"])
        self.assertNotIn("gross_margin_pct", result["conditions"])

    def test_three_year_eps_and_sales_cagr_requires_sixteen_quarters(self):
        periods = pd.to_datetime([
            "2022-09-30", "2022-12-31", "2023-03-31", "2023-06-30",
            "2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30",
            "2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30",
            "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30",
        ])
        data = pd.DataFrame({
            "period": periods,
            "reported_at": periods + pd.Timedelta(days=35),
            "eps": [0.2, 0.3, 0.4, 0.5, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6],
            "revenue": [20, 30, 40, 50, 50, 60, 70, 80, 90, 95, 100, 105, 110, 120, 130, 140],
        })
        result = evaluate_fundamentals(
            data, as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=10, min_sales_yoy_growth_pct=10,
        )
        self.assertTrue(result["passed"])
        self.assertGreater(result["metrics"]["three_year_eps_cagr_pct"], 0)
        self.assertGreater(result["metrics"]["three_year_sales_cagr_pct"], 0)
        self.assertNotIn("three_year_eps_cagr_pct", result["conditions"])

    def test_ambiguous_release_date_fails_closed(self):
        data = self.data.copy()
        data.loc[5, "reported_at"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "release date is unavailable"):
            evaluate_fundamentals(data, as_of_date="2026-12-18")

    def test_two_quarter_growth_and_analyst_revisions_are_diagnostics(self):
        periods = pd.date_range("2022-09-30", periods=16, freq="QE")
        data = pd.DataFrame({
            "period": periods,
            "reported_at": periods + pd.Timedelta(days=35),
            "eps": [0.5, 0.6, 0.7, 0.8, 0.7, 0.8, 0.9, 1.0, 0.9, 1.0, 1.1, 1.2, 1.1, 1.2, 1.4, 1.6],
            "revenue": [50, 55, 60, 65, 60, 65, 70, 75, 70, 75, 80, 85, 80, 85, 95, 105],
        })
        data.attrs["analyst_estimates"] = {
            "get_eps_revisions": pd.DataFrame({
                "upLast30days": [4, 3], "downLast30days": [1, 1],
            }, index=["0q", "+1q"]),
            "get_eps_trend": pd.DataFrame({
                "current": [1.8, 1.9], "30daysAgo": [1.7, 1.8],
            }, index=["0q", "+1q"]),
            "get_earnings_estimate": pd.DataFrame({
                "growth": [0.25], "numberOfAnalysts": [12],
            }, index=["0q"]),
            "get_revenue_estimate": pd.DataFrame({
                "growth": [0.18], "numberOfAnalysts": [10],
            }, index=["0q"]),
            "get_growth_estimates": pd.DataFrame({
                "stock": [0.20], "industry": [0.10], "sector": [0.12], "index": [0.08],
            }, index=["0q"]),
        }
        result = evaluate_fundamentals(
            data, as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=10, min_sales_yoy_growth_pct=10,
        )
        metrics = result["metrics"]
        self.assertIsNotNone(metrics["eps_2q_yoy_growth_pct"])
        self.assertIsNotNone(metrics["eps_2q_growth_trend_4obs_pp"])
        self.assertEqual(metrics["eps_revisions_up_last_30d"], 7.0)
        self.assertEqual(metrics["eps_revisions_down_last_30d"], 2.0)
        self.assertAlmostEqual(metrics["eps_revision_balance_last_30d_pct"], 55.5555555556)
        self.assertAlmostEqual(metrics["eps_estimate_revision_30d_0q_pct"], (1.8 / 1.7 - 1) * 100)
        self.assertEqual(metrics["eps_analyst_count_0q"], 12.0)
        self.assertAlmostEqual(metrics["eps_estimate_growth_0q_pct"], 25.0)
        self.assertAlmostEqual(metrics["revenue_estimate_growth_0q_pct"], 18.0)
        self.assertAlmostEqual(metrics["analyst_eps_growth_estimate_0q_pct"], 20.0)
        self.assertAlmostEqual(metrics["industry_eps_growth_estimate_0q_pct"], 10.0)
        self.assertEqual(result["total_criteria"], 2)
        self.assertNotIn("eps_revision_balance_last_30d_pct", result["conditions"])

    def test_loss_to_profit_turnaround_uses_absolute_base_and_requires_100_percent(self):
        data = self.data.copy()
        data["eps"] = [-0.20, -0.10, -0.10, -0.08, -0.05, 0.04]
        result = evaluate_fundamentals(
            data,
            as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=20,
            min_sales_yoy_growth_pct=20,
        )
        metrics = result["metrics"]
        self.assertTrue(metrics["eps_growth_is_turnaround"])
        self.assertAlmostEqual(metrics["eps_yoy_growth_pct"], 140.0)
        self.assertEqual(metrics["eps_growth_required_pct"], 100.0)
        self.assertTrue(result["conditions"]["quarterly_eps_yoy_growth_meets_threshold"])

    def test_negative_eps_without_a_profitable_turnaround_does_not_pass(self):
        data = self.data.copy()
        data["eps"] = [-0.20, -0.15, -0.10, -0.08, -0.05, -0.01]
        result = evaluate_fundamentals(
            data,
            as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=20,
            min_sales_yoy_growth_pct=20,
        )
        self.assertIsNone(result["metrics"]["eps_yoy_growth_pct"])
        self.assertFalse(result["conditions"]["quarterly_eps_yoy_growth_meets_threshold"])

    def test_annual_eps_and_sales_growth_are_exposed_as_diagnostics_only(self):
        data = self.data.copy()
        data.attrs["annual_fundamentals"] = pd.DataFrame({
            "period": pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31", "2026-12-31"]),
            "eps": [1.0, 1.2, 1.5, 1.8],
            "revenue": [100.0, 110.0, 125.0, 140.0],
        })
        result = evaluate_fundamentals(
            data,
            as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=10,
            min_sales_yoy_growth_pct=10,
        )
        self.assertAlmostEqual(result["metrics"]["annual_eps_yoy_growth_pct"], 20.0)
        self.assertAlmostEqual(result["metrics"]["annual_sales_yoy_growth_pct"], 12.0)
        self.assertIsNotNone(result["metrics"]["annual_eps_cagr_3y_pct"])
        self.assertNotIn("annual_eps_yoy_growth_pct", result["conditions"])

    def test_acceleration_is_reported_but_not_required_by_default(self):
        result = evaluate_fundamentals(
            self.data, as_of_date="2026-12-18",
            min_eps_yoy_growth_pct=10, min_sales_yoy_growth_pct=10,
        )
        self.assertIn("eps_growth_acceleration_pp", result["metrics"])
        self.assertNotIn("eps_growth_accelerating", result["conditions"])


if __name__ == "__main__":
    unittest.main()
