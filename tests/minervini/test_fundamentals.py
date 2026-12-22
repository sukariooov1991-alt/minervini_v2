import unittest
import pandas as pd
from minervini_v2.analysis.minervini.fundamentals import evaluate_eps_growth

class EpsGrowthTests(unittest.TestCase):
    def setUp(self):
        periods = pd.to_datetime(["2025-06-30","2025-09-30","2025-12-31","2026-03-31","2026-06-30"])
        self.data = pd.DataFrame({
            "period": periods,
            "reported_at": pd.to_datetime(["2025-08-05","2025-11-05","2026-02-05","2026-05-05","2026-08-05"]),
            "eps": [1.0,1.1,1.2,1.3,1.5],
        })

    def test_latest_quarter_compares_with_same_fiscal_quarter_last_year(self):
        result=evaluate_eps_growth(self.data,as_of_date="2026-12-18")
        self.assertTrue(result["available"])
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["metrics"]["eps_yoy_growth_pct"],50.0)
        self.assertEqual(result["total_criteria"],1)
        self.assertEqual(set(result["conditions"]),{"quarterly_eps_yoy_growth_meets_threshold"})

    def test_eps_growth_below_threshold_fails(self):
        data=self.data.copy()
        data.loc[data.index[-1],"eps"]=1.1
        result=evaluate_eps_growth(data,as_of_date="2026-12-18")
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["metrics"]["eps_yoy_growth_pct"],10.0)

    def test_loss_to_profit_turnaround_requires_at_least_100_percent_improvement(self):
        data=self.data.copy()
        data["eps"]=[-0.20,-0.10,-0.10,-0.08,0.04]
        result=evaluate_eps_growth(data,as_of_date="2026-12-18")
        self.assertTrue(result["metrics"]["eps_growth_is_turnaround"])
        self.assertAlmostEqual(result["metrics"]["eps_yoy_growth_pct"],120.0)
        self.assertEqual(result["metrics"]["eps_growth_required_pct"],100.0)
        self.assertTrue(result["passed"])

    def test_still_negative_eps_does_not_pass(self):
        data=self.data.copy()
        data["eps"]=[-0.20,-0.15,-0.10,-0.08,-0.01]
        result=evaluate_eps_growth(data,as_of_date="2026-12-18")
        self.assertIsNone(result["metrics"]["eps_yoy_growth_pct"])
        self.assertFalse(result["passed"])

    def test_missing_or_future_latest_report_date_fails_closed(self):
        data=self.data.copy()
        data.loc[data.index[-1],"reported_at"]=pd.NaT
        with self.assertRaisesRegex(ValueError,"actual latest EPS release date"):
            evaluate_eps_growth(data,as_of_date="2026-12-18")
        data=self.data.copy()
        data.loc[data.index[-1],"reported_at"]=pd.Timestamp("2027-01-05")
        with self.assertRaisesRegex(ValueError,"invalid or future"):
            evaluate_eps_growth(data,as_of_date="2026-12-18")

    def test_stale_report_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"stale or future-dated"):
            evaluate_eps_growth(self.data,as_of_date="2027-03-01",max_report_age_days=150)

    def test_nonconsecutive_quarters_are_rejected(self):
        data=self.data.copy()
        data.loc[data.index[-1],"period"]=pd.Timestamp("2026-08-31")
        with self.assertRaisesRegex(ValueError,"70-110 days apart"):
            evaluate_eps_growth(data,as_of_date="2026-12-18")

if __name__=="__main__":
    unittest.main()
