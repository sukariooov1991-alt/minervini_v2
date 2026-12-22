import sys
import types
import unittest
from unittest.mock import patch

import pandas as pd

from minervini_v2.data.yahoo_provider import fetch_yahoo, fetch_yahoo_quarterly_fundamentals
from minervini_v2.data import yahoo_provider


class YahooRepairRegressionTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            {
                "Open": [10.0, 11.0],
                "High": [11.0, 12.0],
                "Low": [9.0, 10.0],
                "Close": [10.5, 11.5],
                "Volume": [1000.0, 1100.0],
            },
            index=pd.date_range("2026-12-01", periods=2, freq="B"),
        )


    def test_quarterly_fundamentals_fetch_requires_and_returns_revenue(self):
        periods = pd.to_datetime([
            "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"
        ])
        releases = periods + pd.Timedelta(days=30)
        statement = pd.DataFrame(
            [[1.0, 1.1, 1.0, 1.2, 1.5], [100, 105, 110, 115, 130]],
            index=["Diluted EPS", "Total Revenue"],
            columns=periods,
        )
        annual_statement = pd.DataFrame(\n            [[2.0, 3.0], [400, 500]],\n            index=["Diluted EPS", "Total Revenue"],\n            columns=pd.to_datetime(["2023-12-31", "2024-12-31"]),\n        )\n        earnings = pd.DataFrame(
            {"epsActual": [1.0, 1.1, 1.0, 1.2, 1.5]},
            index=releases,
        )

        class FakeTicker:
            def get_income_stmt(self, freq="quarterly"):
                return statement if freq == "quarterly" else pd.DataFrame()

            def get_earnings_history(self):
                return earnings

            def get_eps_revisions(self):
                return pd.DataFrame()

            def get_eps_trend(self):
                return pd.DataFrame()

            def get_earnings_estimate(self):
                return pd.DataFrame()

            def get_revenue_estimate(self):
                return pd.DataFrame()

            def get_growth_estimates(self):
                return pd.DataFrame()

        fake_yf = types.ModuleType("yfinance")
        fake_yf.__path__ = []
        fake_yf.Ticker = lambda symbol: FakeTicker()
        yahoo_provider._FUNDAMENTALS_CACHE.clear()
        with (
            patch.dict(sys.modules, {"yfinance": fake_yf}),
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
        ):
            result = fetch_yahoo_quarterly_fundamentals("EPS_ONLY_TEST")

        self.assertEqual(len(result), 5)
        self.assertTrue({"period", "eps", "revenue", "reported_at"}.issubset(result.columns))
        self.assertEqual(result["revenue"].tolist(), [100, 105, 110, 115, 130])
        self.assertTrue(result["reported_at"].notna().all())\n        self.assertIn("annual_data", result.attrs)\n        self.assertEqual(len(result.attrs["annual_data"]), 2)
        yahoo_provider._FUNDAMENTALS_CACHE.clear()

    def test_yahoo_history_requests_repair_without_changing_raw_price_basis(self):
        calls = []

        class FakeTicker:
            def history(self, **kwargs):
                calls.append(kwargs)
                return self.history_frame

            history_frame = self.history

        fake_yf = types.ModuleType("yfinance")
        fake_yf.__path__ = []
        fake_yf.Ticker = lambda symbol: FakeTicker()
        fake_exceptions = types.ModuleType("yfinance.exceptions")
        fake_exceptions.YFRateLimitError = type("YFRateLimitError", (Exception,), {})
        with patch.dict(sys.modules, {"yfinance": fake_yf, "yfinance.exceptions": fake_exceptions}):
            result = fetch_yahoo("TEST", auto_adjust=False)

        self.assertEqual(len(result), 2)
        self.assertTrue(calls[0]["repair"])
        self.assertFalse(calls[0]["auto_adjust"])
        self.assertTrue(calls[0]["actions"])

    def _run_retry_case(self, error_text, failures_before_success, expected_calls):
        calls = []
        cooldowns = []

        class FakeTicker:
            def history(inner_self, **kwargs):
                calls.append(kwargs)
                if len(calls) <= failures_before_success:
                    raise ValueError(error_text)
                return self.history

        fake_yf = types.ModuleType("yfinance")
        fake_yf.__path__ = []
        fake_yf.Ticker = lambda symbol: FakeTicker()
        fake_exceptions = types.ModuleType("yfinance.exceptions")
        fake_exceptions.YFRateLimitError = type("YFRateLimitError", (Exception,), {})
        with (
            patch.dict(sys.modules, {"yfinance": fake_yf, "yfinance.exceptions": fake_exceptions}),
            patch("minervini_v2.data.yahoo_provider._extend_yahoo_cooldown", side_effect=lambda seconds: cooldowns.append(seconds)),
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
        ):
            result = fetch_yahoo("TEST", auto_adjust=False)

        self.assertEqual(len(result), 2)
        self.assertEqual(len(calls), expected_calls)
        return cooldowns

    def test_401_invalid_crumb_retries_with_exponential_cooldown(self):
        cooldowns = self._run_retry_case("401 Unauthorized: Invalid Crumb", 2, 3)
        self.assertEqual(cooldowns, [30, 60])

    def test_429_rate_limit_retries_with_exponential_cooldown(self):
        cooldowns = self._run_retry_case("Too Many Requests: 429 rate limited", 3, 4)
        self.assertEqual(cooldowns, [30, 60, 120])

    def test_permanent_no_data_error_is_not_retried(self):
        calls = []

        class EmptyTicker:
            def history(inner_self, **kwargs):
                calls.append(kwargs)
                raise ValueError("No data found, symbol may be delisted")

        fake_yf = types.ModuleType("yfinance")
        fake_yf.__path__ = []
        fake_yf.Ticker = lambda symbol: EmptyTicker()
        fake_exceptions = types.ModuleType("yfinance.exceptions")
        fake_exceptions.YFRateLimitError = type("YFRateLimitError", (Exception,), {})
        with (
            patch.dict(sys.modules, {"yfinance": fake_yf, "yfinance.exceptions": fake_exceptions}),
            patch("minervini_v2.data.yahoo_provider._extend_yahoo_cooldown"),
            patch("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown"),
        ):
            with self.assertRaisesRegex(ValueError, "after 1 attempts"):
                fetch_yahoo("TEST", auto_adjust=False)
        self.assertEqual(len(calls), 1)

    def test_old_yfinance_without_repair_parameter_uses_compatible_fallback(self):
        calls = []

        class OldTicker:
            def history(self, **kwargs):
                calls.append(kwargs)
                if "repair" in kwargs:
                    raise TypeError("unexpected keyword argument 'repair'")
                return self.history_frame

            history_frame = self.history

        fake_yf = types.ModuleType("yfinance")
        fake_yf.__path__ = []
        fake_yf.Ticker = lambda symbol: OldTicker()
        fake_exceptions = types.ModuleType("yfinance.exceptions")
        fake_exceptions.YFRateLimitError = type("YFRateLimitError", (Exception,), {})
        with patch.dict(sys.modules, {"yfinance": fake_yf, "yfinance.exceptions": fake_exceptions}):
            result = fetch_yahoo("TEST", auto_adjust=False)

        self.assertEqual(len(result), 2)
        self.assertEqual(len(calls), 2)
        self.assertIn("repair", calls[0])
        self.assertNotIn("repair", calls[1])


if __name__ == "__main__":
    unittest.main()
