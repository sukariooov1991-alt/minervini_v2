import sys
import types
import unittest
from unittest.mock import patch

import pandas as pd

from minervini_v2.data.yahoo_provider import fetch_yahoo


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
        self.assertFalse(calls[0]["actions"])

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
