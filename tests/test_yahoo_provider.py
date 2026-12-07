import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import pandas as pd

from minervini_v2.data import yahoo_provider
from minervini_v2.data.yahoo_provider import _yahoo_symbol


class YahooSymbolNormalizationTests(unittest.TestCase):
    def test_class_b_share_symbols_use_yahoo_dash_notation(self):
        self.assertEqual(_yahoo_symbol("BRK.B"), "BRK-B")
        self.assertEqual(_yahoo_symbol("BF.B"), "BF-B")
        self.assertEqual(_yahoo_symbol("brk.b"), "BRK-B")

    def test_401_invalid_crumb_retries_with_a_fresh_ticker_and_shared_cooldown(self):
        ticker_calls = []

        class FakeTicker:
            def history(self, **kwargs):
                if len(ticker_calls) < 3:
                    raise RuntimeError("HTTP 401 Invalid Crumb")
                return pd.DataFrame({"Close": [100.0]})

        def make_ticker(symbol):
            ticker_calls.append(symbol)
            return FakeTicker()

        fake_yfinance = ModuleType("yfinance")
        fake_yfinance.Ticker = make_ticker
        fake_exceptions = ModuleType("yfinance.exceptions")

        class FakeRateLimitError(Exception):
            pass

        fake_exceptions.YFRateLimitError = FakeRateLimitError
        with (
            patch.dict(
                sys.modules,
                {
                    "yfinance": fake_yfinance,
                    "yfinance.exceptions": fake_exceptions,
                },
            ),
            patch.object(yahoo_provider, "_extend_yahoo_cooldown") as cooldown,
        ):
            result = yahoo_provider.fetch_yahoo("AAPL")

        self.assertEqual(len(ticker_calls), 3)
        self.assertEqual(ticker_calls, ["AAPL", "AAPL", "AAPL"])
        self.assertEqual(result["Close"].iloc[0], 100.0)
        self.assertEqual(cooldown.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in cooldown.call_args_list],
            [30, 60],
        )

    def test_normal_symbols_are_not_modified(self):
        self.assertEqual(_yahoo_symbol("AAPL"), "AAPL")
        self.assertEqual(_yahoo_symbol("MSFT"), "MSFT")


if __name__ == "__main__":
    unittest.main()
