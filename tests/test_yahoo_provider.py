import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.data.yahoo_provider import fetch_yahoo, _yahoo_symbol, _flatten_yahoo_columns


class YahooProviderTests(unittest.TestCase):
    def test_share_class_symbols_are_translated_for_yahoo(self):
        self.assertEqual(_yahoo_symbol("BRK.B"), "BRK-B")
        self.assertEqual(_yahoo_symbol("BF.B"), "BF-B")
        self.assertEqual(_yahoo_symbol("AAPL.US"), "AAPL")

    def test_download_defaults_to_unadjusted_prices_for_live_quote_consistency(self):
        frame = pd.DataFrame(
            {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5], "Volume": [100]},
            index=pd.to_datetime(["2026-11-30"]),
        )
        calls = []
        fake_yf = SimpleNamespace(download=lambda *args, **kwargs: (calls.append((args, kwargs)) or frame))
        with patch.dict(sys.modules, {"yfinance": fake_yf}):
            result = fetch_yahoo("AAPL")

        self.assertFalse(calls[0][1]["auto_adjust"])
        self.assertEqual(float(result["Close"].iloc[0]), 10.5)

    def test_multiindex_download_selects_requested_ticker(self):
        columns = pd.MultiIndex.from_product(
            [["Close", "High"], ["AAPL", "MSFT"]]
        )
        frame = pd.DataFrame([[100.0, 200.0, 101.0, 201.0]], columns=columns)
        flattened = _flatten_yahoo_columns(frame, "MSFT")
        self.assertEqual(list(flattened.columns), ["Close", "High"])
        self.assertEqual(float(flattened["Close"].iloc[0]), 200.0)


if __name__ == "__main__":
    unittest.main()
