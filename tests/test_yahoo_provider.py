import unittest

from minervini_v2.data.yahoo_provider import YahooFinanceProvider


class YahooSymbolNormalizationTests(unittest.TestCase):
    def test_class_b_share_symbols_use_yahoo_dash_notation(self):
        self.assertEqual(YahooFinanceProvider._yahoo_symbol("BRK.B"), "BRK-B")
        self.assertEqual(YahooFinanceProvider._yahoo_symbol("BF.B"), "BF-B")
        self.assertEqual(YahooFinanceProvider._yahoo_symbol("brk.b"), "BRK-B")

    def test_normal_symbols_are_not_modified(self):
        self.assertEqual(YahooFinanceProvider._yahoo_symbol("AAPL"), "AAPL")
        self.assertEqual(YahooFinanceProvider._yahoo_symbol("MSFT"), "MSFT")


if __name__ == "__main__":
    unittest.main()
