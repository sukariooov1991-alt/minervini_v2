import unittest

from minervini_v2.data.sp500_symbols import SP500_SYMBOLS


class StockUniverseIntegrityTests(unittest.TestCase):
    def test_universe_contains_unique_nonempty_symbols(self):
        self.assertGreater(len(SP500_SYMBOLS), 500)
        self.assertEqual(len(SP500_SYMBOLS), len(set(SP500_SYMBOLS)))
        self.assertTrue(all(isinstance(symbol, str) and symbol.strip() for symbol in SP500_SYMBOLS))

    def test_recently_added_listings_are_included(self):
        self.assertIn("SPCX", SP500_SYMBOLS)
        self.assertIn("ANT", SP500_SYMBOLS)


if __name__ == "__main__":
    unittest.main()
