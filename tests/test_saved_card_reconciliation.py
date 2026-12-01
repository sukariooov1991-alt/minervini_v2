import unittest

from minervini_v2.scanner import MinerviniScanner


class SavedCardReconciliationTests(unittest.TestCase):
    def test_completed_scan_removes_cards_for_symbols_no_longer_eligible(self):
        scanner = MinerviniScanner()
        scanner.results = {
            "AAPL": {"stage": "WAITING"},
            "MSFT": {"stage": "TREND_TEMPLATE_FAILED"},
        }
        scanner._saved_cards = {
            "AAPL": {"symbol": "AAPL"},
            "MSFT": {"symbol": "MSFT"},
            "OLD": {"symbol": "OLD"},
        }
        scanner._card_order = ["AAPL", "MSFT", "OLD"]

        scanner._reconcile_saved_cards()

        self.assertEqual(scanner._saved_cards, {"AAPL": {"symbol": "AAPL"}})
        self.assertEqual(scanner._card_order, ["AAPL"])
        scanner.close()


if __name__ == "__main__":
    unittest.main()
