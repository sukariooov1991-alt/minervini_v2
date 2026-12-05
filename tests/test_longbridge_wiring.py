import unittest

from minervini_v2.server import ScannerAppState
from minervini_v2.scanner import MinerviniScanner


class LongbridgeWiringTests(unittest.TestCase):
    def test_scanner_initializes_longbridge_provider(self):
        scanner = MinerviniScanner()
        try:
            self.assertIsNotNone(scanner.longbridge)
            self.assertTrue(callable(scanner.longbridge.on_alert))
            self.assertIs(scanner.longbridge.on_alert.__self__, scanner)
        finally:
            scanner.close()

    def test_server_installs_live_alert_and_quote_callbacks(self):
        state = ScannerAppState()
        try:
            self.assertTrue(callable(state.scanner.longbridge.on_alert))
            self.assertTrue(callable(state.scanner.longbridge.on_quote))
            self.assertIs(state.scanner.longbridge.on_quote.__self__, state)
        finally:
            state.close()


if __name__ == "__main__":
    unittest.main()
