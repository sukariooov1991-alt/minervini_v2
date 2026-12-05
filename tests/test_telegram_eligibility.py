import unittest
from unittest.mock import patch

from minervini_v2.server import ScannerAppState


class TelegramEligibilityTests(unittest.TestCase):
    def _run_service(self, stage):
        state = ScannerAppState()
        try:
            state.scanner.results["TEST"] = {
                "symbol": "TEST",
                "stage": stage,
                "reason": "diagnostic",
            }
            state.scanner._card_order = ["TEST"]
            with (
                patch("minervini_v2.server.gemini_is_configured", return_value=False),
                patch("minervini_v2.server.telegram_is_configured", return_value=True),
                patch("minervini_v2.server.send_candidate_notification") as send,
            ):
                state._run_symbol_services("TEST")
                return send.call_count
        finally:
            state.close()

    def test_diagnostic_only_result_does_not_send_qualified_candidate_alert(self):
        self.assertEqual(self._run_service("TREND_TEMPLATE_FAILED"), 0)
        self.assertEqual(self._run_service("STAGE1_NOT_CONFIRMED"), 0)
        self.assertEqual(self._run_service("DATA_ERROR"), 0)

    def test_qualified_waiting_and_ready_results_can_send_alerts(self):
        self.assertEqual(self._run_service("WAITING"), 1)
        self.assertEqual(self._run_service("READY_FOR_LIVE_MONITORING"), 1)

    def test_inactive_symbol_ai_result_is_ignored(self):
        state = ScannerAppState()
        try:
            state.scanner.results["OLD"] = {
                "symbol": "OLD",
                "stage": "WAITING",
                "reason": "old result",
            }
            state.scanner._card_order = ["NEW"]
            with (
                patch("minervini_v2.server.gemini_is_configured", return_value=False),
                patch("minervini_v2.server.telegram_is_configured", return_value=True),
                patch("minervini_v2.server.send_candidate_notification") as send,
                patch.object(state, "_publish_symbol_update") as publish,
            ):
                state._run_symbol_services("OLD")
                send.assert_not_called()
                publish.assert_not_called()
                self.assertNotIn("gemini_audit", state.scanner.results["OLD"])
        finally:
            state.close()


if __name__ == "__main__":
    unittest.main()
