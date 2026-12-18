import unittest

from minervini_v2.scanner import _restore_confirmed_setup_for_monitoring


class ConfirmedSetupPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.confirmed = {
            "setup_path": "PULLBACK_PATH",
            "setup_candidates": [{"path": "PULLBACK_PATH"}],
            "entry_preview": {"pivot_price": 50.0, "stop_loss": 47.0},
            "fundamentals": {"available": True, "passed": True},
        }

    def test_confirmed_setup_survives_regular_session_waiting_recheck(self):
        result = {"stage": "WAITING"}
        self.assertTrue(
            _restore_confirmed_setup_for_monitoring(result, self.confirmed, "REGULAR")
        )
        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertEqual(result["setup_path"], "PULLBACK_PATH")
        self.assertEqual(result["entry_preview"]["pivot_price"], 50.0)

    def test_confirmed_fundamentals_survive_temporary_provider_unavailability(self):
        result = {"stage": "FUNDAMENTALS_UNAVAILABLE"}
        self.assertTrue(
            _restore_confirmed_setup_for_monitoring(result, self.confirmed, "REGULAR")
        )
        self.assertEqual(result["stage"], "READY_FOR_LIVE_MONITORING")
        self.assertTrue(result["fundamentals_gate_passed"])

    def test_weinstein_gate_failure_does_not_retain_an_old_setup(self):
        result = {"stage": "WEINSTEIN_NOT_STAGE2"}
        self.assertFalse(
            _restore_confirmed_setup_for_monitoring(result, self.confirmed, "REGULAR")
        )
        self.assertNotIn("setup_path", result)


if __name__ == "__main__":
    unittest.main()
