import json
import os
import unittest
from unittest.mock import patch

from minervini_v2.ai.gemini_auditor import audit_symbol, is_configured as gemini_configured
from minervini_v2.ai.telegram_notifier import (
    build_candidate_message,
    send_message,
)


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class AIIntegrationTests(unittest.TestCase):
    def test_gemini_disabled_without_key(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(gemini_configured())
            self.assertEqual(
                audit_symbol("ABC", None, {})["status"],
                "NOT_CONFIGURED",
            )


    def test_gemini_uses_structured_response_and_flags_score_mismatch(self):
        response_payload = {
            "output_text": json.dumps({
                "status": "MATCH",
                "trend_template": {
                    "score": 6,
                    "passed": False,
                    "criteria": {},
                },
                "vcp": {"review_status": "UNABLE_TO_VERIFY", "observed_state": "UNKNOWN"},
                "pullback": {"review_status": "UNABLE_TO_VERIFY"},
                "discrepancies": [],
                "summary": "The independently calculated score differs.",
            })
        }
        candles = __import__("pandas").DataFrame(
            {
                "open": [10.0] * 252,
                "high": [11.0] * 252,
                "low": [9.0] * 252,
                "close": [10.0] * 252,
                "volume": [1000.0] * 252,
            },
            index=__import__("pandas").date_range("2025-01-01", periods=252),
        )
        scanner_result = {
            "stage": "WAITING",
            "trend_template": {"score": 7, "passed": True},
            "vcp": {},
            "pullback": {},
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True), patch(
            "minervini_v2.ai.gemini_auditor.urllib.request.urlopen",
            return_value=_FakeResponse(response_payload),
        ) as mocked:
            result = audit_symbol("ABC", candles, scanner_result)
            request = mocked.call_args.args[0]
            request_body = json.loads(request.data.decode("utf-8"))

        self.assertEqual(result["status"], "DISCREPANCY")
        self.assertIn("score differs", result["discrepancies"][0])
        self.assertIn("response_format", request_body)
        self.assertEqual(request.headers["X-goog-api-key"], "test-key")

    def test_telegram_message_contains_audit_status(self):
        message = build_candidate_message(
            "ABC",
            {
                "stage": "WAITING",
                "setup_path": None,
                "trend_template": {"score": 7, "score_text": "7/7"},
                "vcp": {"pattern_state": "VCP_FORMING"},
                "pullback": {"pullback_active": False},
            },
            {"status": "DISCREPANCY", "discrepancies": ["SMA50 differs"]},
        )
        self.assertIn("ABC", message)
        self.assertIn("7/7", message)
        self.assertIn("DISCREPANCY", message)
        self.assertIn("SMA50 differs", message)

    def test_telegram_is_noop_without_credentials(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(send_message("test"))

    def test_telegram_sends_to_bot_api(self):
        with patch.dict(os.environ, {
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "123",
        }, clear=True), patch(
            "minervini_v2.ai.telegram_notifier.urllib.request.urlopen",
            return_value=_FakeResponse({"ok": True}),
        ) as mocked:
            self.assertTrue(send_message("hello"))
            request = mocked.call_args.args[0]
            self.assertIn("/bottest-token/sendMessage", request.full_url)
            self.assertIn(b"chat_id=123", request.data)


if __name__ == "__main__":
    unittest.main()
