import json

import pandas as pd

from minervini_v2.ai import gemini_auditor


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_gemini_does_not_flag_stages_that_pipeline_did_not_evaluate(monkeypatch):
    model_audit = {
        "status": "MATCH",
        "stage2": {
            "score": 7,
            "passed": True,
            "criteria": {},
        },
        "vcp": {
            "review_status": "UNABLE_TO_VERIFY",
            "observed_state": "NO_VCP_DETECTED",
        },
        "pullback": {
            "review_status": "MATCH",
            "pullback_active": True,
            "resume_signal": True,
        },
        "discrepancies": [],
        "summary": "Independent review completed.",
    }
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_auditor, "_wait_for_request_slot", lambda: None)
    monkeypatch.setattr(
        gemini_auditor.urllib.request,
        "urlopen",
        lambda _request, timeout: _FakeResponse(
            {"output_text": json.dumps(model_audit)}
        ),
    )

    result = gemini_auditor.audit_symbol(
        "TEST",
        pd.DataFrame(),
        {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": False},
            "stage2": None,
            "vcp": None,
            "pullback": None,
        },
    )

    assert result["status"] == "UNABLE_TO_VERIFY"
    assert not any("differs" in item for item in result["discrepancies"])


def test_gemini_prompt_uses_same_20_session_sma200_rule_as_scanner():
    prompt = gemini_auditor._build_prompt("TEST", pd.DataFrame(), {})
    assert "20 trading bars earlier (the last 21 SMA200 values' first vs last)" in prompt
    assert "22 trading bars earlier" not in prompt



def test_gemini_prompt_matches_swing_based_vcp_and_seven_rule_template():
    prompt = gemini_auditor._build_prompt("TEST", pd.DataFrame(), {})
    assert "exactly these 7 rules" in prompt
    assert "1.25 * lowest low" in prompt
    assert "1.30 * lowest low" not in prompt
    assert "two to six contractions" in prompt
    assert "confirm swing highs and lows" in prompt.lower()
    assert "prior.tail(300)" in prompt
    assert "prior.tail(120)" not in prompt
    assert "1.4*v50" not in prompt


def test_gemini_payload_includes_latest_bar_plus_full_vcp_lookback():
    frame = pd.DataFrame(
        {
            "open": range(1, 351),
            "high": range(2, 352),
            "low": range(1, 351),
            "close": range(1, 351),
            "volume": [1000] * 350,
        },
        index=pd.bdate_range("2024-01-02", periods=350),
    )

    payload = gemini_auditor._bars_payload(frame)

    assert len(payload) == 301


def test_gemini_timeout_configuration_is_safe(monkeypatch):
    from minervini_v2.ai.gemini_auditor import _request_timeout_from_env

    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "not-a-number")
    assert _request_timeout_from_env() == 120.0
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "nan")
    assert _request_timeout_from_env() == 120.0
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "10")
    assert _request_timeout_from_env() == 30.0
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "45")
    assert _request_timeout_from_env() == 45.0



def test_gemini_non_boolean_stage2_criteria_cannot_be_reported_as_match(monkeypatch):
    model_audit = {
        "status": "MATCH",
        "stage2": {
            "score": 7,
            "passed": True,
            "criteria": {"rule_one": "true"},
        },
        "vcp": {
            "review_status": "MATCH",
            "observed_state": "NO_VCP_DETECTED",
        },
        "pullback": {
            "review_status": "MATCH",
            "pullback_active": False,
            "resume_signal": False,
        },
        "discrepancies": [],
        "summary": "Independent review completed.",
    }
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_auditor, "_wait_for_request_slot", lambda: None)
    monkeypatch.setattr(
        gemini_auditor.urllib.request,
        "urlopen",
        lambda _request, timeout: _FakeResponse(
            {"output_text": json.dumps(model_audit)}
        ),
    )

    result = gemini_auditor.audit_symbol(
        "TEST",
        pd.DataFrame(),
        {
            "stage": "WAITING",
            "stage2": {
                "score": 7,
                "passed": True,
                "criteria": {"rule_one": True},
            },
            "vcp": {"pattern_state": "NO_VCP_DETECTED"},
            "pullback": {"pullback_active": False, "resume_signal": False},
        },
    )

    assert result["status"] == "UNABLE_TO_VERIFY"
    assert any("non-boolean" in item for item in result["discrepancies"])
