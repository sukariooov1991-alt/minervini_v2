"""Independent Gemini review of Minervini scanner results.

This module is deliberately optional: it uses only the Python standard library,
never changes scanner decisions, and reports API failures as audit results.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("minervini_v2.ai.gemini")

# Gemini free-tier quota: send at most five API requests, then pause for a
# full minute. Retries also consume quota and therefore pass through this gate.
_REQUESTS_PER_BATCH = 5
_BATCH_INTERVAL_SECONDS = 60.0
# Gemini can take longer than a typical short HTTP request because the audit
# includes 300 prior daily candles plus the latest candle for independent review.
def _request_timeout_from_env() -> float:
    raw = os.getenv("GEMINI_TIMEOUT_SECONDS", "120")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        logger.warning("Invalid GEMINI_TIMEOUT_SECONDS=%r; using 120 seconds", raw)
        return 120.0
    if not math.isfinite(value):
        logger.warning("Non-finite GEMINI_TIMEOUT_SECONDS=%r; using 120 seconds", raw)
        return 120.0
    return max(30.0, value)


_REQUEST_TIMEOUT_SECONDS = _request_timeout_from_env()
_MAX_REQUEST_ATTEMPTS = 3
_request_lock = threading.Lock()
_batch_started_at = 0.0
_requests_in_batch = 0


def _wait_for_request_slot() -> None:
    """Allow five requests per minute in batches, serialized across threads."""
    global _batch_started_at, _requests_in_batch
    with _request_lock:
        now = time.monotonic()
        if _requests_in_batch >= _REQUESTS_PER_BATCH:
            delay = max(0.0, _batch_started_at + _BATCH_INTERVAL_SECONDS - now)
            if delay:
                logger.info(
                    "Gemini batch limit reached (%d requests); waiting %.1f seconds",
                    _REQUESTS_PER_BATCH, delay,
                )
                time.sleep(delay)
            _batch_started_at = time.monotonic()
            _requests_in_batch = 0
        elif _requests_in_batch == 0:
            _batch_started_at = now
        _requests_in_batch += 1


def _retry_delay_seconds(detail: str, headers=None, fallback: float = 60.0) -> float:
    """Honor Retry-After when present, otherwise parse Google's retry hint."""
    if headers is not None:
        value = headers.get("Retry-After")
        if value:
            try:
                return max(1.0, float(value))
            except (TypeError, ValueError):
                pass
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", detail, re.IGNORECASE)
    return max(1.0, float(match.group(1))) if match else fallback


def is_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (ValueError, TypeError):
            pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _bars_payload(stock_df) -> list[list[Any]]:
    if stock_df is None or stock_df.empty:
        return []
    columns = ("open", "high", "low", "close", "volume")
    missing = [name for name in columns if name not in stock_df.columns]
    if missing:
        raise ValueError(f"OHLCV data is missing columns: {missing}")
    rows = []
    for index, row in stock_df.tail(450).iterrows():
        values = [float(row[name]) for name in columns]
        if not all(math.isfinite(value) for value in values):
            continue
        rows.append([str(index.date() if hasattr(index, "date") else index)] + values)
    return rows


def _build_prompt(symbol: str, stock_df, scanner_result: dict) -> str:
    weinstein = scanner_result.get("weinstein") or {}
    trend_template = scanner_result.get("trend_template") or {}
    fundamentals = scanner_result.get("fundamentals") or {}
    vcp = scanner_result.get("vcp") or {}
    pullback = scanner_result.get("pullback") or {}
    payload = {
        "symbol": symbol,
        "candles_oldest_to_newest": _bars_payload(stock_df),
        "scanner_result_to_audit": {
            "strategy": scanner_result.get("strategy", "MINERVINI"),
            "stage": scanner_result.get("stage"),
            "setup_path": scanner_result.get("setup_path"),
            "weinstein": weinstein,
            "trend_template": trend_template,
            "fundamentals": fundamentals,
            "vcp": vcp,
            "pullback": pullback,
        },
    }
    instructions = """
You are an independent quality auditor for a stock scanner. Do not give trading
advice and do not assume the scanner is correct. Recalculate what you can from
the supplied daily OHLCV candles (oldest to newest), then compare your results
with scanner_result_to_audit. Do not invent missing values. If you cannot
reliably reproduce a complex pattern from the available specification, mark
that section UNABLE_TO_VERIFY rather than guessing.

AUDIT SCOPE: independently review the seven-rule Minervini Trend Template, VCP, and Pullback.
Weinstein is an independent alternative strategy, not an upstream gate for Minervini. In Minervini mode, reported quarterly EPS growth is the only fundamentals qualification condition; revenue and sales growth are not gates. Do not claim to independently verify reported EPS from daily OHLCV candles. The Trend Template is a separate seven-rule filter. Never add Relative Strength as an eighth rule.

Apply the user's selected seven-rule Trend Template subset below. The original book lists an eighth relative-strength rule, intentionally excluded by the user; do not add it:
1. latest close > SMA150 and > SMA200
2. SMA150 > SMA200
3. SMA200 latest > SMA200 value 21 trading bars earlier (the last 22 SMA200 values' first vs last); a flat or falling SMA200 fails
4. SMA50 > SMA150 and > SMA200
5. latest close > SMA50
6. latest close >= 1.30 * lowest low in the latest 252 bars
7. latest close >= 0.75 * highest high in the latest 252 bars
All moving averages are simple rolling means of daily closes. Report each
criterion as true/false and report the numeric SMA/price/52-week levels. If
there are fewer than 252 valid candles, say INSUFFICIENT_DATA.

VCP review: independently reproduce the current swing-contraction detector. Set prior = all bars except the latest bar, then use prior.tail(300). Confirm swing highs and lows only when the candidate is the unique highest High or lowest Low within a window of two bars before and two bars after it. For each consecutive pair of confirmed swing highs, select the lowest confirmed swing low strictly between them. A contraction is the move from the first swing high to that intervening low; depth_pct = (high_price - low_price) / high_price * 100. From the most recent contractions, select the longest suffix of two to six contractions whose depths strictly decrease from left to right. For each contraction, average Volume from its high bar through its low bar. Volume dry-up passes only when the final contraction's average volume is below both the first contraction's average volume and the average Volume of prior.tail(50). Report whether every successive contraction average declines as supporting diagnostic evidence, but do not require strict monotonic decline. Pivot is the highest High after the final contraction low through the end of prior. Latest Close must be above SMA50. The near condition means latest Close is at or above the final contraction low and at or below the pivot. Breakout requires latest Close > pivot AND latest Volume / prior 50-bar average >= the configured breakout volume multiple in scanner_result_to_audit.vcp.breakout.volume_multiple_required (use 1.5 only if that field is absent). Confirm is_vcp only when contract, dry, above, and breakout all pass; the near condition describes the waiting state and is not required once price has broken above the pivot. Use VCP_WAITING_BREAKOUT both when price is between the final contraction low and pivot and when price is above pivot but breakout volume is not confirmed; use VCP_BREAKOUT only when all breakout conditions pass. Otherwise use VCP_FORMING or NO_VCP_DETECTED consistently. If the confirmed swing sequence cannot be reproduced reliably, mark VCP UNABLE_TO_VERIFY.

PULLBACK review: independently recompute the user's five reference conditions from the daily OHLCV series:
1. Pullback depth = (highest High in the 20 bars before the latest bar - latest Low) / highest High * 100; it must be between 3% and 12%, inclusive.
2. Latest Low must be within 2% of EMA21 or SMA50, and latest Close must be >= 99% of SMA50. EMA21 uses an exponential moving average with span 21; SMA50 is a simple rolling mean.
3. Average volume of the prior three bars (exclude the latest bar) must be strictly below 85% of the average volume of the prior 50 bars (also exclude the latest bar).
4. Latest Close must be above both latest Open and the previous bar's High.
5. Latest volume must be strictly greater than 1.4 times the prior 50-bar average.
All five conditions are required for resume_signal. Do not add ATR contraction, swing-support zones, a separate pullback-duration rule, or an SMA10/SMA20 test. Return pullback_active for the first three conditions and resume_signal only when all five pass. If data is insufficient, mark UNABLE_TO_VERIFY. Use the exact Trend Template criterion keys supplied by scanner_result_to_audit.trend_template.criteria.

Return a concise JSON object only. status must be MATCH, DISCREPANCY, or
UNABLE_TO_VERIFY. Include trend_template with score, passed, and a criteria
object; vcp with review_status and observed_state; pullback with review_status
and pullback_active/resume_signal; discrepancies as an array of concise strings;
summary as one short paragraph. A difference is a discrepancy, not proof that
the scanner is wrong. This is an audit hint requiring human/code verification.
"""
    return instructions + "\n\nINPUT_JSON:\n" + json.dumps(
        _json_safe(payload), ensure_ascii=False, separators=(",", ":")
    )


def _extract_output_text(response: dict) -> str:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    chunks = []
    for step in response.get("steps", []) or []:
        if step.get("type") != "model_output":
            continue
        for part in step.get("content", []) or []:
            if part.get("type") == "text" and part.get("text"):
                chunks.append(part["text"])
    if chunks:
        return "\n".join(chunks).strip()
    raise ValueError("Gemini response did not contain output text")


def _build_interaction_request_body(
    model: str,
    prompt: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Build the documented Gemini Interactions structured-output request."""
    return {
        "model": model,
        "input": prompt,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        },
    }


def audit_symbol(symbol: str, stock_df, scanner_result: dict) -> dict:
    """Ask Gemini for an independent review; never raise into the scan worker."""
    if not is_configured():
        return {"status": "NOT_CONFIGURED", "summary": "GEMINI_API_KEY is not configured."}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["MATCH", "DISCREPANCY", "UNABLE_TO_VERIFY"]},
            "trend_template": {
                "type": "object",
                "properties": {
                    "score": {"type": "integer"},
                    "passed": {"type": "boolean"},
                    "criteria": {"type": "object"},
                    "metrics": {"type": "object"},
                },
                "required": ["score", "passed", "criteria"],
            },
            "vcp": {
                "type": "object",
                "properties": {
                    "review_status": {"type": "string"},
                    "observed_state": {"type": "string"},
                },
            },
            "pullback": {
                "type": "object",
                "properties": {
                    "review_status": {"type": "string"},
                    "pullback_active": {"type": "boolean"},
                    "resume_signal": {"type": "boolean"},
                },
            },
            "discrepancies": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"},
        },
        "required": ["status", "trend_template", "vcp", "pullback", "discrepancies", "summary"],
    }
    body = _build_interaction_request_body(
        model,
        _build_prompt(symbol, stock_df, scanner_result),
        schema,
    )
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        response_data = None
        for attempt in range(_MAX_REQUEST_ATTEMPTS):
            _wait_for_request_slot()
            try:
                with urllib.request.urlopen(
                    request, timeout=_REQUEST_TIMEOUT_SECONDS
                ) as response:
                    response_data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as http_exc:
                detail = http_exc.read().decode("utf-8", errors="replace")[:1000]
                if http_exc.code not in (429, 503) or attempt >= _MAX_REQUEST_ATTEMPTS - 1:
                    raise
                fallback = 60.0 if http_exc.code == 429 else min(30.0, 5.0 * (2 ** attempt))
                retry_after = _retry_delay_seconds(detail, http_exc.headers, fallback=fallback)
                logger.warning(
                    "Gemini HTTP %d for %s; retrying in %.1f seconds (attempt %d/%d)",
                    http_exc.code, symbol, retry_after, attempt + 1, _MAX_REQUEST_ATTEMPTS,
                )
                time.sleep(retry_after)
            except (TimeoutError, socket.timeout) as timeout_exc:
                if attempt >= _MAX_REQUEST_ATTEMPTS - 1:
                    raise
                retry_delay = 5.0 * (2 ** attempt)
                logger.warning(
                    "Gemini request timed out for %s after %.0f seconds; retrying in %.1f seconds (attempt %d/%d): %s",
                    symbol, _REQUEST_TIMEOUT_SECONDS, retry_delay,
                    attempt + 1, _MAX_REQUEST_ATTEMPTS, timeout_exc,
                )
                time.sleep(retry_delay)
            except urllib.error.URLError as url_exc:
                # urllib wraps some socket timeouts in URLError; retry only
                # those transient timeout failures, not DNS/TLS/config errors.
                if not isinstance(url_exc.reason, (TimeoutError, socket.timeout)) or attempt >= _MAX_REQUEST_ATTEMPTS - 1:
                    raise
                retry_delay = 5.0 * (2 ** attempt)
                logger.warning(
                    "Gemini connection timed out for %s; retrying in %.1f seconds (attempt %d/%d)",
                    symbol, retry_delay, attempt + 1, _MAX_REQUEST_ATTEMPTS,
                )
                time.sleep(retry_delay)
        if response_data is None:
            raise RuntimeError("Gemini request did not return a response")
        audit = json.loads(_extract_output_text(response_data))
        audit["model"] = model
        audit["checked_at"] = datetime.now(timezone.utc).isoformat()
        audit["scope"] = [
            "Minervini Trend Template",
            "VCP",
            "Pullback",
        ]
        audit["not_independently_verified"] = [
            "Weinstein four-stage classification",
            "Quarterly EPS growth (scanner-supplied reported data; not independently auditable from OHLCV)",
        ]
        audit["status"] = audit.get("status", "UNABLE_TO_VERIFY")

        # Deterministic guardrails: flag a direct 7/7 mismatch even if the
        # language model incorrectly labels the overall result as a match.
        expected_trend_template = scanner_result.get("trend_template") or {}
        gemini_trend_template = audit.get("trend_template") or {}
        expected_score = expected_trend_template.get("score")
        actual_score = gemini_trend_template.get("score")
        if expected_score is not None:
            if isinstance(actual_score, bool) or not isinstance(actual_score, int):
                if audit.get("status") == "MATCH":
                    audit["status"] = "UNABLE_TO_VERIFY"
                    audit.setdefault("discrepancies", []).append(
                        "Gemini did not return a numeric integer Trend Template score."
                    )
            elif int(expected_score) != actual_score:
                audit["status"] = "DISCREPANCY"
                audit.setdefault("discrepancies", []).append(
                    f"Trend Template score differs: scanner={expected_score}/7, Gemini={actual_score}/7."
                )
        # The pipeline evaluates VCP and Pullback diagnostics for every visible
        # card; only activation of an entry candidate is gated by upstream stages.
        # Compare any diagnostic outputs that are actually present.
        expected_pass = bool(expected_trend_template.get("passed"))
        actual_pass = gemini_trend_template.get("passed")
        if expected_trend_template and isinstance(actual_pass, bool) and actual_pass != expected_pass:
            audit["status"] = "DISCREPANCY"
            audit.setdefault("discrepancies", []).append("Trend Template pass/fail result differs.")
        elif expected_trend_template and not isinstance(actual_pass, bool) and audit.get("status") == "MATCH":
            audit["status"] = "UNABLE_TO_VERIFY"
            audit.setdefault("discrepancies", []).append(
                "Gemini did not return a boolean Trend Template pass/fail result."
            )

        expected_criteria = expected_trend_template.get("criteria") or {}
        actual_criteria = gemini_trend_template.get("criteria") or {}
        missing_criteria = [
            key for key in expected_criteria
            if key not in actual_criteria
        ]
        invalid_criteria = [
            key for key in expected_criteria
            if key in actual_criteria and not isinstance(actual_criteria[key], bool)
        ]
        mismatched_criteria = [
            key for key, expected in expected_criteria.items()
            if key in actual_criteria
            and isinstance(actual_criteria[key], bool)
            and actual_criteria[key] != bool(expected)
        ]
        if mismatched_criteria:
            audit["status"] = "DISCREPANCY"
            audit.setdefault("discrepancies", []).append(
                "Trend Template criteria differ: " + ", ".join(mismatched_criteria)
            )
        elif (missing_criteria or invalid_criteria) and audit.get("status") == "MATCH":
            audit["status"] = "UNABLE_TO_VERIFY"
            details = []
            if missing_criteria:
                details.append("missing: " + ", ".join(missing_criteria))
            if invalid_criteria:
                details.append("non-boolean: " + ", ".join(invalid_criteria))
            audit.setdefault("discrepancies", []).append(
                "Gemini did not return valid boolean values for every Trend Template criterion (" 
                + "; ".join(details) + ")."
            )

        expected_pullback = scanner_result.get("pullback") or {}
        actual_pullback = audit.get("pullback") or {}
        pullback_evaluated = all(
            field in expected_pullback
            for field in ("pullback_active", "resume_signal")
        )
        if actual_pullback.get("review_status") != "UNABLE_TO_VERIFY":
            for field in ("pullback_active", "resume_signal"):
                # Pullback diagnostics are evaluated for every visible card; an
                # eligible setup still requires all upstream gates to pass.
                if field not in expected_pullback:
                    continue
                actual_value = actual_pullback.get(field)
                if (
                    isinstance(actual_value, bool)
                    and actual_value != bool(expected_pullback.get(field))
                ):
                    audit["status"] = "DISCREPANCY"
                    audit.setdefault("discrepancies", []).append(
                        f"Pullback {field} differs from scanner result."
                    )

        expected_vcp_state = (scanner_result.get("vcp") or {}).get("pattern_state")
        actual_vcp = audit.get("vcp") or {}
        actual_vcp_state = actual_vcp.get("observed_state")
        if (
            expected_vcp_state
            and actual_vcp_state
            and actual_vcp_state != expected_vcp_state
            and actual_vcp.get("review_status") != "UNABLE_TO_VERIFY"
        ):
            audit["status"] = "DISCREPANCY"
            audit.setdefault("discrepancies", []).append(
                f"VCP state differs: scanner={expected_vcp_state}, Gemini={actual_vcp_state}."
            )

        trend_template_evaluated = bool(expected_trend_template.get("criteria"))
        vcp_verified = (
            expected_vcp_state is not None
            and actual_vcp_state is not None
            and actual_vcp.get("review_status") != "UNABLE_TO_VERIFY"
        )
        pullback_verified = (
            pullback_evaluated
            and actual_pullback.get("review_status") != "UNABLE_TO_VERIFY"
            and all(
                isinstance(actual_pullback.get(field), bool)
                for field in ("pullback_active", "resume_signal")
            )
        )
        if (
            audit.get("status") == "MATCH"
            and not (trend_template_evaluated and vcp_verified and pullback_verified)
        ):
            audit["status"] = "UNABLE_TO_VERIFY"
            audit.setdefault("discrepancies", []).append(
                "The scanner stopped before every setup stage was evaluated; a full scanner-to-Gemini match cannot be confirmed."
            )
        return audit
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        logger.warning("Gemini audit HTTP error for %s: %s (%s)", symbol, exc.code, detail)
        return {"status": "ERROR", "summary": f"Gemini API returned HTTP {exc.code}."}
    except Exception as exc:
        logger.warning("Gemini audit failed for %s: %s", symbol, exc)
        return {"status": "ERROR", "summary": f"Gemini audit failed: {type(exc).__name__}."}
