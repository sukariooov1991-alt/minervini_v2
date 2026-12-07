"""
Stock evaluation and live-monitoring pipeline.
"""

from typing import Any, Dict, Optional
import logging
import time
import pandas as pd

logger = logging.getLogger("minervini_v2.scanner")

from .trend_template import check_trend_template
from .stage1 import find_prior_stage1_base, analyze_institutional_accumulation
from .vcp import analyze_vcp, vcp_path_passed
from .pullback import detect_pullback, pullback_path_passed
from .market_filter import check_market_regime
from .entry_alerts import LiveEntryAlertMonitor, calculate_entry_alert


def _setup_entry_candidates(
    symbol: str,
    stock_df: pd.DataFrame,
    vcp: Dict[str, Any],
    pullback,
) -> list[Dict[str, Any]]:
    """Build entry previews for every confirmed setup path."""
    candidates: list[Dict[str, Any]] = []

    if vcp_path_passed(vcp):
        contractions = vcp.get("contractions") or []
        final_contraction_low = (
            contractions[-1].get("low_price") if contractions else None
        )
        pivot_price = (vcp.get("pivot") or {}).get("price")
        candidates.append({
            "path": "VCP_PATH",
            "kwargs": {
                "setup_type": "VCP",
                "vcp_pivot_price": pivot_price,
                "vcp_stop_price": final_contraction_low,
            },
        })

    if (bool(pullback.get("resume_signal")) if isinstance(pullback, dict) else pullback_path_passed(pullback)):
        candidates.append({
            "path": "PULLBACK_PATH",
            "kwargs": {"setup_type": "PULLBACK"},
        })

    for candidate in candidates:
        try:
            alert = calculate_entry_alert(
                df=stock_df,
                symbol=symbol,
                **candidate["kwargs"],
            )
            candidate["entry_preview"] = alert.to_dict()
            candidate["plan_valid"] = bool(alert.valid_plan)
            candidate["rank"] = (
                int(candidate["plan_valid"]),
                int(alert.volume_confirmed),
                float(alert.reward_risk),
                -float(alert.stop_distance_pct),
            )
        except (ValueError, KeyError, TypeError) as exc:
            candidate["entry_preview"] = None
            candidate["plan_valid"] = False
            candidate["rank"] = (0, 0, 0.0, 0.0)
            candidate["entry_preview_error"] = str(exc)

    return candidates


def evaluate_stock(
    symbol: str,
    stock_df: pd.DataFrame,
    index_df: pd.DataFrame,
    breadth_pct: float = None,
    trend_template_override: Optional[Dict[str, Any]] = None,
    stage1_override: Optional[Dict[str, Any]] = None,
    market_session: Optional[str] = None,
) -> Dict[str, Any]:
    result = {
        "symbol": symbol,
        "stage": "UNKNOWN",
        "stage1": None,
        "trend_template": None,
        "institutional_accumulation": None,
        "vcp": None,
        "pullback": None,
        "market_filter": None,
        "setup_path": None,
        "setup_candidates": [],
        "entry_preview": None,
        "live_monitor_created": False,
        "reason": None,
    }

    started_at = time.perf_counter()
    logger.info("بدء تحليل السهم | الرمز: %s | عدد الشموع: %d", symbol, len(stock_df))
    print(f"[SCAN-DIAG] STOCK_START symbol={symbol} bars={len(stock_df)}", flush=True)

    stage_started = time.perf_counter()
    market = check_market_regime(index_df, breadth_pct=breadth_pct)
    result["market_filter"] = market
    logger.info(
        "انتهت مرحلة حالة السوق | الرمز: %s | المدة: %.3f ثانية",
        symbol, time.perf_counter() - stage_started,
    )

    # The initial daily qualification is retained during intraday monitoring.
    # A live quote must not make a previously qualified Stage 1/Stage 2 stock
    # disappear merely because an unfinished daily candle changes its values.
    stage1 = (
        dict(stage1_override)
        if stage1_override is not None
        else find_prior_stage1_base(stock_df)
    )
    result["stage1"] = stage1

    trend = (
        dict(trend_template_override)
        if trend_template_override is not None
        else check_trend_template(stock_df)
    )
    result["trend_template"] = trend

    # Stage 1 institutional-volume context. The calculation lives in stage1.py
    # and is attached to the Stage 1 result as diagnostic data only; it never
    # changes Stage 1 qualification, the 7/7 Trend Template, or card eligibility.
    try:
        accumulation = analyze_institutional_accumulation(stock_df)
    except (ValueError, KeyError, TypeError) as exc:
        accumulation = {
            "status": "INSUFFICIENT_DATA_OR_INVALID",
            "qualification_role": "diagnostic_only",
            "reason": str(exc),
        }
    stage1["institutional_accumulation"] = accumulation
    result["stage1"] = stage1
    # Keep the existing top-level field for backward-compatible card rendering.
    result["institutional_accumulation"] = accumulation

    # Run setup detectors for every manually searched symbol, even when the
    # Stage 1 / Trend Template gates fail. This is diagnostic-only information:
    # it does not promote an unqualified stock or make it eligible for live monitoring.
    try:
        regular_session = market_session is None or str(market_session).upper() == "REGULAR"
        vcp = analyze_vcp(stock_df, allow_breakout=regular_session)
    except (ValueError, KeyError, TypeError) as exc:
        vcp = {
            "is_vcp": False,
            "pattern_state": "INSUFFICIENT_DATA_OR_INVALID",
            "conditions": {},
            "reason": str(exc),
            "diagnostic_error": str(exc),
        }
    result["vcp"] = vcp

    try:
        regular_session = market_session is None or str(market_session).upper() == "REGULAR"
        pullback_result = detect_pullback(
            stock_df,
            allow_resume=regular_session,
        )
        pullback = pullback_result
        result["pullback"] = pullback_result.to_dict()
    except (ValueError, KeyError, TypeError) as exc:
        pullback = {
            "pullback_active": False,
            "resume_signal": False,
            "resume_reason": str(exc),
            "diagnostic_error": str(exc),
        }
        result["pullback"] = pullback

    if not trend.get("passed", False):
        result["stage"] = "TREND_TEMPLATE_FAILED"
        result["reason"] = (
            f"Stage 2 Trend Template score is "
            f"{trend.get('score')}/{trend.get('total_criteria', 7)}; "
            "all criteria are required."
        )
        result["diagnostic_only"] = True
        return result

    if not stage1.get("passed", False):
        result["stage"] = "STAGE1_NOT_CONFIRMED"
        result["reason"] = stage1.get(
            "reason",
            "No qualifying prior Stage 1 base was found.",
        )
        result["diagnostic_only"] = True
        return result

    logger.info(
        "DAILY_QUALIFICATION_PASSED | symbol=%s | stage1_base_date=%s | stage1_bars_ago=%s | stage2_score=%s",
        symbol,
        stage1.get("base_date"),
        stage1.get("bars_ago"),
        trend.get("score_text"),
    )
    result["stage"] = "WAITING"

    candidates = _setup_entry_candidates(
        symbol=symbol,
        stock_df=stock_df,
        vcp=vcp,
        pullback=pullback,
    )
    result["setup_candidates"] = [
        {
            "path": item["path"],
            "plan_valid": item.get("plan_valid", False),
            "entry_preview": item.get("entry_preview"),
            "entry_preview_error": item.get("entry_preview_error"),
        }
        for item in candidates
    ]

    if not candidates:
        result["stage"] = "WAITING"
        result["reason"] = (
            "Stage 1 base and Stage 2 Trend Template passed; "
            "waiting for either VCP or Pullback confirmation."
        )
        logger.info(
            "انتهى تحليل السهم | الرمز: %s | المرحلة: WAITING | المدة الكلية: %.3f ثانية",
            symbol, time.perf_counter() - started_at,
        )
        return result

    # A confirmed pattern is not an executable setup until its trade plan
    # also satisfies the user's 7% maximum-risk rule.
    valid_candidates = [
        candidate for candidate in candidates
        if candidate.get("plan_valid")
    ]
    if not valid_candidates:
        # Preserve the best invalid candidate as a preview so live monitoring
        # continues to recalculate the same setup type instead of silently
        # switching a Pullback candidate to the default VCP plan.
        preview_candidate = max(
            candidates,
            key=lambda item: item.get("rank", (0, 0, 0.0, 0.0)),
        )
        result["preview_setup_type"] = preview_candidate["kwargs"]["setup_type"]
        result["entry_preview"] = preview_candidate.get("entry_preview")
        result["stage"] = "WAITING"
        result["reason"] = (
            "VCP/Pullback pattern detected, but no trade plan currently "
            "passes the maximum 7% risk rule; continuing to monitor."
        )
        logger.info(
            "انتهى تحليل السهم | الرمز: %s | المرحلة: WAITING | لا توجد خطة دخول صالحة",
            symbol,
        )
        return result

    # When both paths are valid, prefer confirmed volume, then higher
    # reward/risk and tighter stop distance.
    selected = max(
        valid_candidates,
        key=lambda item: item.get("rank", (0, 0, 0.0, 0.0)),
    )
    result["setup_path"] = selected["path"]
    result["preview_setup_type"] = selected["kwargs"]["setup_type"]
    result["entry_preview"] = selected.get("entry_preview")
    result["stage"] = "READY_FOR_LIVE_MONITORING"

    if not market.get("market_favorable", False):
        result["market_warning"] = True
        result["reason"] = (
            "Setup confirmed; general market conditions are cautious. "
            "Market conditions are a warning, not an eligibility gate."
        )
    else:
        result["market_warning"] = False
        result["reason"] = None

    logger.info(
        "انتهى تحليل السهم | الرمز: %s | المرحلة: %s | المسار: %s | عدد المسارات: %d | مدة التحليل: %.3f ثانية",
        symbol,
        result["stage"],
        result["setup_path"],
        len(candidates),
        time.perf_counter() - started_at,
    )
    return result


def create_live_monitor(
    symbol: str,
    historical_df: pd.DataFrame,
    **entry_kwargs,
) -> LiveEntryAlertMonitor:
    return LiveEntryAlertMonitor(
        historical_df=historical_df,
        symbol=symbol,
        **entry_kwargs,
    )
