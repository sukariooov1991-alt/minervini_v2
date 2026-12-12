"""
Stock evaluation and live-monitoring pipeline.
"""

from typing import Any, Dict, Optional
import logging
import time
import pandas as pd

from .stage1 import evaluate_stage1_accumulation, analyze_institutional_accumulation
from .stage2 import check_stage2
from .vcp import analyze_vcp, vcp_path_passed
from .pullback import detect_pullback, pullback_path_passed
from .market_filter import check_market_regime
from .entry_alerts import LiveEntryAlertMonitor, calculate_entry_alert

logger = logging.getLogger("minervini_v2.scanner")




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
        except Exception as exc:
            logger.exception("ENTRY_PREVIEW_CALCULATION_FAILED | symbol=%s | path=%s", symbol, candidate["path"])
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
    completed_history_df: Optional[pd.DataFrame] = None,
    allow_completed_signal_confirmation: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate Stage 1 as context and Stage 2/Trend Template as one gate.

    Stage 1 is a historical consolidation classification, never a gate that
    suppresses Stage 2 evaluation or card visibility. Stage 2 and Trend
    Template are two compatibility names for the same seven-condition result.
    VCP and Pullback are evaluated only after that single gate passes.
    """
    result = {
        "symbol": symbol,
        "stage": "UNKNOWN",
        "stage1": None,
        "stage2": None,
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
    # Stage 1 is numerically classified using documented operational proxies;
    # its result is diagnostic and never gates Stage 2 or card visibility.
    stage_started = time.perf_counter()
    try:
        stage1 = (
            dict(stage1_override)
            if stage1_override is not None
            else evaluate_stage1_accumulation(stock_df)
        )
    except Exception as exc:
        # Stage 1 is diagnostic context only. Its failure must never suppress
        # the mandatory Stage 2 evaluation or hide the requested stock card.
        logger.exception("STAGE1_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        stage1 = {
            "available": False,
            "passed": None,
            "status": "DIAGNOSTIC_ERROR",
            "qualification_role": "diagnostic_only",
            "reason": str(exc),
        }
    result["stage1"] = stage1
    logger.info(
        "STAGE1_MINERVINI_CONTEXT | symbol=%s | available=%s | status=%s | elapsed_seconds=%.3f",
        symbol, stage1.get("available"), stage1.get("status"),
        time.perf_counter() - stage_started,
    )
    # Stage 2 is the single seven-condition Trend Template gate. The
    # compatibility trend_template field is an alias of this same result;
    # there is no second calculation or independent Stage 2 filter.
    stage_started = time.perf_counter()
    trend = (
        dict(trend_template_override)
        if trend_template_override is not None
        else check_stage2(stock_df)
    )
    result["stage2"] = dict(trend)
    # Both public keys intentionally reference the same result object. There
    # is one calculation and one mutable diagnostic payload, not two copies.
    stage2 = result["stage2"]
    result["trend_template"] = stage2
    logger.info(
        "STAGE2_TREND_TEMPLATE_RESULT | symbol=%s | passed=%s | score=%s/7 | elapsed_seconds=%.3f",
        symbol, trend.get("passed"), trend.get("score"),
        time.perf_counter() - stage_started,
    )
    # Weekly institutional-demand clues remain diagnostic and cannot alter
    # the seven-condition qualification result.
    try:
        accumulation = analyze_institutional_accumulation(
            completed_history_df if completed_history_df is not None else stock_df
        )
    except Exception as exc:
        logger.exception("INSTITUTIONAL_VOLUME_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        accumulation = {
            "status": "DIAGNOSTIC_ERROR",
            "qualification_role": "diagnostic_only",
            "reason": str(exc),
        }
    result["institutional_accumulation"] = accumulation
    result["stage2"]["institutional_accumulation"] = accumulation
    result["stage2"]["trend_template_passed"] = bool(trend.get("passed", False))
    result["stage2"]["trend_template_score"] = trend.get("score")
    result["stage2"]["trend_template_total"] = 7
    result["stage2"]["trend_template_reference"] = "The seven mandatory Stage 2 Trend Template conditions"

    if not trend.get("passed", False):
        result["stage"] = "TREND_TEMPLATE_FAILED"
        result["reason"] = (
            trend.get("reason") or "بيانات غير كافية لتأكيد شروط Trend Template السبعة."
            if trend.get("status") == "INSUFFICIENT_DATA"
            else (
                f"نتيجة Trend Template هي {trend.get('score')}/"
                f"{trend.get('total_criteria', 7)}؛ يجب اجتياز الشروط السبعة الموجودة."
            )
        )
        result["diagnostic_only"] = True
        logger.info("STOCK_FILTER_STOP | symbol=%s | stopped_at=TREND_TEMPLATE", symbol)
        return result

    logger.info(
        "DAILY_QUALIFICATION_PASSED | symbol=%s | stage1_context=%s | stage2=%s | trend_score=%s",
        symbol,
        stage1.get("status"),
        stage2.get("status"),
        trend.get("score_text"),
    )

    # After Trend Template qualification, evaluate the two entry paths.
    # Historical manual scans use completed daily candles, even when the
    # search is made after the exchange closes. Live monitors pass the actual
    # exchange session and therefore cannot confirm from a partial extended-
    # hours bar.
    regular_session = (
        market_session is None
        or str(market_session).upper() in {"REGULAR", "CLOSED"}
        if allow_completed_signal_confirmation is None
        else str(market_session).upper() == "REGULAR" or allow_completed_signal_confirmation
    )
    try:
        vcp = analyze_vcp(stock_df, allow_breakout=regular_session)
    except Exception as exc:
        logger.exception("VCP_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        vcp = {
            "is_vcp": False,
            "pattern_state": "DIAGNOSTIC_ERROR",
            "conditions": {},
            "reason": str(exc),
            "diagnostic_error": str(exc),
        }
    result["vcp"] = vcp

    try:
        pullback_result = detect_pullback(
            stock_df,
            allow_resume=regular_session,
        )
        pullback = pullback_result
        result["pullback"] = pullback_result.to_dict()
    except Exception as exc:
        logger.exception("PULLBACK_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        pullback = {
            "pullback_active": False,
            "resume_signal": False,
            "resume_reason": str(exc),
            "diagnostic_error": str(exc),
        }
        result["pullback"] = pullback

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
        result["reason"] = (
            "اجتاز السهم شروط Trend Template السبعة؛ "
            "بانتظار تأكيد أحد مساري VCP أو Pullback."
        )
    else:
        valid_candidates = [
            candidate for candidate in candidates if candidate.get("plan_valid")
        ]
        if not valid_candidates:
            preview_candidate = max(
                candidates,
                key=lambda item: item.get("rank", (0, 0, 0.0, 0.0)),
            )
            result["preview_setup_type"] = preview_candidate["kwargs"]["setup_type"]
            result["entry_preview"] = preview_candidate.get("entry_preview")
            result["reason"] = (
                "تم رصد VCP أو Pullback، لكن خطة الدخول الحالية لا تجتاز حد "
                "المخاطرة الأقصى الموجود (7%)؛ تستمر المراقبة."
            )
        else:
            selected = max(
                valid_candidates,
                key=lambda item: item.get("rank", (0, 0, 0.0, 0.0)),
            )
            result["setup_path"] = selected["path"]
            result["preview_setup_type"] = selected["kwargs"]["setup_type"]
            result["entry_preview"] = selected.get("entry_preview")
            result["stage"] = "READY_FOR_LIVE_MONITORING"

    # The general market filter remains contextual and warning-only; it is
    # not inserted as a stock qualification stage.
    try:
        market = check_market_regime(index_df, breadth_pct=breadth_pct)
    except Exception as exc:
        # Market context is warning-only; an index/breadth error cannot revoke
        # an otherwise confirmed VCP or Pullback setup.
        logger.exception("MARKET_CONTEXT_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        market = {
            "market_favorable": False,
            "available": False,
            "data_error": str(exc),
            "reasons": ["Market context unavailable; stock qualification is unchanged."],
        }
    result["market_filter"] = market
    if result["stage"] == "READY_FOR_LIVE_MONITORING":
        result["market_warning"] = not market.get("market_favorable", False)
        if result["market_warning"]:
            result["reason"] = (
                "تم تأكيد الإعداد، لكن حالة السوق العامة تستدعي الحذر. "
                "هذا تنبيه سياقي وليس شرطًا لمنع تأهل السهم."
            )
    else:
        result["market_warning"] = not market.get("market_favorable", False)

    logger.info(
        "انتهى تحليل السهم | الرمز: %s | المرحلة: %s | المسار: %s | المدة الكلية: %.3f ثانية",
        symbol, result["stage"], result["setup_path"],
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
