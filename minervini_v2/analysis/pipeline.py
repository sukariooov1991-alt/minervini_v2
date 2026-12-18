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
from .weinstein import analyze_weinstein_stages
from .fundamentals import evaluate_fundamentals
from minervini_v2.data.yahoo_provider import fetch_yahoo_quarterly_fundamentals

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
    stage2_override: Optional[Dict[str, Any]] = None,
    stage1_override: Optional[Dict[str, Any]] = None,
    market_session: Optional[str] = None,
    completed_history_df: Optional[pd.DataFrame] = None,
    allow_completed_signal_confirmation: Optional[bool] = None,
    quarterly_fundamentals: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Route Weinstein Stage 2 -> seven-rule Trend Template -> SEPA -> VCP or Pullback."""

    result = {
        "symbol": symbol,
        "stage": "UNKNOWN",
        "stage1": None,
        "stage2": None,
        "weinstein": None,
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
    # Weinstein Stage 1-4 is the first routing layer. The four reports are
    # always computed so the card can explain the stock's actual market stage.
    # Only a uniquely confirmed Weinstein Stage 2 advances to Minervini TT.
    try:
        weinstein = analyze_weinstein_stages(
            completed_history_df if completed_history_df is not None else stock_df,
            market_session=market_session,
        )
    except Exception as exc:
        logger.exception("WEINSTEIN_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        weinstein = {
            "stage": "UNAVAILABLE",
            "label": "بيانات Weinstein غير متاحة",
            "available": False,
            "is_confirmed": False,
            "qualification_role": "diagnostic_only",
            "stage_results": {},
            "reason": str(exc),
            "error": str(exc),
        }
    result["weinstein"] = weinstein
    logger.info(
        "WEINSTEIN_STAGE_RESULT | symbol=%s | stage=%s | confirmed=%s | weekly_bars=%s",
        symbol, weinstein.get("stage"), weinstein.get("is_confirmed"),
        weinstein.get("completed_weekly_bars"),
    )
    weinstein_stage2_passed = (
        weinstein.get("stage") == "STAGE_2"
        and weinstein.get("is_confirmed") is True
    )
    result["weinstein_gate_passed"] = bool(weinstein_stage2_passed)

    # Trend Template is evaluated only after Weinstein Stage 2. Its seven
    # conditions are unchanged; relative strength remains deliberately absent.
    stage_started = time.perf_counter()
    if weinstein_stage2_passed:
        stage2 = dict(stage2_override) if stage2_override is not None else check_stage2(stock_df)
    else:
        stage2 = {
            "passed": False, "score": None, "total_criteria": 7,
            "status": "SKIPPED_WEINSTEIN_GATE",
            "criteria": {}, "conditions": {}, "metrics": {},
            "reason": "لم يتأكد Weinstein Stage 2؛ لم يتم تشغيل Trend Template.",
            "qualification_role": "not_reached",
        }
    result["stage2"] = stage2
    logger.info(
        "STAGE2_RESULT | symbol=%s | passed=%s | score=%s/7 | elapsed_seconds=%.3f",
        symbol, stage2.get("passed"), stage2.get("score"),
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

    stage2_passed = bool(stage2.get("passed", False)) and weinstein_stage2_passed
    if not weinstein_stage2_passed:
        result["stage"] = "WEINSTEIN_NOT_STAGE2"
        result["reason"] = (
            weinstein.get("reason")
            or "السهم لم يتأكد ضمن Weinstein Stage 2؛ لم ينتقل إلى Trend Template."
        )
        result["diagnostic_only"] = True
    elif not stage2_passed:
        result["stage"] = "STAGE2_FAILED"
        result["reason"] = (
            stage2.get("reason") or
            ("بيانات غير كافية لتأكيد شروط Trend Template السبعة."
             if stage2.get("status") == "INSUFFICIENT_DATA"
             else f"نتيجة Trend Template هي {stage2.get('score')}/7؛ يجب اجتياز الشروط السبعة.")
        )
        result["diagnostic_only"] = True
    else:
        result["stage"] = "FUNDAMENTALS_PENDING"

    # SEPA fundamentals are fetched only after both technical gates pass.
    # A provider outage is visible as unavailable and never fabricates growth.
    fundamentals = None
    if stage2_passed:
        try:
            quarterly = quarterly_fundamentals
            if quarterly is None:
                quarterly = fetch_yahoo_quarterly_fundamentals(symbol)
            fundamentals = evaluate_fundamentals(quarterly)
        except Exception as exc:
            logger.warning("FUNDAMENTALS_UNAVAILABLE | symbol=%s | error=%s", symbol, exc)
            fundamentals = {
                "stage": "MINERVINI_FUNDAMENTALS", "available": False,
                "passed": False, "score": None, "conditions": {}, "metrics": {},
                "status": "UNAVAILABLE", "qualification_role": "qualification_gate",
                "reason": f"تعذر التحقق من بيانات الأرباح الفصلية الفعلية: {exc}",
                "error": str(exc),
            }
    else:
        fundamentals = {
            "stage": "MINERVINI_FUNDAMENTALS", "available": False,
            "passed": False, "score": None, "conditions": {}, "metrics": {},
            "status": "NOT_REACHED", "qualification_role": "not_reached",
            "reason": "لم تجتز المراحل التقنية السابقة؛ لم يتم تشغيل فلتر الأساسيات.",
        }
    result["fundamentals"] = fundamentals
    fundamentals_passed = bool(fundamentals.get("available") and fundamentals.get("passed"))
    result["fundamentals_gate_passed"] = fundamentals_passed
    if stage2_passed and not fundamentals_passed:
        result["stage"] = (
            "FUNDAMENTALS_FAILED" if fundamentals.get("available") is True
            else "FUNDAMENTALS_UNAVAILABLE"
        )
        result["reason"] = fundamentals.get("reason") or (
            "تعذر التحقق من بيانات الأساسيات الفصلية."
            if fundamentals.get("available") is not True
            else "لم يجتز السهم فلتر نمو EPS والمبيعات."
        )
        result["diagnostic_only"] = True
    elif fundamentals_passed:
        result["stage"] = "WAITING"

    # Evaluate VCP and Pullback independently for every visible stock.
    # They are separate entry paths; either one is sufficient after all
    # upstream gates. Their diagnostics are still shown when an earlier gate fails.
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

    candidates = (
        _setup_entry_candidates(
            symbol=symbol,
            stock_df=stock_df,
            vcp=vcp,
            pullback=pullback,
        )
        if stage2_passed and fundamentals_passed else []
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

    if stage2_passed and fundamentals_passed and not candidates:
        result["reason"] = (
            "اجتاز السهم شروط Stage 2 السبعة؛ "
            "بانتظار تأكيد أحد مساري VCP أو Pullback."
        )
    elif stage2_passed and fundamentals_passed:
        # A confirmed VCP/Pullback is a strategy result. The project's
        # risk cap may invalidate the trade plan, but must not erase the setup.
        selected = max(
            candidates,
            key=lambda item: item.get("rank", (0, 0, 0.0, 0.0)),
        )
        result["setup_path"] = selected["path"]
        result["preview_setup_type"] = selected["kwargs"]["setup_type"]
        result["entry_preview"] = selected.get("entry_preview")
        result["stage"] = "READY_FOR_LIVE_MONITORING"
        if not selected.get("plan_valid"):
            result["reason"] = (
                "تم تأكيد مسار الإعداد، لكن خطة المخاطرة الحالية غير صالحة؛ "
                "تُعرض كمعلومة منفصلة ولا تلغي تأكيد VCP أو Pullback."
            )

    # The general market filter remains contextual and warning-only; it is
    # not inserted as a stock qualification stage.
    try:
        market = check_market_regime(index_df, breadth_pct=breadth_pct)
    except Exception as exc:
        # Market context is warning-only; an index/breadth error cannot revoke
        # an otherwise confirmed VCP or Pullback setup.
        logger.exception("MARKET_CONTEXT_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        market = {
            "market_favorable": None,
            "available": False,
            "data_error": str(exc),
            "reasons": ["Market context unavailable; stock qualification is unchanged."],
        }
    result["market_filter"] = market
    if result["stage"] == "READY_FOR_LIVE_MONITORING":
        result["market_warning"] = market.get("market_favorable") is False
        if result["market_warning"]:
            result["reason"] = (
                "تم تأكيد الإعداد، لكن حالة السوق العامة تستدعي الحذر. "
                "هذا تنبيه سياقي وليس شرطًا لمنع تأهل السهم."
            )
    else:
        result["market_warning"] = market.get("market_favorable") is False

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
