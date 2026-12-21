"""
Stock evaluation and live-monitoring pipeline.
"""

from typing import Any, Dict, Optional
import logging
import time
import pandas as pd

from .accumulation import analyze_institutional_accumulation
from .trend_template import check_trend_template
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
    indicator_df: Optional[pd.DataFrame] = None,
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
                indicator_df=indicator_df if indicator_df is not None else stock_df,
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
    market_session: Optional[str] = None,
    completed_history_df: Optional[pd.DataFrame] = None,
    allow_completed_signal_confirmation: Optional[bool] = None,
    quarterly_fundamentals: Optional[pd.DataFrame] = None,
    allow_fundamentals_fetch: bool = True,
) -> Dict[str, Any]:
    """Route Weinstein Stage 2 -> seven-rule Trend Template -> SEPA -> VCP or Pullback."""

    result = {
        "symbol": symbol,
        "stage": "UNKNOWN",
        "trend_template": None,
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
    # Weinstein Stage 1-4 is the first routing layer. The four reports are
    # always computed so the card can explain the stock's actual market stage.
    # Only a uniquely confirmed Weinstein Stage 2 advances to Minervini TT.
    try:
        weinstein = analyze_weinstein_stages(
            completed_history_df if completed_history_df is not None else stock_df,
            market_session=market_session,
            benchmark_data=index_df,
        )
    except Exception as exc:
        logger.exception("WEINSTEIN_DIAGNOSTIC_FAILED | symbol=%s", symbol)
        weinstein = {
            "stage": "UNAVAILABLE",
            "label": "بيانات Weinstein غير متاحة",
            "available": False,
            "is_confirmed": False,
            "qualification_role": "qualification_gate",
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
        trend_template = dict(trend_template_override) if trend_template_override is not None else check_trend_template(stock_df)
    else:
        trend_template = {
            "passed": False, "score": None, "total_criteria": 7,
            "status": "SKIPPED_WEINSTEIN_GATE",
            "criteria": {}, "conditions": {}, "metrics": {},
            "reason": "لم يتأكد Weinstein Stage 2؛ لم يتم تشغيل Trend Template.",
            "qualification_role": "not_reached",
        }
    result["trend_template"] = trend_template
    logger.info(
        "TREND_TEMPLATE_RESULT | symbol=%s | passed=%s | score=%s/7 | elapsed_seconds=%.3f",
        symbol, trend_template.get("passed"), trend_template.get("score"),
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
    result["trend_template"]["institutional_accumulation"] = accumulation

    trend_template_passed = bool(trend_template.get("passed", False)) and weinstein_stage2_passed
    if not weinstein_stage2_passed:
        result["stage"] = "WEINSTEIN_NOT_STAGE2"
        result["reason"] = (
            weinstein.get("reason")
            or "السهم لم يتأكد ضمن Weinstein Stage 2؛ لم ينتقل إلى Trend Template."
        )
        result["diagnostic_only"] = True
    elif not trend_template_passed:
        result["stage"] = "TREND_TEMPLATE_FAILED"
        result["reason"] = (
            trend_template.get("reason") or
            ("بيانات غير كافية لتأكيد شروط Trend Template السبعة."
             if trend_template.get("status") == "INSUFFICIENT_DATA"
             else f"نتيجة Trend Template هي {trend_template.get('score')}/7؛ يجب اجتياز الشروط السبعة.")
        )
        result["diagnostic_only"] = True
    else:
        result["stage"] = "FUNDAMENTALS_PENDING"

    # SEPA fundamentals are fetched only after both technical gates pass.
    # A provider outage is visible as unavailable and never fabricates growth.
    fundamentals = None
    if trend_template_passed:
        try:
            quarterly = quarterly_fundamentals
            if quarterly is None:
                if not allow_fundamentals_fetch:
                    raise RuntimeError(
                        "Quarterly fundamentals are not loaded in the live path; "
                        "a background refresh is required."
                    )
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
    if trend_template_passed and not fundamentals_passed:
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

    # VCP and Pullback are the next qualification layer, not parallel
    # diagnostics for stocks that have not passed the preceding SEPA gates.
    # Keep explicit NOT_REACHED states so the card explains the sequence.
    if trend_template_passed and fundamentals_passed:
        if allow_completed_signal_confirmation is None:
            # Unknown session state is not proof that the daily candle is complete.
            signal_confirmation_allowed = (
                market_session is not None
                and str(market_session).upper() == "CLOSED"
            )
        else:
            signal_confirmation_allowed = bool(allow_completed_signal_confirmation)

        history_for_freshness = (
            completed_history_df if completed_history_df is not None else stock_df
        )
        history_attrs = getattr(history_for_freshness, "attrs", {}) or {}
        stale_sessions = int(history_attrs.get("stale_sessions", 0) or 0)
        history_is_stale = bool(history_attrs.get("data_stale")) or stale_sessions > 0
        if history_is_stale:
            stale_sessions = max(stale_sessions, 1)
            # A short stale-cache fallback is useful for display and monitoring,
            # but it must not create a new daily VCP/Pullback confirmation from
            # a session that Yahoo has not yet refreshed.
            signal_confirmation_allowed = False
            result["daily_signal_confirmation_blocked"] = True
            result["daily_signal_confirmation_block_reason"] = (
                f"Historical candles are {stale_sessions} trading session(s) stale; "
                "new VCP/Pullback signals remain diagnostic until data refreshes."
            )
        try:
            vcp = analyze_vcp(stock_df, allow_breakout=signal_confirmation_allowed)
        except Exception as exc:
            logger.exception("VCP_DIAGNOSTIC_FAILED | symbol=%s", symbol)
            vcp = {
                "is_vcp": False,
                "pattern_state": "DIAGNOSTIC_ERROR",
                "evaluated": True,
                "conditions": {},
                "reason": str(exc),
                "diagnostic_error": str(exc),
            }
        result["vcp"] = vcp

        try:
            pullback_result = detect_pullback(
                stock_df,
                allow_resume=signal_confirmation_allowed,
            )
            pullback = pullback_result
            result["pullback"] = pullback_result.to_dict()
            result["pullback"]["evaluated"] = True
        except Exception as exc:
            logger.exception("PULLBACK_DIAGNOSTIC_FAILED | symbol=%s", symbol)
            pullback = {
                "pullback_active": False,
                "resume_signal": False,
                "evaluated": True,
                "resume_reason": str(exc),
                "diagnostic_error": str(exc),
            }
            result["pullback"] = pullback
    else:
        vcp = {
            "is_vcp": False,
            "pattern_state": "NOT_REACHED",
            "evaluated": False,
            "qualification_role": "not_reached",
            "conditions": {},
            "reason": "لم يتم تشغيل VCP لأن المراحل السابقة لم تُجتز.",
        }
        pullback = {
            "pullback_active": False,
            "resume_signal": False,
            "evaluated": False,
            "status": "NOT_REACHED",
            "qualification_role": "not_reached",
            "reason": "لم يتم تشغيل Pullback لأن المراحل السابقة لم تُجتز.",
        }
        result["vcp"] = vcp
        result["pullback"] = pullback

    candidates = (
        _setup_entry_candidates(
            symbol=symbol,
            stock_df=stock_df,
            vcp=vcp,
            pullback=pullback,
            indicator_df=completed_history_df if completed_history_df is not None else stock_df,
        )
        if trend_template_passed and fundamentals_passed else []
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

    if trend_template_passed and fundamentals_passed and not candidates:
        result["reason"] = (
            "اجتاز السهم شروط Trend Template السبعة؛ "
            "بانتظار تأكيد أحد مساري VCP أو Pullback."
        )
    elif trend_template_passed and fundamentals_passed:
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
