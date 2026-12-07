"""
Stock evaluation and live-monitoring pipeline.
"""

from typing import Any, Dict, Optional
import logging
import time
import pandas as pd

logger = logging.getLogger("minervini_v2.scanner")

from .trend_template import check_trend_template
from .stage1 import evaluate_stage1_accumulation
from .stage2 import check_stage2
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
    stage2_override: Optional[Dict[str, Any]] = None,
    market_session: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the stock filters in their strategy order.

    Stage 1 accumulation/base -> Stage 2 advance -> seven-rule Trend Template
    -> VCP/Pullback. The general market assessment remains warning-only.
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
    print(f"[SCAN-DIAG] STOCK_START symbol={symbol} bars={len(stock_df)}", flush=True)

    # 1) Stage 1: the existing base detector plus the existing institutional
    # accumulation analysis. Both must pass; no new numeric threshold is added.
    stage_started = time.perf_counter()
    stage1 = (
        dict(stage1_override)
        if stage1_override is not None
        else evaluate_stage1_accumulation(stock_df)
    )
    result["stage1"] = stage1
    accumulation = stage1.get("institutional_accumulation") or {}
    result["institutional_accumulation"] = accumulation
    logger.info(
        "STAGE1_ACCUMULATION_RESULT | symbol=%s | passed=%s | base_status=%s | accumulation_status=%s | elapsed_seconds=%.3f",
        symbol, stage1.get("passed"), stage1.get("status"),
        accumulation.get("status"), time.perf_counter() - stage_started,
    )
    if not stage1.get("passed", False):
        result["stage"] = "STAGE1_NOT_CONFIRMED"
        result["reason"] = stage1.get(
            "reason", "Stage 1 accumulation/base is not confirmed."
        )
        result["diagnostic_only"] = True
        logger.info("STOCK_FILTER_STOP | symbol=%s | stopped_at=STAGE1", symbol)
        return result

    # 2) Stage 2: advancing structure, reusing only the first three
    # already-existing Trend Template rules. This is not a new rule set.
    stage_started = time.perf_counter()
    stage2 = (
        dict(stage2_override)
        if stage2_override is not None
        else check_stage2(stock_df)
    )
    result["stage2"] = stage2
    logger.info(
        "STAGE2_ADVANCING_RESULT | symbol=%s | passed=%s | score=%s | elapsed_seconds=%.3f",
        symbol, stage2.get("passed"), stage2.get("score_text"),
        time.perf_counter() - stage_started,
    )
    if not stage2.get("passed", False):
        result["stage"] = "STAGE2_NOT_CONFIRMED"
        result["reason"] = stage2.get(
            "reason", "Stage 2 advancing phase is not confirmed."
        )
        result["diagnostic_only"] = True
        logger.info("STOCK_FILTER_STOP | symbol=%s | stopped_at=STAGE2", symbol)
        return result

    # 3) The existing Trend Template is evaluated unchanged: exactly 7 rules.
    stage_started = time.perf_counter()
    trend = (
        dict(trend_template_override)
        if trend_template_override is not None
        else check_trend_template(stock_df)
    )
    result["trend_template"] = trend
    logger.info(
        "TREND_TEMPLATE_RESULT | symbol=%s | passed=%s | score=%s | total=%s | elapsed_seconds=%.3f",
        symbol, trend.get("passed"), trend.get("score"),
        trend.get("total_criteria", 7), time.perf_counter() - stage_started,
    )
    if not trend.get("passed", False):
        result["stage"] = "TREND_TEMPLATE_FAILED"
        result["reason"] = (
            f"Trend Template score is {trend.get('score')}/"
            f"{trend.get('total_criteria', 7)}; all seven existing criteria are required."
        )
        result["diagnostic_only"] = True
        logger.info("STOCK_FILTER_STOP | symbol=%s | stopped_at=TREND_TEMPLATE", symbol)
        return result

    logger.info(
        "DAILY_QUALIFICATION_PASSED | symbol=%s | stage1_base_date=%s | stage1_bars_ago=%s | stage2_score=%s | trend_score=%s",
        symbol,
        stage1.get("base_date"),
        stage1.get("bars_ago"),
        stage2.get("score_text"),
        trend.get("score_text"),
    )

    # 4) Only after all three preceding gates pass, evaluate the two entry paths.
    regular_session = (
        market_session is None or str(market_session).upper() == "REGULAR"
    )
    try:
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
            "Stage 1 accumulation, Stage 2 advance, and the seven Trend Template "
            "criteria passed; waiting for either VCP or Pullback confirmation."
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
                "VCP/Pullback pattern detected, but no trade plan currently "
                "passes the existing maximum 7% risk rule; continuing to monitor."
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
    market = check_market_regime(index_df, breadth_pct=breadth_pct)
    result["market_filter"] = market
    if result["stage"] == "READY_FOR_LIVE_MONITORING":
        result["market_warning"] = not market.get("market_favorable", False)
        if result["market_warning"]:
            result["reason"] = (
                "Setup confirmed; general market conditions are cautious. "
                "Market conditions are a warning, not an eligibility gate."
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
