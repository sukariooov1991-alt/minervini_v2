"""
Stock evaluation and live-monitoring pipeline.
"""

from typing import Any, Dict, Optional
import logging
import time
import pandas as pd

logger = logging.getLogger("minervini_v2.scanner")

from .trend_template import check_trend_template
from .vcp import analyze_vcp, vcp_path_passed
from .pullback import detect_pullback, pullback_path_passed
from .market_filter import check_market_regime
from .entry_alerts import LiveEntryAlertMonitor


def evaluate_stock(
    symbol: str,
    stock_df: pd.DataFrame,
    index_df: pd.DataFrame,
    breadth_pct: float = None,
    trend_template_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result = {
        "symbol": symbol,
        "stage": "UNKNOWN",
        "trend_template": None,
        "vcp": None,
        "pullback": None,
        "market_filter": None,
        "setup_path": None,
        "live_monitor_created": False,
        "reason": None,
    }

    started_at = time.perf_counter()
    logger.info("بدء تحليل السهم | الرمز: %s | عدد الشموع: %d", symbol, len(stock_df))
    print(f"[SCAN-DIAG] STOCK_START symbol={symbol} bars={len(stock_df)}", flush=True)

    stage_started = time.perf_counter()
    logger.info("بدء مرحلة حالة السوق | الرمز: %s", symbol)
    print(f"[SCAN-DIAG] MARKET_START symbol={symbol}", flush=True)
    market = check_market_regime(
        index_df,
        breadth_pct=breadth_pct,
    )
    result["market_filter"] = market
    logger.info("انتهت مرحلة حالة السوق | الرمز: %s | المدة: %.3f ثانية", symbol, time.perf_counter() - stage_started)
    print(f"[SCAN-DIAG] MARKET_DONE symbol={symbol} seconds={time.perf_counter() - stage_started:.3f}", flush=True)

    # A candidate that passed the initial daily Trend Template check remains
    # eligible while its intraday setup is monitored. Rechecking the template
    # against every live tick can remove it on a temporary price fluctuation.
    stage_started = time.perf_counter()
    logger.info("بدء مرحلة Trend Template | الرمز: %s", symbol)
    print(f"[SCAN-DIAG] TREND_START symbol={symbol}", flush=True)
    trend = (
        dict(trend_template_override)
        if trend_template_override is not None
        else check_trend_template(stock_df)
    )
    result["trend_template"] = trend
    logger.info("انتهت مرحلة Trend Template | الرمز: %s | النتيجة: %s | المدة: %.3f ثانية", symbol, trend.get("passed", False), time.perf_counter() - stage_started)
    print(f"[SCAN-DIAG] TREND_DONE symbol={symbol} passed={trend.get('passed', False)} seconds={time.perf_counter() - stage_started:.3f}", flush=True)

    if not trend.get("passed", False):
        result["stage"] = "TREND_TEMPLATE_FAILED"
        result["reason"] = (
            f"Trend Template score is {trend.get('score')}/7; "
            "7/7 is required."
        )
        logger.info("انتهى تحليل السهم | الرمز: %s | المرحلة: TREND_TEMPLATE_FAILED | المدة الكلية: %.3f ثانية", symbol, time.perf_counter() - started_at)
        return result

    result["stage"] = "WAITING"

    stage_started = time.perf_counter()
    logger.info("بدء تحليل VCP | الرمز: %s", symbol)
    print(f"[SCAN-DIAG] VCP_START symbol={symbol}", flush=True)
    vcp = analyze_vcp(stock_df)
    logger.info("انتهى تحليل VCP | الرمز: %s | المدة: %.3f ثانية", symbol, time.perf_counter() - stage_started)
    print(f"[SCAN-DIAG] VCP_DONE symbol={symbol} seconds={time.perf_counter() - stage_started:.3f}", flush=True)
    result["vcp"] = vcp

    stage_started = time.perf_counter()
    logger.info("بدء تحليل Pullback | الرمز: %s", symbol)
    print(f"[SCAN-DIAG] PULLBACK_START symbol={symbol}", flush=True)
    pullback = detect_pullback(stock_df)
    logger.info("انتهى تحليل Pullback | الرمز: %s | المدة: %.3f ثانية", symbol, time.perf_counter() - stage_started)
    print(f"[SCAN-DIAG] PULLBACK_DONE symbol={symbol} seconds={time.perf_counter() - stage_started:.3f}", flush=True)
    result["pullback"] = pullback.to_dict()

    vcp_ok = vcp_path_passed(vcp)
    pullback_ok = pullback_path_passed(pullback)

    if vcp_ok:
        result["setup_path"] = "VCP_PATH"
    elif pullback_ok:
        result["setup_path"] = "PULLBACK_PATH"
    else:
        result["stage"] = "WAITING"
        result["reason"] = "Trend Template passed; waiting for VCP or Pullback confirmation."
        logger.info("انتهى تحليل السهم | الرمز: %s | المرحلة: WAITING | المدة الكلية: %.3f ثانية", symbol, time.perf_counter() - started_at)
        return result

    # Market regime is contextual risk information, not an additional
    # setup-confirmation gate. Once either VCP or Pullback passes, the
    # candidate is ready for live entry monitoring; market caution remains
    # visible separately on the card.
    result["stage"] = "READY_FOR_LIVE_MONITORING"
    if not market.get("market_favorable", False):
        result["reason"] = (
            "Setup confirmed; general market conditions are cautious."
        )

    logger.info("انتهى تحليل السهم | الرمز: %s | المرحلة: %s | المدة الكلية: %.3f ثانية", symbol, result["stage"], time.perf_counter() - started_at)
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
