"""
Stock evaluation and live-monitoring pipeline.
"""

from typing import Any, Dict
import pandas as pd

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

    market = check_market_regime(
        index_df,
        breadth_pct=breadth_pct,
    )
    result["market_filter"] = market

    trend = check_trend_template(stock_df)
    result["trend_template"] = trend

    if not trend["passed"]:
        result["stage"] = "TREND_TEMPLATE_FAILED"
        result["reason"] = (
            f"Trend Template score is {trend['score']}/7; "
            "7/7 is required."
        )
        return result

    result["stage"] = "WAITING"

    vcp = analyze_vcp(stock_df)
    result["vcp"] = vcp

    pullback = detect_pullback(stock_df)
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
        return result

    if not market["market_favorable"]:
        result["stage"] = "WAITING"
        result["reason"] = (
            "Setup confirmed; waiting for favorable general market conditions."
        )
        return result

    result["stage"] = "READY_FOR_LIVE_MONITORING"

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
