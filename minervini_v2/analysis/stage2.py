"""
Stan Weinstein Stage 2 (advancing phase) qualification.

This is intentionally independent of Mark Minervini's seven-rule Trend Template.
It uses the prior Stage 1 base resistance and weekly 30-week moving average.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete,
    last_trading_day_of_week,
    today_et,
)


def _normalize_close(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    columns = {str(column).strip().lower(): column for column in df.columns}
    if "close" not in columns:
        raise ValueError("Missing required column: close")

    data = df[[columns["close"]]].copy()
    data.columns = ["close"]
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Stage 2 requires a DatetimeIndex for weekly aggregation")

    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["close"])
    if not np.isfinite(data["close"].to_numpy(dtype=float)).all():
        raise ValueError("Close prices must be finite")
    if (data["close"] <= 0).any():
        raise ValueError("Close prices must be positive")
    return data


def check_stage2(
    df: pd.DataFrame,
    stage1_result: Dict[str, Any],
    weekly_history_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Check the three independent Stage 2 conditions.

    1. Latest close is above the weekly 30-week simple moving average.
    2. The 30-week average is rising (current value above its value four
       completed weekly observations earlier).
    3. Latest close is above the resistance ceiling of the detected prior
       Stage 1 base.

    The four-week comparison is the implementation's objective slope test;
    it is not an additional Minervini Trend Template criterion.
    """
    data = _normalize_close(df)
    base_resistance = (
        stage1_result.get("resistance_ceiling")
        if isinstance(stage1_result, dict) else None
    )
    if not stage1_result or not stage1_result.get("passed") or base_resistance is None:
        return {
            "status": "STAGE1_BASE_UNAVAILABLE",
            "passed": False,
            "conditions": {
                "price_above_30_week_ma": False,
                "30_week_ma_rising": False,
                "price_above_stage1_base_resistance": False,
            },
            "reason": "A confirmed Stage 1 base with resistance is required for Stage 2.",
        }

    weekly_data = (
        _normalize_close(weekly_history_df)
        if weekly_history_df is not None else data
    )
    weekly_close = weekly_data["close"].resample("W-FRI").last().dropna()
    # A live quote may replace today's close in df. Use the separately
    # supplied completed history for the weekly average, while retaining the
    # latest live price from df for the price-vs-average/resistance tests.
    current_date = today_et()
    current_week_friday = current_date + timedelta(days=4 - current_date.weekday())
    if not current_trading_week_is_complete():
        weekly_close = weekly_close[weekly_close.index < pd.Timestamp(current_week_friday)]
    else:
        # Do not treat Thursday's close as Friday's completed weekly close
        # merely because the calendar week has ended; require the final
        # scheduled session's daily candle to be present in the history.
        expected_last_session = last_trading_day_of_week(current_date)
        if (
            expected_last_session is not None
            and not weekly_close.empty
            and weekly_close.index[-1].date() == current_week_friday.date()
            and weekly_data.index[-1].date() < expected_last_session
        ):
            weekly_close = weekly_close[weekly_close.index < pd.Timestamp(current_week_friday)]
    weekly_ma30 = weekly_close.rolling(30, min_periods=30).mean()

    if len(weekly_ma30) < 34 or pd.isna(weekly_ma30.iloc[-1]) or pd.isna(weekly_ma30.iloc[-5]):
        return {
            "status": "INSUFFICIENT_DATA",
            "passed": False,
            "conditions": {
                "price_above_30_week_ma": False,
                "30_week_ma_rising": False,
                "price_above_stage1_base_resistance": False,
            },
            "reason": (
                "At least 34 weekly observations are required to calculate "
                "the 30-week average and compare its slope over four weeks."
            ),
            "weekly_bars": int(len(weekly_close)),
        }

    price = float(data["close"].iloc[-1])
    ma30 = float(weekly_ma30.iloc[-1])
    ma30_four_weeks_ago = float(weekly_ma30.iloc[-5])
    try:
        resistance = float(base_resistance)
    except (TypeError, ValueError):
        resistance = float("nan")
    if not pd.notna(resistance) or not 0 < resistance < float("inf"):
        return {
            "status": "INVALID_STAGE1_RESISTANCE",
            "passed": False,
            "conditions": {
                "price_above_30_week_ma": False,
                "30_week_ma_rising": False,
                "price_above_stage1_base_resistance": False,
            },
            "reason": "Stage 1 base resistance is missing or invalid.",
        }

    conditions = {
        "price_above_30_week_ma": price > ma30,
        "30_week_ma_rising": ma30 > ma30_four_weeks_ago,
        "price_above_stage1_base_resistance": price > resistance,
    }
    passed = all(conditions.values())

    return {
        "status": "STAGE2_CONFIRMED" if passed else "STAGE2_NOT_CONFIRMED",
        "passed": passed,
        "conditions": conditions,
        "price": round(price, 4),
        "base_resistance": round(resistance, 4),
        "moving_averages": {
            "ma30_week": round(ma30, 4),
            "ma30_week_four_weeks_ago": round(ma30_four_weeks_ago, 4),
            "ma30_week_rising": conditions["30_week_ma_rising"],
        },
        "weekly_bars": int(len(weekly_close)),
        "reason": (
            "Stage 2 confirmed: price is above a rising 30-week average "
            "and has broken above the prior Stage 1 base resistance."
            if passed else
            "Stage 2 is not yet confirmed; one or more independent "
            "Weinstein conditions have not been met."
        ),
    }


__all__ = ["check_stage2"]
