"""
Stan Weinstein Stage 2 (advancing phase) qualification.

This is intentionally independent of Mark Minervini's seven-rule Trend Template.
It uses the prior Stage 1 base resistance and weekly 30-week moving average.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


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
    if (data["close"] <= 0).any():
        raise ValueError("Close prices must be positive")
    return data


def check_stage2(
    df: pd.DataFrame,
    stage1_result: Dict[str, Any],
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

    weekly_close = data["close"].resample("W-FRI").last().dropna()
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
    resistance = float(base_resistance)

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
