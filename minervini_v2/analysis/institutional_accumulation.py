"""Independent Stage 2 institutional-accumulation diagnostics.

The source describes Stage 2 as an advancing/accumulation phase:
strong-volume advances should contrast with lighter-volume pullbacks,
and above-average-volume up days/weeks should outnumber their down
counterparts. These diagnostics are descriptive only and never gate
Trend Template qualification, card visibility, or setup monitoring.
"""
from __future__ import annotations

from typing import Any
import pandas as pd


def analyze_institutional_accumulation(
    df: pd.DataFrame,
    daily_window: int = 50,
    weekly_window: int = 10,
    weekly_bars: int = 13,
) -> dict[str, Any]:
    """Measure high-volume up/down participation on daily and weekly bars."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    aliases = {str(column).strip().lower(): column for column in df.columns}
    missing = [name for name in ("close", "volume") if name not in aliases]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    data = df[[aliases["close"], aliases["volume"]]].copy()
    data.columns = ["close", "volume"]
    if isinstance(data.index, pd.DatetimeIndex):
        data = data.sort_index()
        data = data[~data.index.duplicated(keep="last")]
    for column in ("close", "volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna()
    if (data["close"] <= 0).any() or (data["volume"] < 0).any():
        raise ValueError("Close must be positive and volume non-negative")

    result_base = {
        "qualification_role": "diagnostic_only",
        "daily": {"available": False, "up_volume_days": 0, "down_volume_days": 0},
        "weekly": {"available": False, "up_volume_weeks": 0, "down_volume_weeks": 0},
    }
    if len(data) < daily_window + 2 or not isinstance(data.index, pd.DatetimeIndex):
        return {
            "status": "INSUFFICIENT_DATA",
            **result_base,
            "reason": (
                f"At least {daily_window + 2} dated daily bars are required "
                "for daily and weekly accumulation diagnostics."
            ),
        }

    daily_reference = data["volume"].shift(1).rolling(
        daily_window, min_periods=daily_window
    ).mean()
    daily_up = data["close"] > data["close"].shift(1)
    daily_down = data["close"] < data["close"].shift(1)
    daily_above_average = data["volume"] > daily_reference
    daily_up_count = int((daily_up & daily_above_average).sum())
    daily_down_count = int((daily_down & daily_above_average).sum())
    daily_low_volume_pullbacks = int((daily_down & data["volume"].lt(daily_reference)).sum())

    weekly = data.resample("W-FRI").agg(
        {"close": "last", "volume": "sum"}
    ).dropna()
    weekly_reference = weekly["volume"].shift(1).rolling(
        weekly_window, min_periods=weekly_window
    ).mean()
    weekly_up = weekly["close"] > weekly["close"].shift(1)
    weekly_down = weekly["close"] < weekly["close"].shift(1)
    weekly_above_average = weekly["volume"] > weekly_reference
    weekly_up_count = int((weekly_up & weekly_above_average).tail(weekly_bars).sum())
    weekly_down_count = int((weekly_down & weekly_above_average).tail(weekly_bars).sum())
    weekly_low_volume_pullbacks = int((weekly_down & weekly["volume"].lt(weekly_reference)).tail(weekly_bars).sum())

    daily_available = bool(daily_reference.notna().any())
    weekly_available = bool(weekly_reference.tail(weekly_bars).notna().any())

    def _direction(up: int, down: int) -> str:
        if up > down:
            return "FAVORABLE"
        if down > up:
            return "UNFAVORABLE"
        return "BALANCED"

    daily_status = _direction(daily_up_count, daily_down_count)
    weekly_status = _direction(weekly_up_count, weekly_down_count)
    if not daily_available or not weekly_available:
        status = "INSUFFICIENT_DATA"
    elif daily_status == weekly_status == "FAVORABLE":
        status = "FAVORABLE"
    elif daily_status == weekly_status == "UNFAVORABLE":
        status = "UNFAVORABLE"
    else:
        status = "MIXED"

    return {
        "status": status,
        "qualification_role": "diagnostic_only",
        "daily": {
            "available": daily_available,
            "reference_window_bars": daily_window,
            "up_volume_days": daily_up_count,
            "down_volume_days": daily_down_count,
            "low_volume_down_days": daily_low_volume_pullbacks,
            "status": daily_status,
        },
        "weekly": {
            "available": weekly_available,
            "reference_window_weeks": weekly_window,
            "evaluated_weeks": weekly_bars,
            "up_volume_weeks": weekly_up_count,
            "down_volume_weeks": weekly_down_count,
            "low_volume_down_weeks": weekly_low_volume_pullbacks,
            "status": weekly_status,
        },
        "reason": (
            "Compares above-average-volume advances with above-average-volume "
            "declines on daily and weekly bars. Diagnostic only; not an eligibility gate."
        ),
    }


__all__ = ["analyze_institutional_accumulation"]
