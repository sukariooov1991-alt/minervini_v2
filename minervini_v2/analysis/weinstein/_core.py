"""Shared weekly-data preparation and stage-scoring helpers for Weinstein.

All four weekly stage reports are evaluated independently. A uniquely
confirmed Weinstein Stage 2 is the first qualification gate before the
separate Minervini daily Trend Template. Stage 1, 3 and 4 remain visible
diagnostic classifications and never remove a stock card. Thresholds are
configurable project screening proxies, not numeric rules attributed to
Stan Weinstein.
"""
from __future__ import annotations

from typing import Any
import math

import numpy as np

from ..ohlcv_validation import validate_daily_ohlcv
import pandas as pd

from minervini_v2.data.market_time import last_trading_day_of_week, now_et


def _validate_int(name: str, value: int, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _positive_number(name: str, value: float, *, allow_zero: bool = True) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric) or (numeric < 0 if allow_zero else numeric <= 0):
        raise ValueError(f"{name} is outside its valid range")
    return numeric


def _validate_threshold(value: float) -> float:
    threshold = _positive_number("threshold", value)
    if threshold > 100:
        raise ValueError("threshold must be <= 100")
    return threshold


def _normalise_daily(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize daily OHLCV strictly; invalid bars must not be silently dropped."""
    frame = validate_daily_ohlcv(data, min_rows=2)
    frame.columns = ["Open", "High", "Low", "Close", "Volume"]
    return frame


def _weekly_bars(daily: pd.DataFrame, market_session: str | None) -> pd.DataFrame:
    weekly = daily.resample("W-FRI", label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    if weekly.empty:
        return weekly
    # Never classify from a partially formed current week during regular hours.
    # Do not discard a fully completed prior week merely because the live quote
    # monitor is running in the following week's regular session.
    last_daily_date = daily.index[-1].date()
    if str(market_session or "").upper() == "REGULAR":
        today = now_et().date()
        current_week_start = today - pd.Timedelta(days=today.weekday())
        last_bar_week_start = last_daily_date - pd.Timedelta(days=last_daily_date.weekday())
        if last_bar_week_start == current_week_start:
            return weekly.iloc[:-1]
    # A week is complete only when its final scheduled NYSE session is present.
    scheduled_last_session = last_trading_day_of_week(last_daily_date)
    if scheduled_last_session is None or last_daily_date != scheduled_last_session:
        weekly = weekly.iloc[:-1]
    return weekly


def _pct_change(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    start, end = float(series.iloc[-periods - 1]), float(series.iloc[-1])
    if not math.isfinite(start) or start <= 0 or not math.isfinite(end):
        return None
    return (end / start - 1.0) * 100.0


def _base_report(stage: str, weekly: pd.DataFrame, required: int) -> dict[str, Any]:
    if len(weekly) < required:
        return {
            "stage": stage, "available": False, "is_stage": False,
            "score": None, "threshold": None, "conditions": {},
            "metrics": {"completed_weekly_bars": int(len(weekly)), "required_weekly_bars": required},
            "reason": f"Need {required} completed weekly bars; received {len(weekly)}.",
        }
    return {}


def _finish(stage: str, conditions: dict, weights: dict, metrics: dict,
            threshold: float, required_conditions: tuple[str, ...]) -> dict[str, Any]:
    score = round(sum(weights[key] for key, passed in conditions.items() if passed), 2)
    passed = all(conditions[key] for key in required_conditions) and score >= threshold
    return {
        "stage": stage, "available": True, "is_stage": bool(passed),
        "score": score, "threshold": threshold, "conditions": conditions,
        "metrics": metrics,
        "reason": (
            f"{stage} structure confirmed by the configured screening rules."
            if passed else f"{stage} structure not confirmed; review the individual conditions."
        ),
    }


