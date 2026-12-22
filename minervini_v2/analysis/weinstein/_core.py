"""Shared weekly-data preparation and stage-analysis helpers.

The 30-week simple moving average is the primary Weinstein reference.
Numeric tolerances and score weights are implementation heuristics, not
numeric thresholds stated by Weinstein. Scores are screening diagnostics,
not probabilities. Weinstein is an independent strategy; no stage opens or
blocks Minervini's separate Trend Template.
"""
from __future__ import annotations

from typing import Any
import math

import numpy as np
import pandas as pd

from ..ohlcv_validation import validate_daily_ohlcv
from minervini_v2.data.market_time import last_trading_day_of_week, now_et, regular_close_time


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

    last_daily_date = daily.index[-1].date()
    today = now_et().date()
    session = str(market_session or "").strip().upper()

    # A daily bar dated today is not assumed complete during PRE/REGULAR
    # trading. If session state is unknown, use the exchange clock and remain
    # conservative before the regular close. POST/CLOSED bars are complete.
    if last_daily_date == today:
        current_time = now_et()
        # Use the exchange's actual close for this date. A fixed 16:00 check
        # incorrectly discards a completed daily/weekly bar during the
        # after-hours session on early-close days (normally 13:00 ET).
        exchange_close = regular_close_time(today)
        before_regular_close = current_time.time() < exchange_close
        if session in {"PRE", "PRE_MARKET", "REGULAR", "OPEN"} or (
            session not in {"POST", "POST_MARKET", "CLOSED"}
            and before_regular_close
        ):
            return weekly.iloc[:-1]

    # If the latest daily bar belongs to the current week while the market is
    # open, discard that partial weekly bucket even when the vendor's last
    # daily bar is from an earlier weekday.
    if session in {"PRE", "PRE_MARKET", "REGULAR", "OPEN"}:
        current_week_start = today - pd.Timedelta(days=today.weekday())
        last_bar_week_start = last_daily_date - pd.Timedelta(days=last_daily_date.weekday())
        if last_bar_week_start == current_week_start:
            return weekly.iloc[:-1]

    # A weekly candle is complete only when its final scheduled NYSE session
    # is present. This also handles holiday-shortened trading weeks.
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
            "metrics": {
                "completed_weekly_bars": int(len(weekly)),
                "required_weekly_bars": required,
            },
            "reason": f"Need {required} completed weekly bars; received {len(weekly)}.",
        }
    return {}


def _finish(
    stage: str,
    conditions: dict,
    weights: dict,
    metrics: dict,
    threshold: float,
    required_conditions: tuple[str, ...],
) -> dict[str, Any]:
    score = round(
        sum(weights[key] for key, passed in conditions.items() if passed),
        2,
    )
    passed = all(conditions[key] for key in required_conditions) and score >= threshold
    return {
        "stage": stage,
        "available": True,
        "is_stage": bool(passed),
        "score": score,
        "threshold": threshold,
        "condition_weights": dict(weights),
        "maximum_score": round(sum(weights.values()), 2),
        "conditions": conditions,
        "required_conditions": list(required_conditions),
        "supporting_conditions": [key for key in conditions if key not in required_conditions],
        "metrics": metrics,
        "score_is_probability": False,
        "threshold_is_source_rule": False,
        "reason": (
            f"{stage} structure confirmed by the configured screening rules."
            if passed else
            f"{stage} structure not confirmed; review the individual conditions."
        ),
    }
