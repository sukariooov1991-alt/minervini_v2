"""Operational Stage 2 / transition evaluator based on Mark Minervini.

Numeric thresholds are implementation proxies where the book is qualitative.
Transition criteria are kept separate from the six Stage 2 characteristics.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any
import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete, last_trading_day_of_week, today_et,
)

STAGE2_PROXY = {
    "minimum_daily_bars": 252,
    "minimum_completed_weeks": 26,
    "ma200_rise_lookback_sessions": 20,
    "minimum_ma200_rise_pct": 0.5,
    "swing_comparison_weeks": 4,
    "minimum_advance_from_52w_low_pct": 25.0,
    "preferred_advance_from_52w_low_pct": 30.0,
}


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    cols = {str(c).strip().lower(): c for c in df.columns}
    missing = {"close", "volume"}.difference(cols)
    if missing:
        raise ValueError(f"Missing required Stage 2 columns: {sorted(missing)}")
    selected = ["close", "volume"] + [name for name in ("high", "low") if name in cols]
    data = df[[cols[name] for name in selected]].copy()
    data.columns = selected
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Stage 2 requires a DatetimeIndex")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna()
    if data.empty or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Stage 2 OHLCV values must be finite")
    price_columns = ["close"] + [name for name in ("high", "low") if name in data.columns]
    if (data[price_columns] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("Stage 2 prices must be positive and volume non-negative")
    if {"high", "low"}.issubset(data.columns):
        if ((data["high"] < data["low"]) | (data["close"] > data["high"]) | (data["close"] < data["low"])).any():
            raise ValueError("Invalid Stage 2 OHLC relationship")
    return data


def _completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    aggregation = {"close": "last", "volume": "sum"}
    if "high" in data.columns:
        aggregation["high"] = "max"
    if "low" in data.columns:
        aggregation["low"] = "min"
    weekly = data.resample("W-FRI").agg(aggregation).dropna(subset=["close"])
    if weekly.empty:
        return weekly
    today = today_et()
    week_end = today + timedelta(days=4 - today.weekday())
    if not current_trading_week_is_complete() and weekly.index[-1].date() == week_end:
        weekly = weekly.iloc[:-1]
    else:
        expected = last_trading_day_of_week(weekly.index[-1].date())
        if expected is not None and data.index[-1].date() < expected:
            weekly = weekly.iloc[:-1]
    return weekly


def check_stage2(
    df: pd.DataFrame,
    stage1_result: dict[str, Any] | None = None,
    weekly_history_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Return independent Stage 2 pass/fail plus its four transition criteria."""
    data = _normalize_ohlcv(df)
    weekly_source = weekly_history_df if weekly_history_df is not None else data
    weekly = _completed_weekly(_normalize_ohlcv(weekly_source))
    enough_daily = len(data) >= STAGE2_PROXY["minimum_daily_bars"]
    enough_weekly = len(weekly) >= STAGE2_PROXY["minimum_completed_weeks"]

    empty_conditions = {
        "transition_price_above_ma150_and_ma200": None,
        "transition_ma150_above_ma200": None,
        "transition_ma200_rising": None,
        "transition_higher_highs_and_higher_lows": None,
        "stage2_price_above_ma200": None,
        "stage2_ma200_rising": None,
        "stage2_ma150_above_ma200": None,
        "stage2_clear_uptrend_higher_highs_lows": None,
        "stage2_ma50_above_ma150": None,
        "stage2_up_week_volume_exceeds_down_week_volume": None,
        "stage2_more_high_volume_up_weeks_than_down_weeks": None,
        "stage2_advance_from_52w_low_at_least_25pct": None,
    }
    result = {
        "status": "INSUFFICIENT_DATA",
        "passed": None,
        "qualification_role": "independent_stage_classification",
        "qualification_source": "minervini_stage2_transition_and_characteristics",
        "stage1_context_available": bool((stage1_result or {}).get("available")),
        "conditions": dict(empty_conditions),
        "transition_criteria": {},
        "stage2_characteristics": {},
        "metrics": {},
        "weekly_bars": int(len(weekly)),
        "proxy_thresholds": dict(STAGE2_PROXY),
        "reason": "At least 252 daily bars and 26 completed weekly bars are required.",
    }
    if not enough_daily or not enough_weekly:
        return result

    close = data["close"]
    ma50 = close.rolling(50, min_periods=50).mean()
    ma150 = close.rolling(150, min_periods=150).mean()
    ma200 = close.rolling(200, min_periods=200).mean()
    price = float(close.iloc[-1])
    current50, current150, current200 = map(float, (ma50.iloc[-1], ma150.iloc[-1], ma200.iloc[-1]))
    lookback = STAGE2_PROXY["ma200_rise_lookback_sessions"]
    ma200_old = float(ma200.iloc[-1 - lookback])
    ma200_rise_pct = (current200 / ma200_old - 1.0) * 100.0 if ma200_old > 0 else 0.0
    ma200_rising = ma200_rise_pct >= STAGE2_PROXY["minimum_ma200_rise_pct"]

    swing_weeks = STAGE2_PROXY["swing_comparison_weeks"]
    recent = weekly.tail(swing_weeks)
    prior = weekly.iloc[-2 * swing_weeks:-swing_weeks]
    has_swing_data = {"high", "low"}.issubset(weekly.columns)
    higher_highs = bool(float(recent["high"].max()) > float(prior["high"].max())) if len(prior) == swing_weeks and has_swing_data else None
    higher_lows = bool(float(recent["low"].min()) > float(prior["low"].min())) if len(prior) == swing_weeks and has_swing_data else None
    higher_structure = bool(higher_highs and higher_lows) if higher_highs is not None and higher_lows is not None else None

    transition = {
        "price_above_ma150_and_ma200": bool(price > current150 and price > current200),
        "ma150_above_ma200": bool(current150 > current200),
        "ma200_rising": bool(ma200_rising),
        "higher_highs_and_higher_lows": higher_structure,
    }

    previous_close = weekly["close"].shift(1)
    up = weekly["close"] > previous_close
    down = weekly["close"] < previous_close
    up_vol = weekly.loc[up, "volume"]
    down_vol = weekly.loc[down, "volume"]
    avg_up_vol = float(up_vol.mean()) if not up_vol.empty else None
    avg_down_vol = float(down_vol.mean()) if not down_vol.empty else None
    average_weekly_volume = float(weekly["volume"].iloc[1:].mean())
    above_average = weekly["volume"] > average_weekly_volume
    high_up = int((up & above_average).sum())
    high_down = int((down & above_average).sum())
    volume_strength = bool(avg_up_vol > avg_down_vol) if avg_up_vol is not None and avg_down_vol is not None else None
    more_high_volume_up = bool(high_up > high_down) if (up & above_average).any() or (down & above_average).any() else None

    low_52w = float(data.tail(252)["low"].min())
    advance_pct = (price / low_52w - 1.0) * 100.0
    advance_ok = advance_pct >= STAGE2_PROXY["minimum_advance_from_52w_low_pct"]

    characteristics = {
        "price_above_ma200": bool(price > current200),
        "ma200_rising": bool(ma200_rising),
        "ma150_above_ma200": bool(current150 > current200),
        "clear_uptrend_higher_highs_and_lows": higher_structure,
        "ma50_above_ma150": bool(current50 > current150),
        "up_week_volume_exceeds_down_week_volume": volume_strength,
        "more_high_volume_up_weeks_than_down_weeks": more_high_volume_up,
    }
    # The six source characteristics are represented by seven measurable fields:
    # the final two are the paired volume observations described by Minervini.
    conditions = {
        "transition_price_above_ma150_and_ma200": transition["price_above_ma150_and_ma200"],
        "transition_ma150_above_ma200": transition["ma150_above_ma200"],
        "transition_ma200_rising": transition["ma200_rising"],
        "transition_higher_highs_and_higher_lows": transition["higher_highs_and_higher_lows"],
        "stage2_price_above_ma200": characteristics["price_above_ma200"],
        "stage2_ma200_rising": characteristics["ma200_rising"],
        "stage2_ma150_above_ma200": characteristics["ma150_above_ma200"],
        "stage2_clear_uptrend_higher_highs_lows": characteristics["clear_uptrend_higher_highs_and_lows"],
        "stage2_ma50_above_ma150": characteristics["ma50_above_ma150"],
        "stage2_up_week_volume_exceeds_down_week_volume": characteristics["up_week_volume_exceeds_down_week_volume"],
        "stage2_more_high_volume_up_weeks_than_down_weeks": characteristics["more_high_volume_up_weeks_than_down_weeks"],
        "stage2_advance_from_52w_low_at_least_25pct": bool(advance_ok),
    }
    required_values = list(transition.values()) + [
        characteristics["price_above_ma200"],
        characteristics["ma200_rising"],
        characteristics["ma150_above_ma200"],
        characteristics["clear_uptrend_higher_highs_and_lows"],
        characteristics["ma50_above_ma150"],
        characteristics["up_week_volume_exceeds_down_week_volume"],
        characteristics["more_high_volume_up_weeks_than_down_weeks"],
        bool(advance_ok),
    ]
    passed = all(value is True for value in required_values)
    result.update({
        "status": "STAGE2_CONFIRMED" if passed else "STAGE2_NOT_CONFIRMED",
        "passed": bool(passed),
        "conditions": conditions,
        "transition_criteria": transition,
        "stage2_characteristics": characteristics,
        "metrics": {
            "price": round(price, 4),
            "ma50": round(current50, 4),
            "ma150": round(current150, 4),
            "ma200": round(current200, 4),
            "ma200_rise_over_20_sessions_pct": round(ma200_rise_pct, 3),
            "higher_highs": higher_highs,
            "higher_lows": higher_lows,
            "average_up_week_volume": round(avg_up_vol, 2) if avg_up_vol is not None else None,
            "average_down_week_volume": round(avg_down_vol, 2) if avg_down_vol is not None else None,
            "up_weeks_on_above_average_volume": high_up,
            "down_weeks_on_above_average_volume": high_down,
            "average_weekly_volume_reference": round(average_weekly_volume, 2),
            "percent_above_52w_low": round(advance_pct, 2),
        },
        "reason": "All transition criteria, Stage 2 price/trend/volume characteristics, and the 25% prior advance are required for this operational Stage 2 classification." if passed else "At least one Stage 2 transition or advancing-stage characteristic is not satisfied.",
    })
    return result


__all__ = ["check_stage2"]
