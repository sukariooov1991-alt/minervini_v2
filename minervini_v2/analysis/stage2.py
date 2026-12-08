"""Stan Weinstein Stage 2 (advancing phase) qualification.

The source entry is a close above the Stage 1 base resistance and the
30-week average, accompanied by impressive breakout volume. The 30-week
average commonly begins rising shortly after the breakout, so this detector
accepts a flat-or-rising average rather than requiring a mature up-slope.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete,
    last_trading_day_of_week,
    today_et,
)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    columns = {str(column).strip().lower(): column for column in df.columns}
    missing = {"close", "volume"}.difference(columns)
    if missing:
        raise ValueError(f"Missing required Stage 2 columns: {sorted(missing)}")
    data = df[[columns["close"], columns["volume"]]].copy()
    data.columns = ["close", "volume"]
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Stage 2 requires a DatetimeIndex for weekly aggregation")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    for column in ("close", "volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["close", "volume"])
    if not np.isfinite(data[["close", "volume"]].to_numpy(dtype=float)).all():
        raise ValueError("Stage 2 prices and volume must be finite")
    if (data["close"] <= 0).any() or (data["volume"] < 0).any():
        raise ValueError("Stage 2 close must be positive and volume non-negative")
    return data


def _completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    weekly = data.resample("W-FRI").agg(
        {"close": "last", "volume": "sum"}
    ).dropna(subset=["close"])
    today = today_et()
    current_week_end = today + timedelta(days=4 - today.weekday())
    if (
        not current_trading_week_is_complete()
        and not weekly.empty
        and weekly.index[-1].date() == current_week_end
    ):
        weekly = weekly.iloc[:-1]
    elif not weekly.empty:
        expected_last = last_trading_day_of_week(weekly.index[-1].date())
        if expected_last is not None and data.index[-1].date() < expected_last:
            weekly = weekly.iloc[:-1]
    return weekly


def check_stage2(
    df: pd.DataFrame,
    stage1_result: dict[str, Any],
    weekly_history_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Confirm a Stage 2 breakout from a prior Stage 1 base.

    The latest completed weekly bar must close above the base resistance.
    Weinstein specifies either a breakout-week volume spike of at least twice
    the preceding month's average, or a three-to-four-week volume build-up to
    at least twice the earlier average followed by a further increase on the
    breakout week.
    """
    data = _normalize_ohlcv(df)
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
                "30_week_ma_flat_or_rising": False,
                "price_above_stage1_base_resistance": False,
                "completed_weekly_breakout": False,
                "breakout_volume_expanding": False,
            },
            "reason": "A confirmed Stage 1 base with resistance is required for Stage 2.",
        }

    weekly_source = weekly_history_df if weekly_history_df is not None else data
    weekly_data = _normalize_ohlcv(weekly_source)
    weekly = _completed_weekly(weekly_data)
    weekly_ma30 = weekly["close"].rolling(30, min_periods=30).mean()

    if len(weekly) < 34 or pd.isna(weekly_ma30.iloc[-1]) or pd.isna(weekly_ma30.iloc[-5]):
        return {
            "status": "INSUFFICIENT_DATA",
            "passed": False,
            "conditions": {
                "price_above_30_week_ma": False,
                "30_week_ma_flat_or_rising": False,
                "price_above_stage1_base_resistance": False,
                "completed_weekly_breakout": False,
                "breakout_volume_expanding": False,
            },
            "reason": "At least 34 completed weekly observations are required for the 30-week average and its slope comparison.",
            "weekly_bars": int(len(weekly)),
        }

    price = float(data["close"].iloc[-1])
    ma30 = float(weekly_ma30.iloc[-1])
    ma30_four_weeks_ago = float(weekly_ma30.iloc[-5])
    try:
        resistance = float(base_resistance)
    except (TypeError, ValueError):
        resistance = float("nan")
    if not np.isfinite(resistance) or resistance <= 0:
        return {
            "status": "INVALID_STAGE1_RESISTANCE",
            "passed": False,
            "conditions": {
                "price_above_30_week_ma": False,
                "30_week_ma_flat_or_rising": False,
                "price_above_stage1_base_resistance": False,
                "completed_weekly_breakout": False,
                "breakout_volume_expanding": False,
            },
            "reason": "Stage 1 base resistance is missing or invalid.",
        }

    prior_four_week_volume = weekly["volume"].iloc[-5:-1]
    reference_volume = float(prior_four_week_volume.mean())
    earlier_four_week_volume = weekly["volume"].iloc[-9:-5]
    earlier_reference_volume = float(earlier_four_week_volume.mean())
    latest_week_volume = float(weekly["volume"].iloc[-1])
    recent_build_up = float(prior_four_week_volume.mean())
    latest_week_close = float(weekly["close"].iloc[-1])
    completed_breakout = latest_week_close > resistance
    one_week_volume_spike = bool(
        len(prior_four_week_volume) == 4
        and np.isfinite(reference_volume)
        and reference_volume > 0
        and latest_week_volume >= 2.0 * reference_volume
    )
    multiweek_volume_build_up = bool(
        len(earlier_four_week_volume) == 4
        and np.isfinite(earlier_reference_volume)
        and earlier_reference_volume > 0
        and recent_build_up >= 2.0 * earlier_reference_volume
        and latest_week_volume > recent_build_up
    )
    volume_expanding = bool(
        one_week_volume_spike or multiweek_volume_build_up
    )
    conditions = {
        "price_above_30_week_ma": price > ma30,
        "30_week_ma_flat_or_rising": ma30 >= ma30_four_weeks_ago,
        "price_above_stage1_base_resistance": price > resistance,
        "completed_weekly_breakout": bool(completed_breakout),
        "breakout_volume_expanding": volume_expanding,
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
            "ma30_week_flat_or_rising": conditions["30_week_ma_flat_or_rising"],
        },
        "breakout_volume": {
            "latest_completed_week_close": round(latest_week_close, 4),
            "latest_completed_week_volume": round(latest_week_volume, 2),
            "preceding_four_week_average_volume": round(reference_volume, 2),
            "earlier_four_week_average_volume": round(earlier_reference_volume, 2),
            "one_week_volume_spike": one_week_volume_spike,
            "multiweek_volume_build_up": multiweek_volume_build_up,
            "volume_ratio": (
                round(latest_week_volume / reference_volume, 4)
                if reference_volume > 0 else None
            ),
            "build_up_ratio": (
                round(recent_build_up / earlier_reference_volume, 4)
                if earlier_reference_volume > 0 else None
            ),
            "confirmation_method": (
                "breakout week >= 2x prior four-week average, or prior four-week "
                "build-up >= 2x earlier four-week average plus breakout-week increase"
            ),
        },
        "weekly_bars": int(len(weekly)),
        "reason": (
            "Stage 2 confirmed: price is above the 30-week average and prior "
            "base resistance, with a completed weekly breakout on expanding volume."
            if passed else
            "Stage 2 is not yet confirmed; one or more Weinstein conditions have not been met."
        ),
    }


__all__ = ["check_stage2"]
