"""Weinstein Stage 1 base detection and supporting volume diagnostics.

The source describes Stage 1 qualitatively: a prior decline loses momentum,
price moves sideways around a flattening 30-week average, and volume often
quiets but may expand late in the base. Numeric comparisons below are
transparent screening proxies, not thresholds stated by Weinstein.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete,
    last_trading_day_of_week,
    today_et,
)


def _prepare_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    aliases = {str(column).strip().lower(): column for column in df.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in aliases]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    data = df[[aliases[name] for name in required]].copy()
    data.columns = list(required)
    if isinstance(data.index, pd.DatetimeIndex):
        data = data.sort_index()
        data = data[~data.index.duplicated(keep="last")]
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=list(required))
    if not np.isfinite(data[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV data must contain only finite values")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (data["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (
        (data["high"] < data["low"])
        | (data["open"] > data["high"])
        | (data["open"] < data["low"])
        | (data["close"] > data["high"])
        | (data["close"] < data["low"])
    ).any():
        raise ValueError("Invalid OHLC relationship")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Stage 1 requires a DatetimeIndex for weekly analysis")
    return data


def _completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    aggregations = {
        column: operation
        for column, operation in aggregations.items()
        if column in data.columns
    }
    weekly = data.resample("W-FRI").agg(aggregations).dropna(subset=["close"])
    today = today_et()
    current_week_end = today + pd.Timedelta(days=4 - today.weekday())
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


def find_prior_stage1_base(
    df: pd.DataFrame,
    lookback_bars: int = 252,
    base_weeks: int = 13,
    prior_decline_weeks: int = 13,
    slope_lookback_weeks: int = 4,
) -> dict[str, Any]:
    """Find the latest prior Stage 1 base using weekly Weinstein structure.

    A candidate must follow a declining period, show a flatter 30-week SMA,
    and trade on both sides of that average inside a sideways base. The
    base-range comparison is relative to the preceding decline; it is an
    explicit screening proxy, not a percentage rule from the book.
    """
    for name, value in (
        ("lookback_bars", lookback_bars),
        ("base_weeks", base_weeks),
        ("prior_decline_weeks", prior_decline_weeks),
        ("slope_lookback_weeks", slope_lookback_weeks),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if base_weeks < 4 or prior_decline_weeks < 4:
        raise ValueError("base_weeks and prior_decline_weeks must be at least 4")

    data = _prepare_ohlcv(df)
    weekly = _completed_weekly(data)
    # If the newest daily candle is the final scheduled session of its week,
    # keep that week out of the prior-base search so a breakout week cannot
    # inflate the resistance level that Stage 2 must clear.
    if not weekly.empty:
        expected_last = last_trading_day_of_week(weekly.index[-1].date())
        if expected_last is not None and data.index[-1].date() == expected_last:
            weekly = weekly.iloc[:-1]
    ma30 = weekly["close"].rolling(30, min_periods=30).mean()
    lookback_weeks = max(1, int(np.ceil(lookback_bars / 5)))
    earliest_end = max(
        30 + slope_lookback_weeks + prior_decline_weeks + base_weeks - 1,
        len(weekly) - lookback_weeks,
    )

    empty_conditions = {
        "prior_decline": False,
        "30_week_average_flattening": False,
        "sideways_base": False,
        "price_oscillates_around_30_week_average": False,
    }
    if len(weekly) <= earliest_end:
        return {
            "passed": False,
            "status": "INSUFFICIENT_DATA",
            "reason": "Insufficient completed weekly history for a prior decline, 30-week average, and base.",
            "lookback_bars": lookback_bars,
            "weekly_bars": int(len(weekly)),
            "base_date": None,
            "bars_ago": None,
            "conditions": empty_conditions,
        }

    latest_candidate = len(weekly) - 1
    for end in range(latest_candidate, earliest_end - 1, -1):
        base_start = end - base_weeks + 1
        prior_end = base_start - 1
        prior_start = prior_end - prior_decline_weeks + 1
        slope_start = prior_start - slope_lookback_weeks

        if slope_start < 29:
            continue
        base = weekly.iloc[base_start : end + 1]
        prior = weekly.iloc[prior_start : prior_end + 1]
        if len(base) != base_weeks or len(prior) != prior_decline_weeks:
            continue

        prior_price_change = (
            float(prior["close"].iloc[-1]) / float(prior["close"].iloc[0]) - 1.0
        ) * 100.0
        prior_ma_change = (
            float(ma30.iloc[prior_end]) / float(ma30.iloc[slope_start]) - 1.0
        ) * 100.0
        base_ma_change = (
            float(ma30.iloc[end]) / float(ma30.iloc[base_start]) - 1.0
        ) * 100.0
        base_net_change = (
            float(base["close"].iloc[-1]) / float(base["close"].iloc[0]) - 1.0
        ) * 100.0
        base_range = (
            float(base["high"].max()) / float(base["low"].min()) - 1.0
        ) * 100.0

        prior_decline = prior_price_change < 0 and prior_ma_change < 0
        ma_flattening = (
            prior_decline
            and abs(base_ma_change) < abs(prior_ma_change)
        )
        sideways = (
            prior_decline
            and abs(base_net_change) < abs(prior_price_change)
            and base_range < abs(prior_price_change)
        )
        base_close = base["close"]
        base_ma = ma30.iloc[base_start : end + 1]
        oscillates = bool((base_close > base_ma).any() and (base_close < base_ma).any())
        conditions = {
            "prior_decline": bool(prior_decline),
            "30_week_average_flattening": bool(ma_flattening),
            "sideways_base": bool(sideways),
            "price_oscillates_around_30_week_average": oscillates,
        }
        if not all(conditions.values()):
            continue

        early_volume = float(base["volume"].head(4).mean())
        late_volume = float(base["volume"].tail(4).mean())
        volume_dry_up = bool(late_volume < early_volume)
        late_volume_expansion = bool(late_volume > early_volume)
        base_index = base.index[-1]
        bars_ago = int((data.index > base_index).sum())
        return {
            "passed": True,
            "status": "PRIOR_STAGE1_CONFIRMED",
            "reason": (
                "A prior decline was followed by a sideways base around a "
                "flattening 30-week average."
            ),
            "lookback_bars": lookback_bars,
            "weekly_bars": int(len(weekly)),
            "base_date": str(base_index),
            "bars_ago": bars_ago,
            "support_floor": round(float(base["low"].min()), 4),
            "resistance_ceiling": round(float(base["high"].max()), 4),
            "base_range_pct": round(base_range, 2),
            "base_net_change_pct": round(base_net_change, 2),
            "prior_decline_pct": round(prior_price_change, 2),
            "ma30_week_change_during_base_pct": round(base_ma_change, 2),
            "ma30_week_prior_decline_pct": round(prior_ma_change, 2),
            "volume_context": {
                "early_base_average_weekly_volume": round(early_volume, 2),
                "late_base_average_weekly_volume": round(late_volume, 2),
                "volume_dry_up": volume_dry_up,
                "late_volume_expansion": late_volume_expansion,
                "qualification_role": "diagnostic_only",
            },
            "conditions": conditions,
        }

    return {
        "passed": False,
        "status": "NO_PRIOR_STAGE1_BASE",
        "reason": (
            "No prior decline followed by a sideways base around a flattening "
            "30-week average was found in the requested lookback."
        ),
        "lookback_bars": lookback_bars,
        "weekly_bars": int(len(weekly)),
        "base_date": None,
        "bars_ago": None,
        "conditions": empty_conditions,
    }


def analyze_institutional_accumulation(
    df: pd.DataFrame,
    daily_window: int = 50,
    weekly_window: int = 10,
    weekly_bars: int = 13,
) -> dict[str, Any]:
    """Return daily/weekly volume-participation diagnostics, not a hard gate."""
    data = _prepare_ohlcv(df)[["close", "volume"]]
    for name, value in (
        ("daily_window", daily_window),
        ("weekly_window", weekly_window),
        ("weekly_bars", weekly_bars),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if len(data) < daily_window + 2:
        return {
            "status": "INSUFFICIENT_DATA",
            "qualification_role": "diagnostic_only",
            "daily": {"available": False, "up_volume_days": 0, "down_volume_days": 0},
            "weekly": {"available": False, "up_volume_weeks": 0, "down_volume_weeks": 0},
            "reason": "Insufficient dated daily bars for volume diagnostics.",
        }

    daily_reference = data["volume"].shift(1).rolling(
        daily_window, min_periods=daily_window
    ).mean()
    daily_up = data["close"] > data["close"].shift(1)
    daily_down = data["close"] < data["close"].shift(1)
    daily_above = data["volume"] > daily_reference
    daily_eval = weekly_bars * 5
    daily_slice = slice(-daily_eval, None)
    up_days = int((daily_up.iloc[daily_slice] & daily_above.iloc[daily_slice]).sum())
    down_days = int((daily_down.iloc[daily_slice] & daily_above.iloc[daily_slice]).sum())
    daily_available = bool(
        len(data.iloc[daily_slice]) == daily_eval
        and daily_reference.iloc[daily_slice].notna().all()
    )

    weekly = _completed_weekly(data)
    weekly_reference = weekly["volume"].shift(1).rolling(
        weekly_window, min_periods=weekly_window
    ).mean()
    weekly_up = weekly["close"] > weekly["close"].shift(1)
    weekly_down = weekly["close"] < weekly["close"].shift(1)
    weekly_above = weekly["volume"] > weekly_reference
    up_weeks = int((weekly_up & weekly_above).tail(weekly_bars).sum())
    down_weeks = int((weekly_down & weekly_above).tail(weekly_bars).sum())
    weekly_reference_tail = weekly_reference.tail(weekly_bars)
    weekly_available = bool(
        len(weekly_reference_tail) == weekly_bars
        and weekly_reference_tail.notna().all()
    )

    def _direction(up: int, down: int) -> str:
        if up > down:
            return "FAVORABLE"
        if down > up:
            return "UNFAVORABLE"
        return "BALANCED"

    daily_status = _direction(up_days, down_days)
    weekly_status = _direction(up_weeks, down_weeks)
    if not daily_available or not weekly_available:
        status = "INSUFFICIENT_DATA"
    elif daily_status == weekly_status:
        status = daily_status
    else:
        status = "MIXED"

    return {
        "status": status,
        "qualification_role": "diagnostic_only",
        "daily": {
            "available": daily_available,
            "reference_window_bars": daily_window,
            "evaluated_bars": daily_eval,
            "up_volume_days": up_days,
            "down_volume_days": down_days,
            "status": daily_status,
        },
        "weekly": {
            "available": weekly_available,
            "reference_window_weeks": weekly_window,
            "evaluated_weeks": weekly_bars,
            "up_volume_weeks": up_weeks,
            "down_volume_weeks": down_weeks,
            "status": weekly_status,
        },
        "reason": (
            "Volume participation is diagnostic only: Weinstein describes "
            "volume as often quieter during the base, with possible expansion "
            "late in Stage 1."
        ),
    }


def evaluate_stage1_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Qualify the Stage 1 base; keep volume participation as context only."""
    base = find_prior_stage1_base(df)
    accumulation = analyze_institutional_accumulation(df)
    volume_status = str(accumulation.get("status") or "UNKNOWN").upper()
    passed = bool(base.get("passed"))
    return {
        **base,
        "passed": passed,
        "status": "STAGE1_BASE_CONFIRMED" if passed else "STAGE1_NOT_CONFIRMED",
        "stage_name": "BASING",
        "base_status": base.get("status"),
        "accumulation_passed": volume_status == "FAVORABLE",
        "institutional_accumulation": accumulation,
        "qualification_role": "stage_gate",
        "reason": (
            "Stage 1 base confirmed; volume participation is retained as context."
            if passed
            else base.get("reason", "Stage 1 base is not confirmed.")
        ),
    }


__all__ = [
    "find_prior_stage1_base",
    "analyze_institutional_accumulation",
    "evaluate_stage1_accumulation",
]
