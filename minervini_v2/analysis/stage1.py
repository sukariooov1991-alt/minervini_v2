"""Operational Stage 1 detector based on Mark Minervini's neglect/consolidation phase.

The book describes a sideways base around the 200-day/40-week average with
generally quieter volume. Numeric cutoffs below are transparent implementation
proxies, not thresholds stated by Minervini.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete, last_trading_day_of_week, today_et,
)

STAGE1_PROXY = {
    "minimum_completed_weeks": 26,
    "base_lookback_weeks": 26,
    "maximum_base_range_pct": 30.0,
    "maximum_net_drift_pct": 15.0,
    "ma200_proximity_pct": 10.0,
    "minimum_weeks_near_ma200_pct": 60.0,
    "recent_volume_weeks": 4,
    "comparison_volume_weeks": 13,
    "maximum_recent_to_prior_volume_ratio": 0.85,
    "stage4_context_decline_pct": 20.0,
}


def _prepare_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    aliases = {str(c).strip().lower(): c for c in df.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in aliases]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")
    data = df[[aliases[c] for c in required]].copy()
    data.columns = list(required)
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Stage 1 requires a DatetimeIndex")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=list(required))
    if data.empty or not np.isfinite(data[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Stage 1 OHLCV data must be finite and non-empty")
    if (data[["open", "high", "low", "close"]] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("OHLC prices must be positive and volume non-negative")
    if ((data["high"] < data["low"]) | (data["open"] > data["high"]) |
        (data["open"] < data["low"]) | (data["close"] > data["high"]) |
        (data["close"] < data["low"])).any():
        raise ValueError("Invalid OHLC relationship")
    return data


def _completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    weekly = data.resample("W-FRI").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna(subset=["close"])
    if weekly.empty:
        return weekly
    today = today_et()
    week_end = today + pd.Timedelta(days=4 - today.weekday())
    if not current_trading_week_is_complete() and weekly.index[-1].date() == week_end:
        weekly = weekly.iloc[:-1]
    else:
        expected = last_trading_day_of_week(weekly.index[-1].date())
        if expected is not None and data.index[-1].date() < expected:
            weekly = weekly.iloc[:-1]
    return weekly


def find_prior_stage1_base(df: pd.DataFrame) -> dict[str, Any]:
    """Classify a current 26-week consolidation using explicit proxy thresholds."""
    data = _prepare_ohlcv(df)
    weekly = _completed_weekly(data)
    ma200 = data["close"].rolling(200, min_periods=200).mean()
    available = len(data) >= 200 and pd.notna(ma200.iloc[-1])
    result: dict[str, Any] = {
        "available": bool(available),
        "passed": False if available else None,
        "status": "INSUFFICIENT_DATA",
        "stage_name": "NEGLECT_CONSOLIDATION",
        "qualification_role": "stage_classification",
        "qualification_source": "stage1_operational_proxy",
        "reason": "At least 200 daily bars and 26 completed weekly bars are required.",
        "proxy_thresholds": dict(STAGE1_PROXY),
        "moving_averages": {
            "ma200_daily": round(float(ma200.iloc[-1]), 4) if available else None,
            "ma40_weekly": None,
        },
        "weekly_bars": int(len(weekly)),
        "conditions": {
            "sideways_base": None,
            "price_oscillates_around_ma200": None,
            "volume_contracts": None,
            "prior_stage4_decline_context": None,
        },
        "metrics": {},
    }
    if not available or len(weekly) < STAGE1_PROXY["minimum_completed_weeks"]:
        result["passed"] = None
        result["status"] = "INSUFFICIENT_DATA"
        result["reason"] = (
            "At least 200 daily bars and 26 completed weekly bars are required."
        )
        return result

    base = weekly.tail(STAGE1_PROXY["base_lookback_weeks"])
    base_low = float(base["low"].min())
    base_high = float(base["high"].max())
    base_range_pct = (base_high / base_low - 1.0) * 100.0
    net_drift_pct = abs(float(base["close"].iloc[-1]) / float(base["close"].iloc[0]) - 1.0) * 100.0

    weekly_ma200 = ma200.reindex(base.index, method="ffill")
    valid_ma = weekly_ma200.notna() & (weekly_ma200 > 0)
    proximity_pct = ((base["close"] / weekly_ma200 - 1.0).abs() * 100.0).where(valid_ma)
    near_ma_pct = float((proximity_pct <= STAGE1_PROXY["ma200_proximity_pct"]).sum() / max(int(valid_ma.sum()), 1) * 100.0)
    ma40w = weekly["close"].rolling(40, min_periods=40).mean()
    ma40_value = float(ma40w.iloc[-1]) if pd.notna(ma40w.iloc[-1]) else None

    recent_volume = float(base["volume"].tail(STAGE1_PROXY["recent_volume_weeks"]).mean())
    prior_stage4_window = weekly.iloc[
        -(STAGE1_PROXY["base_lookback_weeks"] + STAGE1_PROXY["comparison_volume_weeks"]):
        -STAGE1_PROXY["base_lookback_weeks"]
    ]
    prior_volume = (
        float(prior_stage4_window["volume"].mean())
        if len(prior_stage4_window) >= STAGE1_PROXY["comparison_volume_weeks"]
        else None
    )
    volume_ratio = recent_volume / prior_volume if prior_volume is not None and prior_volume > 0 else None

    sideways = (
        base_range_pct <= STAGE1_PROXY["maximum_base_range_pct"]
        and net_drift_pct <= STAGE1_PROXY["maximum_net_drift_pct"]
    )
    around_ma = near_ma_pct >= STAGE1_PROXY["minimum_weeks_near_ma200_pct"]
    volume_contracts = volume_ratio is not None and volume_ratio <= STAGE1_PROXY["maximum_recent_to_prior_volume_ratio"]

    # Stage 4 is described as a common predecessor, not a mandatory Stage 1 rule.
    prior = prior_stage4_window
    prior_stage4_decline = None
    if len(prior) >= STAGE1_PROXY["comparison_volume_weeks"]:
        prior_peak = float(prior["high"].max())
        prior_trough = float(prior["low"].min())
        prior_stage4_decline = (prior_peak - prior_trough) / prior_peak * 100.0 >= STAGE1_PROXY["stage4_context_decline_pct"]

    conditions = {
        "sideways_base": bool(sideways),
        "price_oscillates_around_ma200": bool(around_ma),
        "volume_contracts": bool(volume_contracts),
        "prior_stage4_decline_context": prior_stage4_decline,
    }
    passed = bool(sideways and around_ma and volume_contracts)
    result.update({
        "passed": passed,
        "status": "STAGE1_CONFIRMED" if passed else "STAGE1_NOT_CONFIRMED",
        "reason": (
            "Base meets the operational sideways, MA200-proximity, and volume-contraction tests."
            if passed else "One or more operational Stage 1 consolidation tests did not pass."
        ),
        "conditions": conditions,
        "metrics": {
            "base_range_pct": round(base_range_pct, 2),
            "absolute_net_drift_pct": round(net_drift_pct, 2),
            "weeks_with_close_within_10pct_of_ma200_pct": round(near_ma_pct, 2),
            "recent_4_week_average_volume": round(recent_volume, 2),
            "prior_stage4_13_week_average_volume": round(prior_volume, 2) if prior_volume is not None else None,
            "recent_to_prior_volume_ratio": round(volume_ratio, 3) if volume_ratio is not None else None,
            "base_low": round(base_low, 4),
            "base_high": round(base_high, 4),
        },
        "moving_averages": {
            "ma200_daily": round(float(ma200.iloc[-1]), 4),
            "ma40_weekly": round(ma40_value, 4) if ma40_value is not None else None,
        },
    })
    return result


def analyze_institutional_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Measure weekly demand/supply clues; not proof of institutional identity."""
    weekly = _completed_weekly(_prepare_ohlcv(df))
    if len(weekly) < 2:
        return {
            "status": "INSUFFICIENT_DATA", "qualification_role": "diagnostic_only",
            "weeks_analyzed": int(len(weekly)), "up_weeks": 0, "down_weeks": 0,
            "average_up_week_volume": None, "average_down_week_volume": None,
            "reason": "At least two completed weekly bars are required.",
        }
    previous = weekly["close"].shift(1)
    up = weekly["close"] > previous
    down = weekly["close"] < previous
    up_volume, down_volume = weekly.loc[up, "volume"], weekly.loc[down, "volume"]
    avg_up = float(up_volume.mean()) if not up_volume.empty else None
    avg_down = float(down_volume.mean()) if not down_volume.empty else None
    avg_all = float(weekly["volume"].iloc[1:].mean())
    high_volume = weekly["volume"] > avg_all
    up_return = ((weekly["close"] / previous) - 1.0) * 100.0
    down_return = ((weekly["close"] / previous) - 1.0) * 100.0
    ranges = (weekly["high"] - weekly["low"]).replace(0, np.nan)
    close_location = (weekly["close"] - weekly["low"]) / ranges * 100.0
    up_total, down_total = float(up_volume.sum()), float(down_volume.sum())
    total = up_total + down_total
    ratio = avg_up / avg_down if avg_up is not None and avg_down not in (None, 0.0) else None
    return {
        "status": "UP_WEEKS_AVERAGE_VOLUME_HIGHER" if avg_up is not None and avg_down is not None and avg_up > avg_down else "DOWN_WEEKS_AVERAGE_VOLUME_HIGHER" if avg_up is not None and avg_down is not None and avg_up < avg_down else "INCOMPLETE_COMPARISON",
        "qualification_role": "diagnostic_only",
        "weeks_analyzed": int(len(weekly) - 1),
        "up_weeks": int(up.sum()), "down_weeks": int(down.sum()),
        "average_up_week_volume": round(avg_up, 2) if avg_up is not None else None,
        "average_down_week_volume": round(avg_down, 2) if avg_down is not None else None,
        "up_to_down_average_volume_ratio": round(ratio, 3) if ratio is not None else None,
        "up_week_share_of_directional_volume_pct": round(up_total / total * 100.0, 2) if total > 0 else None,
        "average_weekly_volume_reference": round(avg_all, 2),
        "up_weeks_on_above_average_volume": int((up & high_volume).sum()),
        "down_weeks_on_above_average_volume": int((down & high_volume).sum()),
        "average_up_week_return_pct": round(float(up_return.loc[up].mean()), 3) if up.any() else None,
        "average_down_week_return_pct": round(float(down_return.loc[down].mean()), 3) if down.any() else None,
        "average_up_week_close_location_pct": round(float(close_location.loc[up].mean()), 2) if up.any() else None,
        "average_down_week_close_location_pct": round(float(close_location.loc[down].mean()), 2) if down.any() else None,
        "volume_reference_scope": "ALL_AVAILABLE_COMPLETED_WEEKS_EXCLUDING_FIRST_COMPARISON_BAR",
        "reason": "Observable weekly demand/supply evidence; this does not identify the traders behind volume.",
    }


def evaluate_stage1_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Compatibility wrapper retained for the scanner's Stage 1 interface."""
    return find_prior_stage1_base(df)


__all__ = ["find_prior_stage1_base", "analyze_institutional_accumulation", "evaluate_stage1_accumulation"]
