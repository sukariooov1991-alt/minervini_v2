"""
VCP detector implementing the user's original range-contraction and breakout rules.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


VERSION = "3.0.0"


def _prepare_ohlcv(data: Any) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    aliases = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }
    required = ("open", "high", "low", "close", "volume")
    missing = [column for column in required if column not in aliases]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    frame = data[[aliases[column] for column in required]].copy()
    frame.columns = list(required)

    if isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]

    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=list(required))

    if len(frame) < 65:
        raise ValueError(
            f"At least 65 daily OHLCV bars are required; received {len(frame)}."
        )
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (frame["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (
        (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
        | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
    ).any():
        raise ValueError("Invalid OHLC relationship")
    return frame


def _range_pct(window: pd.DataFrame) -> float:
    floor = float(window["low"].min())
    if floor <= 0:
        raise ValueError("Contraction range has a non-positive low")
    return (
        float(window["high"].max()) - floor
    ) / floor


def analyze_vcp(data: Any) -> dict[str, Any]:
    """
    Apply the supplied VCP reference:
    - prior 60/25/10-bar ranges must contract successively;
    - the 10-bar range must be <= 10%;
    - prior 10-bar average volume < 85% of prior 50-bar volume average;
    - prior 5-bar average volume < 80% of prior 50-bar volume average;
    - close must be within -2.5% to +3.5% of the prior 10-bar pivot
      and above SMA50;
    - breakout requires close > pivot and current volume > 1.4 * prior V50.
    """
    frame = _prepare_ohlcv(data)
    prior = frame.iloc[:-1]
    latest = frame.iloc[-1]

    window_60 = prior.tail(60)
    window_25 = prior.tail(25)
    window_10 = prior.tail(10)
    window_5 = prior.tail(5)
    if len(window_60) != 60 or len(window_25) != 25 or len(window_10) != 10 or len(window_5) != 5:
        raise ValueError("Insufficient prior bars for VCP contraction windows")

    r60 = _range_pct(window_60)
    r25 = _range_pct(window_25)
    r10 = _range_pct(window_10)
    contraction = bool(r60 > r25 > r10 and r10 <= 0.10)

    volume_50 = float(prior["volume"].tail(50).mean())
    average_volume_10 = float(window_10["volume"].mean())
    average_volume_5 = float(window_5["volume"].mean())
    dry_up_10 = bool(volume_50 > 0 and average_volume_10 < 0.85 * volume_50)
    dry_up_5 = bool(volume_50 > 0 and average_volume_5 < 0.80 * volume_50)
    dry_up = bool(dry_up_10 and dry_up_5)

    pivot_position = window_10["high"].to_numpy().argmax()
    pivot_index = frame.index.get_loc(window_10.index[pivot_position])
    pivot_date = window_10.index[pivot_position]
    pivot = float(window_10["high"].iloc[pivot_position])

    close = float(latest["close"])
    current_volume = float(latest["volume"])
    distance_from_pivot = (pivot - close) / pivot
    near_pivot = bool(-0.025 <= distance_from_pivot <= 0.035)

    sma50 = frame["close"].rolling(50, min_periods=50).mean()
    sma50_value = float(sma50.iloc[-1])
    above_sma50 = bool(close > sma50_value)

    breakout_close_above = bool(close > pivot)
    breakout_volume_expanding = bool(
        volume_50 > 0 and current_volume > 1.4 * volume_50
    )
    breakout = bool(breakout_close_above and breakout_volume_expanding)

    conditions = {
        "contract": contraction,
        "dry": dry_up,
        "near": near_pivot,
        "above": above_sma50,
        "breakout": breakout,
    }
    is_vcp = all(conditions.values())

    if is_vcp:
        state = "VCP_BREAKOUT"
    elif contraction and dry_up and near_pivot and above_sma50:
        state = "VCP_WAITING_BREAKOUT"
    elif contraction and dry_up:
        state = "VCP_FORMING"
    else:
        state = "NO_VCP_DETECTED"

    depth_checks = [bool(r60 > r25), bool(r25 > r10)]
    volume_checks = [dry_up_10, dry_up_5]
    contractions_pct = {
        "60_bar": round(r60 * 100.0, 4),
        "25_bar": round(r25 * 100.0, 4),
        "10_bar": round(r10 * 100.0, 4),
    }

    reason = (
        "All five VCP reference conditions passed, including breakout."
        if is_vcp
        else "VCP reference conditions not all satisfied: "
        + ", ".join(key for key, passed in conditions.items() if not passed)
    )

    return {
        "version": VERSION,
        "is_vcp": bool(is_vcp),
        "pattern_state": state,
        "breakout_triggered_today": breakout,
        "close": close,
        "pivot_resistance": pivot,
        "contractions_pct": contractions_pct,
        "contraction_count": 3 if contraction else 0,
        "swings": [],
        "contractions": [
            {"window": 60, "depth_pct": contractions_pct["60_bar"]},
            {"window": 25, "depth_pct": contractions_pct["25_bar"]},
            {"window": 10, "depth_pct": contractions_pct["10_bar"]},
        ],
        "conditions": conditions,
        "price_contraction": {
            "successive_depths_decrease": all(depth_checks),
            "depth_decrease_checks": depth_checks,
            "final_contraction_tight": bool(r10 <= 0.10),
        },
        "volume_contraction": {
            "average_volume_decreases_each_contraction": dry_up,
            "volume_decrease_checks": volume_checks,
            "final_contraction_average_volume": average_volume_10,
            "final_five_bar_average_volume": average_volume_5,
            "reference_50_bar_average_volume": volume_50,
            "final_contraction_below_50_bar_average": dry_up,
        },
        "pivot": {
            "price": pivot,
            "bar_index": int(pivot_index),
            "date": str(pivot_date),
        },
        "breakout": {
            "evaluated": True,
            "close_above_pivot": breakout_close_above,
            "volume_expanding_vs_reference": breakout_volume_expanding,
            "confirmed": breakout,
        },
        "metrics": {
            "sma50": sma50_value,
            "distance_from_pivot_pct": round(distance_from_pivot * 100.0, 4),
            "volume_50_prior": volume_50,
            "average_volume_10_prior": average_volume_10,
            "average_volume_5_prior": average_volume_5,
        },
        "reason": reason,
    }


def vcp_path_passed(vcp_result: dict[str, Any]) -> bool:
    """A VCP path passes only when all five source conditions pass."""
    return bool(vcp_result.get("is_vcp"))


__all__ = ["analyze_vcp", "vcp_path_passed"]
