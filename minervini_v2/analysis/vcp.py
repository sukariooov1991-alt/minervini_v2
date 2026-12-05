"""VCP detector implementing the user's supplied 60/25/10-window rules."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


VERSION = "5.0.0"
LONG_WINDOW = 60
MID_WINDOW = 25
SHORT_WINDOW = 10
DRY_VOLUME_WINDOW = 5
VOLUME_BASELINE_WINDOW = 50
MAX_FINAL_RANGE_PCT = 0.10
VOLUME_10_MAX_RATIO = 0.85
VOLUME_5_MAX_RATIO = 0.80
PIVOT_BELOW_PCT = 0.035
PIVOT_ABOVE_PCT = 0.025
BREAKOUT_VOLUME_MULTIPLE = 1.40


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

    if len(frame) < LONG_WINDOW + 1:
        raise ValueError(
            f"At least {LONG_WINDOW + 1} daily OHLCV bars are required "
            f"({LONG_WINDOW} prior bars plus the current bar); received {len(frame)}."
        )
    if not all(
        math.isfinite(float(value))
        for value in frame[list(required)].to_numpy().ravel()
    ):
        raise ValueError("OHLCV data contains non-finite values")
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


def _window_range(window: pd.DataFrame) -> float:
    lowest_low = float(window["low"].min())
    if lowest_low <= 0:
        raise ValueError("Window low must be positive")
    return (float(window["high"].max()) - lowest_low) / lowest_low


def _window_details(label: str, window: pd.DataFrame, depth: float) -> dict[str, Any]:
    high_index = window["high"].idxmax()
    low_index = window["low"].idxmin()
    return {
        "label": label,
        "window_bars": len(window),
        "high_index": int(window.index.get_loc(high_index)),
        "low_index": int(window.index.get_loc(low_index)),
        "high_date": str(high_index),
        "low_date": str(low_index),
        "high_price": round(float(window.loc[high_index, "high"]), 4),
        "low_price": round(float(window.loc[low_index, "low"]), 4),
        "depth_pct": round(depth * 100.0, 4),
        "average_volume": round(float(window["volume"].mean()), 2),
    }


def _empty_result(frame: pd.DataFrame, reason: str) -> dict[str, Any]:
    latest = frame.iloc[-1]
    return {
        "version": VERSION,
        "is_vcp": False,
        "pattern_state": "INSUFFICIENT_DATA_OR_INVALID",
        "breakout_triggered_today": False,
        "close": float(latest["close"]),
        "pivot_resistance": None,
        "contractions_pct": {},
        "contractions": [],
        "contraction_count": 0,
        "final_contraction_low": None,
        "conditions": {
            "contract": False,
            "dry": False,
            "near": False,
            "above": False,
            "breakout": False,
        },
        "price_contraction": {
            "successive_depths_decrease": False,
            "depth_decrease_checks": [],
            "final_contraction_tight": False,
        },
        "volume_contraction": {
            "a10_below_85pct_v50": False,
            "a5_below_80pct_v50": False,
            "final_contraction_below_50_bar_average": False,
        },
        "pivot": {"price": None, "bar_index": None, "date": None},
        "breakout": {
            "evaluated": True,
            "close_above_pivot": False,
            "volume_expanding_vs_reference": False,
            "confirmed": False,
        },
        "metrics": {"sma50": None, "volume_50_prior": None},
        "reason": reason,
    }


def analyze_vcp(data: Any, allow_breakout: bool = True) -> dict[str, Any]:
    """
    Apply the supplied VCP formula exactly. Set allow_breakout=False outside
    the regular US session so extended-hours quotes can update price plans
    without confirming a daily breakout.
    - Compare prior 60-, 25-, and 10-bar high-low ranges.
    - Require r60 > r25 > r10 and r10 <= 10%.
    - Require prior 10-bar average volume < 85% of prior 50-bar average,
      and prior 5-bar average volume < 80% of that same baseline.
    - Pivot is the highest high in the prior 10 bars.
    - Current close must be within -2.5% to +3.5% of the pivot and above SMA50.
    - Breakout requires current close above pivot and current volume > 1.4x
      the prior 50-bar average.
    """
    frame = _prepare_ohlcv(data)
    prior = frame.iloc[:-1]
    latest = frame.iloc[-1]

    window_60 = prior.tail(LONG_WINDOW)
    window_25 = prior.tail(MID_WINDOW)
    window_10 = prior.tail(SHORT_WINDOW)
    window_5 = prior.tail(DRY_VOLUME_WINDOW)
    volume_50_window = prior.tail(VOLUME_BASELINE_WINDOW)

    r60 = _window_range(window_60)
    r25 = _window_range(window_25)
    r10 = _window_range(window_10)
    contract = bool(
        r60 > r25 > r10
        and r10 <= MAX_FINAL_RANGE_PCT
    )

    volume_50 = float(volume_50_window["volume"].mean())
    average_volume_10 = float(window_10["volume"].mean())
    average_volume_5 = float(window_5["volume"].mean())
    a10_below = bool(
        volume_50 > 0
        and average_volume_10 < VOLUME_10_MAX_RATIO * volume_50
    )
    a5_below = bool(
        volume_50 > 0
        and average_volume_5 < VOLUME_5_MAX_RATIO * volume_50
    )
    dry_up = bool(a10_below and a5_below)

    pivot_index = window_10["high"].idxmax()
    pivot = float(window_10.loc[pivot_index, "high"])
    close = float(latest["close"])
    current_volume = float(latest["volume"])
    distance_from_pivot = (pivot - close) / pivot
    near_pivot = bool(
        -PIVOT_ABOVE_PCT <= distance_from_pivot <= PIVOT_BELOW_PCT
    )

    sma50_series = frame["close"].rolling(50, min_periods=50).mean()
    sma50 = float(sma50_series.iloc[-1])
    above_sma50 = bool(close > sma50)

    breakout_close_above = bool(close > pivot)
    breakout_volume_expanding = bool(
        volume_50 > 0
        and current_volume > BREAKOUT_VOLUME_MULTIPLE * volume_50
    )
    breakout = bool(
        allow_breakout
        and breakout_close_above
        and breakout_volume_expanding
    )

    conditions = {
        "contract": contract,
        "dry": dry_up,
        "near": near_pivot,
        "above": above_sma50,
        "breakout": breakout,
    }
    is_vcp = all(conditions.values())

    if is_vcp:
        state = "VCP_BREAKOUT"
    elif contract and dry_up and near_pivot and above_sma50:
        state = "VCP_WAITING_BREAKOUT"
    elif contract and dry_up:
        state = "VCP_FORMING"
    else:
        state = "NO_VCP_DETECTED"

    contractions = [
        _window_details("60D", window_60, r60),
        _window_details("25D", window_25, r25),
        _window_details("10D", window_10, r10),
    ]
    final_contraction_low = float(window_10["low"].min())
    depth_checks = [r25 < r60, r10 < r25]
    failed = [name for name, passed in conditions.items() if not passed]
    reason = (
        "The supplied 60/25/10 contraction, 10/5-bar volume dry-up, "
        "pivot proximity, SMA50, and breakout-volume conditions passed."
        if is_vcp
        else "VCP is not fully confirmed; unmet conditions: " + ", ".join(failed)
    )

    return {
        "version": VERSION,
        "is_vcp": bool(is_vcp),
        "pattern_state": state,
        "breakout_triggered_today": bool(is_vcp),
        "close": close,
        "pivot_resistance": round(pivot, 4),
        "contractions_pct": {
            "60D": round(r60 * 100.0, 4),
            "25D": round(r25 * 100.0, 4),
            "10D": round(r10 * 100.0, 4),
        },
        "contractions": contractions,
        "contraction_count": 3,
        "final_contraction_low": round(final_contraction_low, 4),
        "conditions": conditions,
        "price_contraction": {
            "successive_depths_decrease": contract,
            "depth_decrease_checks": depth_checks,
            "depth_ratios": [
                round(r25 / r60, 4) if r60 else None,
                round(r10 / r25, 4) if r25 else None,
            ],
            "final_contraction_tight": bool(r10 <= MAX_FINAL_RANGE_PCT),
        },
        "volume_contraction": {
            "a10_below_85pct_v50": a10_below,
            "a5_below_80pct_v50": a5_below,
            "average_volume_10": round(average_volume_10, 2),
            "average_volume_5": round(average_volume_5, 2),
            "final_contraction_below_50_bar_average": bool(
                average_volume_10 < volume_50
            ),
            "reference_50_bar_average_volume": round(volume_50, 2),
        },
        "pivot": {
            "price": round(pivot, 4),
            "bar_index": int(prior.index.get_loc(pivot_index)),
            "date": str(pivot_index),
        },
        "breakout": {
            "evaluated": bool(allow_breakout),
            "session_eligible": bool(allow_breakout),
            "close_above_pivot": breakout_close_above,
            "volume_expanding_vs_reference": breakout_volume_expanding,
            "volume_multiple": BREAKOUT_VOLUME_MULTIPLE,
            "volume_ratio": (
                round(current_volume / volume_50, 4) if volume_50 > 0 else None
            ),
            "confirmed": breakout,
        },
        "metrics": {
            "sma50": round(sma50, 4),
            "distance_from_pivot_pct": round(distance_from_pivot * 100.0, 4),
            "range_60_pct": round(r60 * 100.0, 4),
            "range_25_pct": round(r25 * 100.0, 4),
            "range_10_pct": round(r10 * 100.0, 4),
            "volume_50_prior": round(volume_50, 2),
        },
        "reason": reason,
    }


def vcp_path_passed(vcp_result: dict[str, Any]) -> bool:
    """A VCP path passes only when all supplied conditions pass."""
    return bool(vcp_result.get("is_vcp"))


__all__ = ["analyze_vcp", "vcp_path_passed"]
