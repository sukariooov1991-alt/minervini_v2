"""
Minervini-style Volatility Contraction Pattern detector.

A VCP is identified from successive swing-high to swing-low corrections,
not from overlapping fixed-length price ranges. The detector looks for
2–6 contractions that tighten from left to right, accompanied by quieter
volume, followed by a pivot breakout on expanding volume.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


VERSION = "4.0.0"
DEFAULT_LOOKBACK_BARS = 180
DEFAULT_PIVOT_WINDOW = 2
MIN_CONTRACTIONS = 2
MAX_CONTRACTIONS = 6
MAX_SUCCESSIVE_DEPTH_RATIO = 0.75
BREAKOUT_VOLUME_MULTIPLE = 1.40
PIVOT_PROXIMITY_BELOW_PCT = 3.5
MAX_CHASE_ABOVE_PIVOT_PCT = 2.5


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

    if len(frame) < 51:
        raise ValueError(
            f"At least 51 daily OHLCV bars are required for 50 completed reference bars and the current session; received {len(frame)}."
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


def _find_swing_points(
    frame: pd.DataFrame,
    pivot_window: int = DEFAULT_PIVOT_WINDOW,
) -> list[dict[str, Any]]:
    """Find confirmed local highs/lows; right-side bars confirm each pivot."""
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    points: list[dict[str, Any]] = []

    for index in range(pivot_window, len(frame) - pivot_window):
        left_highs = highs[index - pivot_window:index]
        right_highs = highs[index + 1:index + pivot_window + 1]
        left_lows = lows[index - pivot_window:index]
        right_lows = lows[index + 1:index + pivot_window + 1]

        is_high = highs[index] >= left_highs.max() and highs[index] > right_highs.max()
        is_low = lows[index] <= left_lows.min() and lows[index] < right_lows.min()
        if is_high == is_low:
            continue

        point = {
            "kind": "H" if is_high else "L",
            "index": index,
            "price": float(highs[index] if is_high else lows[index]),
        }
        if points and points[-1]["kind"] == point["kind"]:
            previous = points[-1]
            more_extreme = (
                point["price"] > previous["price"]
                if point["kind"] == "H"
                else point["price"] < previous["price"]
            )
            if more_extreme:
                points[-1] = point
        else:
            points.append(point)

    if points and points[0]["kind"] == "L":
        points = points[1:]
    return points


def _empty_result(frame: pd.DataFrame, reason: str) -> dict[str, Any]:
    latest = frame.iloc[-1]
    return {
        "version": VERSION,
        "is_vcp": False,
        "pattern_state": "NO_VCP_DETECTED",
        "breakout_triggered_today": False,
        "close": float(latest["close"]),
        "pivot_resistance": None,
        "contractions_pct": {},
        "contractions": [],
        "contraction_count": 0,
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
            "average_volume_decreases_each_contraction": False,
            "volume_decrease_checks": [],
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


def analyze_vcp(
    data: Any,
    lookback_bars: int = DEFAULT_LOOKBACK_BARS,
    pivot_window: int = DEFAULT_PIVOT_WINDOW,
    max_successive_depth_ratio: float = MAX_SUCCESSIVE_DEPTH_RATIO,
    breakout_volume_multiple: float = BREAKOUT_VOLUME_MULTIPLE,
) -> dict[str, Any]:
    """
    Detect 2–6 successive high-to-low contractions.

    The 0.75 contraction ratio is a configurable screening tolerance around
    Minervini's rule of thumb that each later correction is roughly half the
    prior correction. It is not presented as an exact rule from the book.
    """
    frame = _prepare_ohlcv(data)
    if lookback_bars < 30:
        raise ValueError("lookback_bars must be at least 30")
    if pivot_window < 1:
        raise ValueError("pivot_window must be positive")
    if not 0 < max_successive_depth_ratio < 1:
        raise ValueError("max_successive_depth_ratio must be between 0 and 1")
    if breakout_volume_multiple <= 0:
        raise ValueError("breakout_volume_multiple must be positive")

    # The latest bar is the possible breakout bar. It must not define the
    # historical contractions, pivot, or volume reference.
    prior = frame.iloc[:-1].tail(lookback_bars)
    latest = frame.iloc[-1]
    if len(prior) < 50:
        raise ValueError("At least 50 completed bars are required for the VCP volume baseline")

    points = _find_swing_points(prior, pivot_window=pivot_window)
    contractions: list[dict[str, Any]] = []
    for left, right in zip(points, points[1:]):
        if left["kind"] != "H" or right["kind"] != "L":
            continue
        high_price = float(left["price"])
        low_price = float(right["price"])
        if high_price <= low_price or high_price <= 0:
            continue
        depth_pct = (high_price - low_price) / high_price * 100.0
        high_index = int(left["index"])
        low_index = int(right["index"])
        segment = prior.iloc[high_index:low_index + 1]
        contractions.append({
            "label": f"T{len(contractions) + 1}",
            "high_index": high_index,
            "low_index": low_index,
            "high_date": str(prior.index[high_index]),
            "low_date": str(prior.index[low_index]),
            "high_price": high_price,
            "low_price": low_price,
            "depth_pct": depth_pct,
            "duration_bars": low_index - high_index,
            "average_volume": float(segment["volume"].mean()),
        })

    contractions = contractions[-MAX_CONTRACTIONS:]
    if len(contractions) < MIN_CONTRACTIONS:
        return _empty_result(
            frame,
            "A valid VCP needs at least two successive swing-high to swing-low contractions.",
        )

    depths = [item["depth_pct"] for item in contractions]
    depth_ratios = [
        depths[index] / depths[index - 1]
        for index in range(1, len(depths))
        if depths[index - 1] > 0
    ]
    depth_checks = [
        ratio <= max_successive_depth_ratio for ratio in depth_ratios
    ]
    price_contracts = bool(depth_checks and all(depth_checks))

    volumes = [item["average_volume"] for item in contractions]
    volume_checks = [
        volumes[index] < volumes[index - 1]
        for index in range(1, len(volumes))
    ]
    volume_50 = float(prior["volume"].tail(50).mean())
    final_volume_below_average = bool(
        volume_50 > 0 and volumes[-1] < volume_50
    )
    dry_up = bool(
        volume_checks
        and all(volume_checks)
        and final_volume_below_average
    )

    final_low_index = contractions[-1]["low_index"]
    recovery = prior.iloc[final_low_index + 1:]
    if recovery.empty:
        pivot_index = contractions[-1]["high_index"]
        pivot = contractions[-1]["high_price"]
        pivot_date = prior.index[pivot_index]
    else:
        pivot_offset = int(recovery["high"].to_numpy().argmax())
        pivot_index = final_low_index + 1 + pivot_offset
        pivot = float(recovery["high"].iloc[pivot_offset])
        pivot_date = recovery.index[pivot_offset]

    close = float(latest["close"])
    current_volume = float(latest["volume"])
    distance_from_pivot = (pivot - close) / pivot
    near_pivot = bool(
        -MAX_CHASE_ABOVE_PIVOT_PCT / 100.0
        <= distance_from_pivot
        <= PIVOT_PROXIMITY_BELOW_PCT / 100.0
    )

    sma50 = frame["close"].rolling(50, min_periods=50).mean()
    sma50_value = float(sma50.iloc[-1])
    above_sma50 = bool(close > sma50_value)
    breakout_close_above = bool(close > pivot)
    breakout_volume_expanding = bool(
        volume_50 > 0
        and current_volume > breakout_volume_multiple * volume_50
    )
    breakout = bool(
        price_contracts
        and dry_up
        and near_pivot
        and above_sma50
        and breakout_close_above
        and breakout_volume_expanding
    )

    conditions = {
        "contract": price_contracts,
        "dry": dry_up,
        "near": near_pivot,
        "above": above_sma50,
        "breakout": bool(breakout_close_above and breakout_volume_expanding),
    }
    if breakout:
        state = "VCP_BREAKOUT"
    elif price_contracts and dry_up and near_pivot and above_sma50:
        state = "VCP_WAITING_BREAKOUT"
    elif price_contracts and dry_up:
        state = "VCP_FORMING"
    else:
        state = "NO_VCP_DETECTED"

    contractions_pct = {
        item["label"]: round(item["depth_pct"], 4)
        for item in contractions
    }
    contraction_details = [
        {
            **item,
            "high_price": round(item["high_price"], 4),
            "low_price": round(item["low_price"], 4),
            "depth_pct": round(item["depth_pct"], 4),
            "average_volume": round(item["average_volume"], 2),
            "depth_ratio_vs_previous": (
                round(depth_ratios[index - 1], 4) if index else None
            ),
            "volume_lower_than_previous": (
                volume_checks[index - 1] if index else None
            ),
        }
        for index, item in enumerate(contractions)
    ]

    is_vcp = bool(
        conditions["contract"]
        and conditions["dry"]
        and conditions["near"]
        and conditions["above"]
        and breakout
    )
    failed = [key for key, passed in conditions.items() if not passed]
    reason = (
        "Successive price contractions, declining contraction volume, a tight pivot area, and an expanding-volume breakout were confirmed."
        if is_vcp
        else "VCP is not fully confirmed; unmet conditions: " + ", ".join(failed)
    )

    return {
        "version": VERSION,
        "is_vcp": is_vcp,
        "pattern_state": state,
        "breakout_triggered_today": breakout,
        "close": close,
        "pivot_resistance": round(pivot, 4),
        "contractions_pct": contractions_pct,
        "contractions": contraction_details,
        "contraction_count": len(contractions),
        "conditions": conditions,
        "price_contraction": {
            "successive_depths_decrease": price_contracts,
            "depth_decrease_checks": depth_checks,
            "depth_ratios": [round(value, 4) for value in depth_ratios],
            "final_contraction_tight": bool(price_contracts),
        },
        "volume_contraction": {
            "average_volume_decreases_each_contraction": bool(
                volume_checks and all(volume_checks)
            ),
            "volume_decrease_checks": volume_checks,
            "contraction_average_volumes": [
                round(value, 2) for value in volumes
            ],
            "final_contraction_below_50_bar_average": final_volume_below_average,
            "final_contraction_average_volume": round(volumes[-1], 2),
            "reference_50_bar_average_volume": round(volume_50, 2),
        },
        "pivot": {
            "price": round(pivot, 4),
            "bar_index": int(pivot_index),
            "date": str(pivot_date),
        },
        "breakout": {
            "evaluated": True,
            "close_above_pivot": breakout_close_above,
            "volume_expanding_vs_reference": breakout_volume_expanding,
            "volume_multiple": breakout_volume_multiple,
            "confirmed": breakout,
        },
        "metrics": {
            "sma50": round(sma50_value, 4),
            "distance_from_pivot_pct": round(distance_from_pivot * 100.0, 4),
            "volume_50_prior": round(volume_50, 2),
        },
        "reason": reason,
    }


def vcp_path_passed(vcp_result: dict[str, Any]) -> bool:
    """A VCP path passes only when all source-aligned conditions pass."""
    return bool(vcp_result.get("is_vcp"))


__all__ = ["analyze_vcp", "vcp_path_passed"]
