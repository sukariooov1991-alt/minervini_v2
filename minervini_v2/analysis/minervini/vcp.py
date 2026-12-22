"""Minervini-style Volatility Contraction Pattern analysis.

The detector looks for two to six successive peak-to-trough contractions
whose depths shrink from left to right, with lower volume in later
contractions. The source describes these relationships qualitatively; it
does not prescribe fixed 60/25/10-day windows or a universal volume multiple.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..ohlcv_validation import validate_daily_ohlcv


VERSION = "6.1.0"
LOOKBACK_BARS = 300  # Up to 60 weeks of daily bars, matching Minervini's described footprint range.
MINIMUM_CONTRACTIONS = 2
MAXIMUM_CONTRACTIONS = 6
PIVOT_LEFT_BARS = 2
PIVOT_RIGHT_BARS = 2
VOLUME_BASELINE_WINDOW = 50


def _prepare_ohlcv(data: Any) -> pd.DataFrame:
    return validate_daily_ohlcv(data, min_rows=81)


def _confirmed_swings(
    frame: pd.DataFrame,
    left: int = PIVOT_LEFT_BARS,
    right: int = PIVOT_RIGHT_BARS,
) -> tuple[list[int], list[int]]:
    """Return confirmed swing-high and swing-low positions without lookahead."""
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    swing_highs: list[int] = []
    swing_lows: list[int] = []
    for index in range(left, len(frame) - right):
        high_window = highs[index - left : index + right + 1]
        low_window = lows[index - left : index + right + 1]
        if (
            highs[index] == float(np.max(high_window))
            and np.count_nonzero(high_window == highs[index]) == 1
        ):
            swing_highs.append(index)
        if (
            lows[index] == float(np.min(low_window))
            and np.count_nonzero(low_window == lows[index]) == 1
        ):
            swing_lows.append(index)
    return swing_highs, swing_lows


def _contraction_sequence(frame: pd.DataFrame) -> list[dict[str, Any]]:
    swing_highs, swing_lows = _confirmed_swings(frame)
    contractions: list[dict[str, Any]] = []
    for first_high, next_high in zip(swing_highs, swing_highs[1:]):
        troughs = [position for position in swing_lows if first_high < position < next_high]
        if not troughs:
            continue
        trough = min(troughs, key=lambda position: float(frame["low"].iloc[position]))
        high_price = float(frame["high"].iloc[first_high])
        low_price = float(frame["low"].iloc[trough])
        if high_price <= 0 or low_price <= 0 or low_price >= high_price:
            continue
        segment = frame.iloc[first_high : trough + 1]
        contractions.append(
            {
                "high_index": first_high,
                "low_index": trough,
                "high_date": str(frame.index[first_high]),
                "low_date": str(frame.index[trough]),
                "high_price": high_price,
                "low_price": low_price,
                "depth_pct": (high_price - low_price) / high_price * 100.0,
                "average_volume": float(segment["volume"].mean()),
                "volume": float(segment["volume"].sum()),
            }
        )
    return contractions


def _decreasing_suffix(
    contractions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Choose the longest recent suffix of 2-6 strictly shallower contractions."""
    if len(contractions) < MINIMUM_CONTRACTIONS:
        return []
    maximum = min(MAXIMUM_CONTRACTIONS, len(contractions))
    for count in range(maximum, MINIMUM_CONTRACTIONS - 1, -1):
        candidate = contractions[-count:]
        depths = [item["depth_pct"] for item in candidate]
        if all(left > right for left, right in zip(depths, depths[1:])):
            return candidate
    return []


def analyze_vcp(
    data: Any,
    allow_breakout: bool = True,
    *,
    breakout_volume_multiple: float = 1.5,
    max_total_depth_pct: float = 35.0,
    max_final_contraction_depth_pct: float = 10.0,
) -> dict[str, Any]:
    """Detect forming and confirmed VCP structures from completed prior bars.

    Current bar data is excluded from swing construction, pivot calculation,
    and the 50-bar volume reference. It is used only for the current price
    and, when session-eligible, breakout-volume confirmation.
    """
    if not isinstance(allow_breakout, bool):
        raise ValueError("allow_breakout must be a boolean")
    for name, value in (
        ("breakout_volume_multiple", breakout_volume_multiple),
        ("max_total_depth_pct", max_total_depth_pct),
        ("max_final_contraction_depth_pct", max_final_contraction_depth_pct),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    if breakout_volume_multiple <= 1.0:
        raise ValueError("breakout_volume_multiple must be > 1.0")
    frame = _prepare_ohlcv(data)
    prior = frame.iloc[:-1]
    lookback = prior.tail(LOOKBACK_BARS)
    if len(lookback) < VOLUME_BASELINE_WINDOW:
        raise ValueError("Insufficient prior bars for VCP swing and volume analysis")

    contractions_all = _contraction_sequence(lookback)
    contractions = _decreasing_suffix(contractions_all)
    latest = frame.iloc[-1]
    close = float(latest["close"])
    current_volume = float(latest["volume"])
    sma50 = float(frame["close"].rolling(50, min_periods=50).mean().iloc[-1])
    volume_reference = float(prior["volume"].tail(VOLUME_BASELINE_WINDOW).mean())

    if contractions:
        last_low_index = int(contractions[-1]["low_index"])
        pivot_window = lookback.iloc[last_low_index + 1 :]
        pivot_index = pivot_window["high"].idxmax() if not pivot_window.empty else None
        pivot = float(pivot_window.loc[pivot_index, "high"]) if pivot_index is not None else None
        final_low = float(contractions[-1]["low_price"])
        depths = [float(item["depth_pct"]) for item in contractions]
        volumes = [float(item["average_volume"]) for item in contractions]
        decreasing_depths = bool(
            len(depths) >= MINIMUM_CONTRACTIONS
            and all(left > right for left, right in zip(depths, depths[1:]))
        )
        final_contraction_tight = bool(
            depths and depths[-1] <= max_final_contraction_depth_pct
        )
        total_depth_pct = (
            (float(contractions[0]["high_price"]) - final_low)
            / float(contractions[0]["high_price"]) * 100.0
            if final_low > 0 else float("inf")
        )
        total_depth_within_limit = bool(total_depth_pct <= max_total_depth_pct)
        contract = bool(
            decreasing_depths and final_contraction_tight and total_depth_within_limit
        )
        # Depth limits are configurable screening proxies, not fixed
        # percentages mandated by Minervini.
        # The final contraction must show lower average volume than the
        # first contraction as well as drying below the prior 50-bar baseline.
        # This is an operational VCP volume-progression check, not a universal
        # numeric rule stated by Minervini.
        dry_up = bool(
            len(volumes) >= MINIMUM_CONTRACTIONS
            and volumes[-1] < volumes[0]
            and volumes[-1] < volume_reference
        )
    else:
        pivot_index = None
        pivot = None
        final_low = None
        depths = []
        volumes = []
        decreasing_depths = False
        final_contraction_tight = False
        total_depth_pct = None
        total_depth_within_limit = False
        contract = False
        dry_up = False

    above_sma50 = bool(close > sma50)
    near_pivot = bool(
        pivot is not None
        and final_low is not None
        and close <= pivot
        and close >= final_low
    )
    breakout_close_above = bool(pivot is not None and close > pivot)
    breakout_volume_ratio = current_volume / volume_reference if volume_reference > 0 else None
    breakout_volume_expanding = bool(
        breakout_volume_ratio is not None
        and breakout_volume_ratio >= breakout_volume_multiple
    )
    breakout_candidate = bool(
        breakout_close_above
        and breakout_volume_expanding
        and contract
        and dry_up
        and above_sma50
    )
    breakout = bool(allow_breakout and breakout_candidate)

    conditions = {
        "contract": contract,
        "decreasing_contraction_depths": decreasing_depths,
        "final_contraction_tight": final_contraction_tight,
        "total_base_depth_within_limit": total_depth_within_limit,
        "dry": dry_up,
        "near": near_pivot,
        "above": above_sma50,
        "breakout": breakout,
    }
    is_vcp = bool(breakout)
    if is_vcp:
        state = "VCP_BREAKOUT"
    elif (
        contract and dry_up and above_sma50
        and (near_pivot or breakout_close_above)
    ):
        # A move above the pivot is still waiting until both session
        # eligibility and breakout-volume confirmation are satisfied.
        state = "VCP_WAITING_BREAKOUT"
    elif contract:
        state = "VCP_FORMING"
    else:
        state = "NO_VCP_DETECTED"

    contraction_details = [
        {
            "label": f"T{index + 1}",
            "high_index": int(item["high_index"]),
            "low_index": int(item["low_index"]),
            "high_date": item["high_date"],
            "low_date": item["low_date"],
            "high_price": round(float(item["high_price"]), 4),
            "low_price": round(float(item["low_price"]), 4),
            "depth_pct": round(float(item["depth_pct"]), 4),
            "average_volume": round(float(item["average_volume"]), 2),
        }
        for index, item in enumerate(contractions)
    ]
    failed = [name for name in ("contract", "dry", "above", "breakout") if not conditions[name]]
    reason = (
        "Two to six progressively shallower contractions, a tight final "
        "contraction, final-contraction volume below the first contraction "
        "and its 50-bar average, "
        "price above SMA50, and a pivot breakout with the configured volume "
        "multiple were confirmed."
        if is_vcp
        else (
            "The VCP structure and price/volume breakout candidate are present; "
            "final confirmation is deferred until the daily candle closes."
            if not allow_breakout and breakout_candidate
            else (
                "Price is above the VCP pivot, but breakout volume has not reached "
                f"{breakout_volume_multiple:.2f}x the prior 50-bar average."
                if (
                    breakout_close_above and not breakout_volume_expanding
                )
                else "VCP is not fully confirmed; unmet conditions: " + ", ".join(failed)
            )
        )
    )

    return {
        "version": VERSION,
        "is_vcp": is_vcp,
        "pattern_state": state,
        "breakout_triggered_today": is_vcp,
        "intraday_breakout_candidate": breakout_candidate,
        "close": close,
        "pivot_resistance": round(pivot, 4) if pivot is not None else None,
        "contractions_pct": [round(value, 4) for value in depths],
        "contractions": contraction_details,
        "contraction_count": len(contraction_details),
        "final_contraction_low": round(final_low, 4) if final_low is not None else None,
        "conditions": conditions,
        "price_contraction": {
            "successive_depths_decrease": decreasing_depths,
            "final_contraction_at_most_limit": final_contraction_tight,
            "total_base_depth_pct": round(total_depth_pct, 4) if total_depth_pct is not None else None,
            "total_base_depth_within_limit": total_depth_within_limit,
            "depths_pct": [round(value, 4) for value in depths],
        },
        "volume_contraction": {
            "contraction_average_volumes": [round(value, 2) for value in volumes],
            "successive_average_volumes_decline": bool(
                len(volumes) >= MINIMUM_CONTRACTIONS
                and all(left > right for left, right in zip(volumes, volumes[1:]))
            ),
            "final_contraction_below_first": bool(
                len(volumes) >= 2 and volumes[-1] < volumes[0]
            ),
            "final_contraction_below_50_bar_average": bool(
                volumes and volumes[-1] < volume_reference
            ),
            "reference_50_bar_average_volume": round(volume_reference, 2),
        },
        "pivot": {
            "price": round(pivot, 4) if pivot is not None else None,
            "date": str(pivot_index) if pivot_index is not None else None,
        },
        "breakout": {
            "evaluated": bool(allow_breakout),
            "session_eligible": bool(allow_breakout),
            "candidate": breakout_candidate,
            "close_above_pivot": breakout_close_above,
            "volume_expanding_vs_reference": breakout_volume_expanding,
            "volume_multiple_required": float(breakout_volume_multiple),
            "volume_ratio": round(breakout_volume_ratio, 4) if breakout_volume_ratio is not None else None,
            "confirmed": breakout,
        },
        "metrics": {
            "sma50": round(sma50, 4),
            "total_base_depth_pct": round(total_depth_pct, 4) if total_depth_pct is not None else None,
            "final_contraction_depth_pct": round(depths[-1], 4) if depths else None,
            "distance_from_pivot_pct": (
                round((pivot - close) / pivot * 100.0, 4)
                if pivot is not None else None
            ),
            "volume_50_prior": round(volume_reference, 2),
            "swing_contractions_found": len(contractions_all),
        },
        "reason": reason,
    }


def vcp_path_passed(vcp_result: dict[str, Any]) -> bool:
    """A VCP entry path passes only when breakout confirmation is complete."""
    return bool(vcp_result.get("is_vcp"))


__all__ = ["analyze_vcp", "vcp_path_passed"]
