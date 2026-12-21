from __future__ import annotations

from typing import Any
import pandas as pd

from ._core import (
    _base_report,
    _pct_change,
    _finish,
    _validate_int,
    _positive_number,
    _validate_threshold,
)


def detect_weinstein_stage3(
    weekly: pd.DataFrame,
    *,
    prior_advance_min_pct: float = 20.0,
    range_lookback: int = 26,
    max_flat_ma_slope_pct: float = 3.5,
    max_sideways_change_pct: float = 20.0,
    threshold: float = 65.0,
) -> dict[str, Any]:
    """Diagnose a topping/distribution area following a prior advance.

    Volatility, price/MA crossings and heavier down-week volume are supporting
    observations. Their numeric cutoffs are implementation diagnostics, not
    fixed source rules.
    """
    prior_advance_min_pct = _positive_number("prior_advance_min_pct", prior_advance_min_pct)
    range_lookback = _validate_int("range_lookback", range_lookback, minimum=13)
    max_flat_ma_slope_pct = _positive_number("max_flat_ma_slope_pct", max_flat_ma_slope_pct)
    max_sideways_change_pct = _positive_number("max_sideways_change_pct", max_sideways_change_pct)
    threshold = _validate_threshold(threshold)

    required = max(43, range_lookback * 2)
    missing = _base_report("STAGE_3", weekly, required)
    if missing:
        return missing

    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    prior = weekly["Close"].iloc[-2 * range_lookback:-range_lookback]
    current_window = weekly.iloc[-range_lookback:]
    prior_advance = _pct_change(prior, len(prior) - 1)
    base_change = _pct_change(current_window["Close"], range_lookback - 1)
    slope = (
        (float(ma30.iloc[-1]) / float(ma30.iloc[-5]) - 1.0) * 100
        if float(ma30.iloc[-5]) > 0 else None
    )
    distance = (
        (float(weekly["Close"].iloc[-1]) / float(ma30.iloc[-1]) - 1.0) * 100
    )

    last13 = weekly.iloc[-13:]
    down = last13.loc[last13["Close"].diff() < 0, "Volume"].mean()
    up = last13.loc[last13["Close"].diff() > 0, "Volume"].mean()
    distribution_ratio = (
        float(down / up)
        if pd.notna(down) and pd.notna(up) and up > 0 else None
    )

    # Weinstein describes Stage 3 as choppy, with price moving above and below
    # a flattening 30-week average. Record these characteristics explicitly.
    ma_gap = weekly["Close"] - ma30
    recent_gap = ma_gap.tail(13).dropna()
    signs = recent_gap.map(lambda value: 1 if value > 0 else -1 if value < 0 else 0)
    nonzero_signs = signs[signs != 0]
    ma_crossings = int((nonzero_signs != nonzero_signs.shift()).sum() - 1) if len(nonzero_signs) > 1 else 0

    recent_range = (
        (last13["High"] - last13["Low"]) / last13["Close"]
    ).replace([float("inf"), -float("inf")], pd.NA).dropna()
    prior_range_window = weekly.iloc[-39:-13]
    prior_range = (
        (prior_range_window["High"] - prior_range_window["Low"])
        / prior_range_window["Close"]
    ).replace([float("inf"), -float("inf")], pd.NA).dropna()
    recent_range_avg = float(recent_range.mean()) if not recent_range.empty else None
    prior_range_avg = float(prior_range.mean()) if not prior_range.empty else None
    range_expansion_ratio = (
        recent_range_avg / prior_range_avg
        if recent_range_avg is not None and prior_range_avg not in (None, 0)
        else None
    )

    conditions = {
        "substantial_preceding_advance": (
            prior_advance is not None and prior_advance >= prior_advance_min_pct
        ),
        "30_week_average_flattening": (
            slope is not None and abs(slope) <= max_flat_ma_slope_pct
        ),
        "sideways_or_topping_price_action": (
            base_change is not None and abs(base_change) <= max_sideways_change_pct
        ),
        "price_interacting_with_30_week_average": abs(distance) <= 15.0,
        "heavier_volume_on_down_weeks": (
            distribution_ratio is not None and distribution_ratio > 1.0
        ),
    }
    weights = {
        "substantial_preceding_advance": 25,
        "30_week_average_flattening": 25,
        "sideways_or_topping_price_action": 20,
        "price_interacting_with_30_week_average": 15,
        "heavier_volume_on_down_weeks": 15,
    }
    return _finish(
        "STAGE_3",
        conditions,
        weights,
        {
            "preceding_advance_pct": prior_advance,
            "topping_window_weeks": range_lookback,
            "topping_window_change_pct": base_change,
            "topping_range_high": float(current_window["High"].max()),
            "topping_range_low": float(current_window["Low"].min()),
            "price_distance_from_ma30_pct": round(distance, 3),
            "down_week_vs_up_week_average_volume_ratio": distribution_ratio,
            "price_30_week_ma_crossings_last_13w": ma_crossings,
            "average_weekly_range_last_13w_pct": (
                round(recent_range_avg * 100, 3)
                if recent_range_avg is not None else None
            ),
            "prior_26w_average_weekly_range_pct": (
                round(prior_range_avg * 100, 3)
                if prior_range_avg is not None else None
            ),
            "weekly_range_expansion_ratio": (
                round(range_expansion_ratio, 3)
                if range_expansion_ratio is not None else None
            ),
            "choppiness_and_volatility_are_supporting_diagnostics": True,
        },
        threshold,
        (
            "substantial_preceding_advance",
            "30_week_average_flattening",
            "sideways_or_topping_price_action",
        ),
    )
