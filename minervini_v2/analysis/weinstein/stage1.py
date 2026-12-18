from __future__ import annotations

from typing import Any
import pandas as pd

from ._core import _base_report, _pct_change, _finish


def detect_weinstein_stage1(weekly: pd.DataFrame, *, base_weeks: int = 26,
                            previous_weeks: int = 26, threshold: float = 70.0) -> dict[str, Any]:
    required = 30 + base_weeks + previous_weeks
    missing = _base_report("STAGE_1", weekly, required)
    if missing:
        return missing
    base = weekly.tail(base_weeks)
    previous = weekly.iloc[-(base_weeks + previous_weeks):-base_weeks]
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    ma_at_base_start = float(ma30.iloc[-(base_weeks + 1)])
    ma_before_base = float(ma30.iloc[-(base_weeks + 14)])
    prior_ma_slope = (ma_at_base_start / ma_before_base - 1.0) * 100 if ma_before_base > 0 else None
    current_ma_slope = (float(ma30.iloc[-1]) / float(ma30.iloc[-5]) - 1.0) * 100 if float(ma30.iloc[-5]) > 0 else None
    base_change = _pct_change(base["Close"], base_weeks - 1)
    prior_change = _pct_change(previous["Close"], previous_weeks - 1)
    base_width = (float(base["High"].max()) / float(base["Low"].min()) - 1.0) * 100
    distance = (float(weekly["Close"].iloc[-1]) / float(ma30.iloc[-1]) - 1.0) * 100
    half = max(1, base_weeks // 2)
    early_volume = float(base["Volume"].iloc[:half].mean())
    late_volume = float(base["Volume"].iloc[-half:].mean())
    volume_ratio = late_volume / early_volume if early_volume > 0 else None
    conditions = {
        "preceding_price_decline": prior_change is not None and prior_change <= -10.0,
        "preceding_30_week_average_declining": prior_ma_slope is not None and prior_ma_slope < 0,
        "sideways_base": base_change is not None and abs(base_change) <= 15.0,
        "base_range_not_excessively_wide": base_width <= 40.0,
        "30_week_average_flattening": current_ma_slope is not None and abs(current_ma_slope) <= 3.5,
        "price_near_30_week_average": abs(distance) <= 15.0,
        "volume_drying_up": volume_ratio is not None and volume_ratio < 1.0,
    }
    weights = {"preceding_price_decline": 15, "preceding_30_week_average_declining": 10,
               "sideways_base": 20, "base_range_not_excessively_wide": 10,
               "30_week_average_flattening": 25, "price_near_30_week_average": 15,
               "volume_drying_up": 5}
    return _finish("STAGE_1", conditions, weights, {
        "base_period_weeks": base_weeks, "previous_period_weeks": previous_weeks,
        "base_high": float(base["High"].max()), "base_low": float(base["Low"].min()),
        "base_width_pct": round(base_width, 3), "base_change_pct": base_change,
        "preceding_period_change_pct": prior_change, "preceding_ma30_slope_pct": prior_ma_slope,
        "ma30_slope_4w_pct": current_ma_slope, "price_distance_from_ma30_pct": round(distance, 3),
        "base_late_vs_early_volume_ratio": round(volume_ratio, 4) if volume_ratio is not None else None,
    }, threshold, ("preceding_price_decline", "preceding_30_week_average_declining",
                   "sideways_base", "30_week_average_flattening"))


