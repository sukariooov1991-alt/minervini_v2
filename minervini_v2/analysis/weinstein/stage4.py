from __future__ import annotations

from typing import Any
import pandas as pd

from ._core import _base_report, _pct_change, _finish, _validate_int, _validate_threshold


def _confirmed_swing_points(series: pd.Series, window: int = 2, kind: str = "high") -> list[tuple[int, float]]:
    """Return weekly pivots only after the required bars on both sides exist."""
    values = series.to_numpy(dtype=float)
    points: list[tuple[int, float]] = []
    for index in range(window, len(values) - window):
        section = values[index - window:index + window + 1]
        center = values[index]
        if kind == "high":
            confirmed = center == float(section.max()) and int((section == center).sum()) == 1
        elif kind == "low":
            confirmed = center == float(section.min()) and int((section == center).sum()) == 1
        else:
            raise ValueError("kind must be 'high' or 'low'")
        if confirmed:
            points.append((index, float(center)))
    return points


def detect_weinstein_stage4(weekly: pd.DataFrame, *, structure_lookback: int = 13,
                            threshold: float = 70.0) -> dict[str, Any]:
    structure_lookback = _validate_int("structure_lookback", structure_lookback, minimum=8)
    threshold = _validate_threshold(threshold)
    required = max(43, structure_lookback + 30)
    missing = _base_report("STAGE_4", weekly, required)
    if missing:
        return missing
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    current = float(weekly["Close"].iloc[-1])
    average = float(ma30.iloc[-1])
    slope = (average / float(ma30.iloc[-14]) - 1.0) * 100 if float(ma30.iloc[-14]) > 0 else None
    trend_13w = _pct_change(weekly["Close"], 13)
    recent = weekly.tail(structure_lookback)
    swing_highs = _confirmed_swing_points(recent["High"], window=2, kind="high")
    swing_lows = _confirmed_swing_points(recent["Low"], window=2, kind="low")
    lower_highs = (
        len(swing_highs) >= 2
        and swing_highs[-1][1] < swing_highs[-2][1]
    )
    lower_lows = (
        len(swing_lows) >= 2
        and swing_lows[-1][1] < swing_lows[-2][1]
    )
    prior_support = float(weekly["Low"].iloc[-27:-1].min())
    support_break = current < prior_support
    conditions = {
        "price_below_30_week_average": current < average,
        "30_week_average_declining": slope is not None and slope < 0,
        "negative_13_week_price_trend": trend_13w is not None and trend_13w < 0,
        "lower_highs_and_lower_lows": lower_highs and lower_lows,
        "breakdown_below_prior_26_week_support": support_break,
    }
    weights = {"price_below_30_week_average": 30, "30_week_average_declining": 30,
               "negative_13_week_price_trend": 20, "lower_highs_and_lower_lows": 10,
               "breakdown_below_prior_26_week_support": 10}
    return _finish("STAGE_4", conditions, weights, {
        "current_close": current, "ma30": average, "ma30_slope_13w_pct": slope,
        "price_return_13w_pct": trend_13w, "lower_highs": lower_highs,
        "lower_lows": lower_lows,
        "confirmed_swing_highs_last_two": [point[1] for point in swing_highs[-2:]],
        "confirmed_swing_lows_last_two": [point[1] for point in swing_lows[-2:]],
        "swing_window_weeks": 2,
        "price_structure_confirmed": bool(lower_highs and lower_lows),
        "prior_26_week_support": prior_support,
        "support_breakdown": support_break,
    }, threshold, ("price_below_30_week_average", "30_week_average_declining",
                   "negative_13_week_price_trend"))


