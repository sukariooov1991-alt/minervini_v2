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


def detect_weinstein_stage2(
    weekly: pd.DataFrame,
    *,
    breakout_lookback: int = 26,
    min_breakout_volume_ratio: float = 2.0,
    threshold: float = 70.0,
) -> dict[str, Any]:
    """Diagnose the advancing stage, including continuation after breakout.

    A fresh resistance breakout and its volume confirmation are evidence of
    entry into Stage 2. They are not required to be repeated every week while
    an established advancing structure remains above a rising 30-week average.
    """
    breakout_lookback = _validate_int("breakout_lookback", breakout_lookback, minimum=13)
    min_breakout_volume_ratio = _positive_number(
        "min_breakout_volume_ratio",
        min_breakout_volume_ratio,
        allow_zero=False,
    )
    if min_breakout_volume_ratio <= 1.0:
        raise ValueError(
            "min_breakout_volume_ratio must be > 1.0 to represent volume expansion"
        )
    threshold = _validate_threshold(threshold)

    required = max(43, breakout_lookback + 1)
    missing = _base_report("STAGE_2", weekly, required)
    if missing:
        return missing

    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    current = float(weekly["Close"].iloc[-1])
    average = float(ma30.iloc[-1])
    slope = (
        (average / float(ma30.iloc[-14]) - 1.0) * 100
        if float(ma30.iloc[-14]) > 0 else None
    )
    trend_13w = _pct_change(weekly["Close"], 13)

    recent_structure = weekly.tail(4)
    prior_structure = weekly.iloc[-8:-4]
    higher_highs = bool(
        len(prior_structure) == 4
        and float(recent_structure["High"].max())
        > float(prior_structure["High"].max())
    )
    higher_lows = bool(
        len(prior_structure) == 4
        and float(recent_structure["Low"].min())
        > float(prior_structure["Low"].min())
    )

    prior_high = float(
        weekly["High"].iloc[-(breakout_lookback + 1):-1].max()
    )
    breakout = current > prior_high

    prior_volume = float(weekly["Volume"].iloc[-5:-1].mean())
    volume_ratio = (
        float(weekly["Volume"].iloc[-1]) / prior_volume
        if prior_volume > 0 else None
    )
    prior_four_week_volume = float(weekly["Volume"].iloc[-8:-4].mean())
    recent_four_week_volume = float(weekly["Volume"].iloc[-4:].mean())
    buildup_ratio = (
        recent_four_week_volume / prior_four_week_volume
        if prior_four_week_volume > 0 else None
    )

    # Weinstein describes two breakout-demand patterns:
    # (1) a one-week volume spike around 2x the recent average; or
    # (2) a multi-week volume build-up around 2x the earlier average, with
    #     some further increase in the breakout week.
    volume_spike_confirmed = (
        volume_ratio is not None
        and volume_ratio >= min_breakout_volume_ratio
    )
    volume_buildup_confirmed = (
        buildup_ratio is not None
        and buildup_ratio >= 2.0
        and float(weekly["Volume"].iloc[-1])
        > float(weekly["Volume"].iloc[-2])
    )
    volume_confirmed = breakout and (
        volume_spike_confirmed or volume_buildup_confirmed
    )

    conditions = {
        "price_above_30_week_average": current > average,
        "30_week_average_rising": slope is not None and slope > 0,
        "positive_13_week_price_trend": (
            trend_13w is not None and trend_13w > 0
        ),
        "breakout_above_prior_resistance": breakout,
        "breakout_volume_expansion": volume_confirmed,
    }
    weights = {
        "price_above_30_week_average": 35,
        "30_week_average_rising": 35,
        "positive_13_week_price_trend": 20,
        "breakout_above_prior_resistance": 5,
        "breakout_volume_expansion": 5,
    }

    established_advance = (
        conditions["price_above_30_week_average"]
        and conditions["30_week_average_rising"]
        and conditions["positive_13_week_price_trend"]
    )
    if breakout and volume_confirmed:
        stage2_phase = "NEW_BREAKOUT_VOLUME_CONFIRMED"
    elif breakout:
        stage2_phase = "BREAKOUT_WITHOUT_FULL_VOLUME_CONFIRMATION"
    elif established_advance:
        stage2_phase = "ADVANCING_CONTINUATION"
    else:
        stage2_phase = "STAGE_2_NOT_ESTABLISHED"

    return _finish(
        "STAGE_2",
        conditions,
        weights,
        {
            "current_close": current,
            "ma30": average,
            "ma30_slope_13w_pct": slope,
            "price_return_13w_pct": trend_13w,
            "higher_highs_last_4w_vs_prior_4w": higher_highs,
            "higher_lows_last_4w_vs_prior_4w": higher_lows,
            "higher_highs_higher_lows_supporting_evidence": bool(
                higher_highs and higher_lows
            ),
            "prior_resistance": prior_high,
            "breakout": breakout,
            "stage2_phase": stage2_phase,
            "latest_volume_vs_previous_4_week_average": volume_ratio,
            "recent_4w_vs_prior_4w_volume_ratio": buildup_ratio,
            "breakout_volume_spike_confirmed": volume_spike_confirmed,
            "breakout_volume_buildup_confirmed": volume_buildup_confirmed,
            "breakout_volume_confirmed": volume_confirmed,
            "breakout_volume_ratio_threshold": min_breakout_volume_ratio,
            "breakout_volume_buildup_ratio_threshold": 2.0,
            "volume_confirmation_is_required_each_week": False,
        },
        threshold,
        (
            "price_above_30_week_average",
            "30_week_average_rising",
            "positive_13_week_price_trend",
        ),
    )
