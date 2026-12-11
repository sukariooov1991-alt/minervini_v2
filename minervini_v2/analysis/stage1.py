"""Mark Minervini Stage 1 context: qualitative neglect/consolidation.
The book describes sideways price action, often around the 200-day or 40-week
average, and generally quieter volume versus the preceding Stage 4 decline.
It does not prescribe numeric base widths, durations, slopes, or volume ratios.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from minervini_v2.data.market_time import current_trading_week_is_complete, last_trading_day_of_week, today_et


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
        raise ValueError("Stage 1 context requires a DatetimeIndex")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    for c in required:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(subset=list(required))
    if not np.isfinite(data[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV data must contain only finite values")
    if (data[["open","high","low","close"]] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("OHLC prices must be positive and volume non-negative")
    if ((data["high"] < data["low"]) | (data["open"] > data["high"]) |
        (data["open"] < data["low"]) | (data["close"] > data["high"]) |
        (data["close"] < data["low"])).any():
        raise ValueError("Invalid OHLC relationship")
    return data


def _completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    weekly = data.resample("W-FRI").agg(
        {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
    ).dropna(subset=["close"])
    if weekly.empty:
        return weekly
    today = today_et()
    week_end = today + pd.Timedelta(days=4-today.weekday())
    if not current_trading_week_is_complete() and weekly.index[-1].date() == week_end:
        weekly = weekly.iloc[:-1]
    else:
        expected = last_trading_day_of_week(weekly.index[-1].date())
        if expected is not None and data.index[-1].date() < expected:
            weekly = weekly.iloc[:-1]
    return weekly


def find_prior_stage1_base(df: pd.DataFrame) -> dict[str, Any]:
    """Expose MA200/MA40-week context; do not invent a numeric base detector."""
    data = _prepare_ohlcv(df)
    weekly = _completed_weekly(data)
    ma200 = data["close"].rolling(200, min_periods=200).mean()
    ma40w = weekly["close"].rolling(40, min_periods=40).mean()
    daily_ok = len(data) >= 200 and pd.notna(ma200.iloc[-1])
    weekly_ok = len(weekly) >= 40 and pd.notna(ma40w.iloc[-1])
    available = bool(daily_ok or weekly_ok)
    price = float(data["close"].iloc[-1])
    d = float(ma200.iloc[-1]) if daily_ok else None
    w = float(ma40w.iloc[-1]) if weekly_ok else None
    return {
        "available": available,
        "status": "QUALITATIVE_REVIEW_REQUIRED" if available else "INSUFFICIENT_DATA",
        "stage_name": "NEGLECT_CONSOLIDATION", "qualification_role": "diagnostic_only",
        "reason": ("Stage 1 is qualitative: review sideways price action around the 200-day "
                   "or 40-week average and volume versus the preceding Stage 4 decline. "
                   "The source supplies no numeric pass threshold." if available else
                   "Insufficient history for the 200-day or 40-week average context."),
        "price": round(price,4),
        "moving_averages": {"ma200_daily": round(d,4) if d is not None else None,
                            "ma40_weekly": round(w,4) if w is not None else None},
        "price_relationship": {
            "vs_ma200_daily": "ABOVE" if d is not None and price>d else "BELOW" if d is not None and price<d else "AT_OR_UNAVAILABLE",
            "vs_ma40_weekly": "ABOVE" if w is not None and price>w else "BELOW" if w is not None and price<w else "AT_OR_UNAVAILABLE"},
        "weekly_bars": int(len(weekly)),
        }


def analyze_institutional_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Measure weekly price/volume evidence consistent with accumulation.

    All outputs are descriptive. The source does not prescribe a fixed
    lookback, volume multiple, or pass threshold, so no qualification gate
    is created here.
    """
    weekly = _completed_weekly(_prepare_ohlcv(df))
    if len(weekly) < 2:
        return {
            "status": "INSUFFICIENT_DATA",
            "qualification_role": "diagnostic_only",
            "weeks_analyzed": int(len(weekly)),
            "up_weeks": 0,
            "down_weeks": 0,
            "average_up_week_volume": None,
            "average_down_week_volume": None,
            "reason": "At least two completed weekly bars are required.",
        }

    previous_close = weekly["close"].shift(1)
    up = weekly["close"] > previous_close
    down = weekly["close"] < previous_close
    flat = ~(up | down) & previous_close.notna()
    up_weeks, down_weeks = weekly.loc[up], weekly.loc[down]
    up_volume = up_weeks["volume"]
    down_volume = down_weeks["volume"]
    avg_up_volume = float(up_volume.mean()) if not up_volume.empty else None
    avg_down_volume = float(down_volume.mean()) if not down_volume.empty else None
    avg_all_volume = float(weekly["volume"].iloc[1:].mean())

    def _mean_or_none(values: pd.Series) -> float | None:
        return float(values.mean()) if not values.empty else None

    up_return = ((weekly["close"] / previous_close) - 1.0) * 100.0
    up_return_mean = _mean_or_none(up_return.loc[up])
    down_return_mean = _mean_or_none(up_return.loc[down])
    up_volume_total = float(up_volume.sum())
    down_volume_total = float(down_volume.sum())
    directional_volume_total = up_volume_total + down_volume_total
    up_volume_share = (
        up_volume_total / directional_volume_total * 100.0
        if directional_volume_total > 0 else None
    )
    volume_ratio = (
        avg_up_volume / avg_down_volume
        if avg_up_volume is not None and avg_down_volume not in (None, 0.0)
        else None
    )

    # Close location within each completed week's high-low range is a
    # descriptive measure of where that week's demand/supply battle ended.
    week_range = (weekly["high"] - weekly["low"]).replace(0, np.nan)
    close_location = ((weekly["close"] - weekly["low"]) / week_range) * 100.0
    up_close_location = _mean_or_none(close_location.loc[up])
    down_close_location = _mean_or_none(close_location.loc[down])

    above_average = weekly["volume"] > avg_all_volume
    high_volume_up = int((up & above_average).sum())
    high_volume_down = int((down & above_average).sum())
    status = (
        "INCOMPLETE_COMPARISON"
        if avg_up_volume is None or avg_down_volume is None
        else "UP_WEEKS_AVERAGE_VOLUME_HIGHER"
        if avg_up_volume > avg_down_volume
        else "DOWN_WEEKS_AVERAGE_VOLUME_HIGHER"
        if avg_up_volume < avg_down_volume
        else "AVERAGES_EQUAL"
    )

    return {
        "status": status,
        "qualification_role": "diagnostic_only",
        "weeks_analyzed": int(len(weekly) - 1),
        "up_weeks": int(up.sum()),
        "down_weeks": int(down.sum()),
        "unchanged_weeks": int(flat.sum()),
        "average_up_week_volume": round(avg_up_volume, 2) if avg_up_volume is not None else None,
        "average_down_week_volume": round(avg_down_volume, 2) if avg_down_volume is not None else None,
        "up_to_down_average_volume_ratio": round(volume_ratio, 3) if volume_ratio is not None else None,
        "up_week_share_of_directional_volume_pct": round(up_volume_share, 2) if up_volume_share is not None else None,
        "average_weekly_volume_reference": round(avg_all_volume, 2),
        "up_weeks_on_above_average_volume": high_volume_up,
        "down_weeks_on_above_average_volume": high_volume_down,
        "average_up_week_return_pct": round(up_return_mean, 3) if up_return_mean is not None else None,
        "average_down_week_return_pct": round(down_return_mean, 3) if down_return_mean is not None else None,
        "average_up_week_close_location_pct": round(up_close_location, 2) if up_close_location is not None else None,
        "average_down_week_close_location_pct": round(down_close_location, 2) if down_close_location is not None else None,
        "volume_reference_scope": "ALL_AVAILABLE_COMPLETED_WEEKS_EXCLUDING_FIRST_COMPARISON_BAR",
        "reason": (
            "Measures relative volume on advancing versus declining weeks, "
            "the frequency of above-average-volume weeks, weekly price progress, "
            "and close location. These are observable accumulation clues, not "
            "proof of institutional identity and not a pass/fail filter."
        ),
    }


def evaluate_stage1_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Return qualitative Stage 1 context; never block a stock on this module."""
    return {**find_prior_stage1_base(df),
            "institutional_accumulation":analyze_institutional_accumulation(df),
            "accumulation_passed":None,"qualification_role":"diagnostic_only"}


__all__=["find_prior_stage1_base","analyze_institutional_accumulation","evaluate_stage1_accumulation"]
