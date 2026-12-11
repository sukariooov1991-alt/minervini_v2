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


def find_prior_stage1_base(df: pd.DataFrame, **_legacy_options) -> dict[str, Any]:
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
        "passed": False, "available": available,
        "status": "QUALITATIVE_REVIEW_REQUIRED" if available else "INSUFFICIENT_DATA",
        "base_status": "QUALITATIVE_REVIEW_REQUIRED" if available else "INSUFFICIENT_DATA",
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
        "conditions": {}, "weekly_bars": int(len(weekly)),
        "base_date": None, "bars_ago": None, "support_floor": None, "resistance_ceiling": None}


def analyze_institutional_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Compare up/down-week average volume descriptively; no arbitrary cutoff."""
    weekly = _completed_weekly(_prepare_ohlcv(df))
    if len(weekly)<2:
        return {"status":"INSUFFICIENT_DATA","qualification_role":"diagnostic_only",
                "up_weeks":0,"down_weeks":0,"average_up_week_volume":None,"average_down_week_volume":None}
    up=weekly["close"]>weekly["close"].shift(1)
    down=weekly["close"]<weekly["close"].shift(1)
    uv,dv=weekly.loc[up,"volume"],weekly.loc[down,"volume"]
    ua=float(uv.mean()) if not uv.empty else None
    da=float(dv.mean()) if not dv.empty else None
    status=("INCOMPLETE_COMPARISON" if ua is None or da is None else
            "UP_WEEKS_AVERAGE_VOLUME_HIGHER" if ua>da else
            "DOWN_WEEKS_AVERAGE_VOLUME_HIGHER" if ua<da else "AVERAGES_EQUAL")
    return {"status":status,"qualification_role":"diagnostic_only","up_weeks":int(up.sum()),
            "down_weeks":int(down.sum()),"average_up_week_volume":round(ua,2) if ua is not None else None,
            "average_down_week_volume":round(da,2) if da is not None else None,
            "reason":"Descriptive only: the source gives no numeric volume threshold."}


def evaluate_stage1_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Return qualitative Stage 1 context; never block a stock on this module."""
    return {**find_prior_stage1_base(df),
            "institutional_accumulation":analyze_institutional_accumulation(df),
            "accumulation_passed":None,"qualification_role":"diagnostic_only"}


__all__=["find_prior_stage1_base","analyze_institutional_accumulation","evaluate_stage1_accumulation"]
