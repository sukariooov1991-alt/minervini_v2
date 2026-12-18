"""Shared strict validation for daily OHLCV analysis inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_daily_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Validate one timestamp per daily session and return ET-normalized session dates."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("daily OHLCV data must use a DatetimeIndex")
    if index.hasnans or index.has_duplicates:
        raise ValueError("Daily OHLCV index cannot contain NaT or duplicate timestamps")
    local_index = (
        index.tz_convert("America/New_York").tz_localize(None)
        if index.tz is not None else index
    )
    session_dates = local_index.normalize()
    if session_dates.has_duplicates:
        raise ValueError(
            "Daily OHLCV data expected; multiple bars occur within one session"
        )
    ordered = session_dates.sort_values()
    if len(ordered) < 2:
        raise ValueError("At least two daily sessions are required to validate frequency")
    spacing = ordered.to_series().diff().dropna().dt.total_seconds().median() / 86400.0
    if not 0.5 <= float(spacing) <= 3.5:
        raise ValueError(
            f"Daily OHLCV data expected; median date spacing is {float(spacing):.2f} days"
        )
    return session_dates


def validate_daily_ohlcv(
    data: pd.DataFrame, *, min_rows: int = 1, ohlc_tolerance: float = 0.0
) -> pd.DataFrame:
    if isinstance(min_rows, bool) or not isinstance(min_rows, (int, np.integer)) or min_rows < 1:
        raise ValueError("min_rows must be a positive integer")
    if isinstance(ohlc_tolerance, (bool, np.bool_)) or not isinstance(
        ohlc_tolerance, (int, float, np.integer, np.floating)
    ) or not np.isfinite(ohlc_tolerance) or ohlc_tolerance < 0:
        raise ValueError("ohlc_tolerance must be a finite non-negative number")
    tolerance = float(ohlc_tolerance)
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("daily OHLCV data must be a non-empty DataFrame")
    if isinstance(data.columns, pd.MultiIndex) or data.columns.has_duplicates:
        raise ValueError("MultiIndex or duplicate OHLCV columns are not supported")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("daily OHLCV data must use a DatetimeIndex")
    session_index = validate_daily_index(data.index)
    aliases = {str(column).strip().lower().replace(" ", "_"): column for column in data.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in aliases]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")
    frame = data[[aliases[name] for name in required]].copy()
    frame.columns = list(required)
    frame.index = session_index
    frame = frame.sort_index()
    for column in required:
        if frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} must contain numeric values, not booleans")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV data contains missing or non-finite values")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (frame["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (
        (frame["high"] + tolerance < frame[["open", "close", "low"]].max(axis=1))
        | (frame["low"] - tolerance > frame[["open", "close", "high"]].min(axis=1))
    ).any():
        raise ValueError("Invalid OHLC relationship")
    if len(frame) < min_rows:
        raise ValueError(f"At least {min_rows} daily OHLCV bars are required; received {len(frame)}")
    spacing = frame.index.to_series().diff().dropna().dt.total_seconds().median() / 86400.0
    if not 0.5 <= float(spacing) <= 3.5:
        raise ValueError(f"Daily OHLCV data expected; median date spacing is {float(spacing):.2f} days")
    return frame
