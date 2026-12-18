"""
Historical data provider router.
"""

import numpy as np
import pandas as pd

from .yahoo_provider import fetch_yahoo
from .market_time import (
    is_trading_day,
    now_et,
    previous_trading_day,
    regular_close_time,
    today_et,
)


REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def _normalize_dt_index(index: pd.Index) -> pd.DatetimeIndex:
    dt_idx = pd.to_datetime(index, errors="coerce")
    if isinstance(dt_idx, pd.DatetimeIndex) and dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert("America/New_York").tz_localize(None)
    return pd.DatetimeIndex(dt_idx.normalize())


def _validate_ohlcv(df: pd.DataFrame, *, strict: bool = False) -> pd.DataFrame:
    invalid = (
        (df["open"] <= 0)
        | (df["high"] <= 0)
        | (df["low"] <= 0)
        | (df["close"] <= 0)
        | (df["volume"] < 0)
        | (df["high"] < df["low"])
        | (df["close"] > df["high"])
        | (df["close"] < df["low"])
        | (df["open"] > df["high"])
        | (df["open"] < df["low"])
    )

    if strict and invalid.any():
        raise ValueError(
            f"Provider returned {int(invalid.sum())} invalid OHLCV row(s); "
            "refusing to silently change the indicator history."
        )
    return df[~invalid]


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("Provider returned an empty DataFrame.")

    out = df.copy()

    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    out.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in out.columns
    ]

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        if out["date"].isna().any():
            raise ValueError("Provider returned invalid daily candle dates.")
        out = out.set_index("date")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")
        if out.index.isna().any():
            raise ValueError("Provider returned invalid daily candle timestamps.")

    out.index = _normalize_dt_index(out.index)
    out.index.name = "date"
    out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError("Provider returned multiple daily bars for the same session.")
    split_events = []
    split_column = next(
        (
            column for column in out.columns
            if str(column).strip().lower().replace(" ", "_") == "stock_splits"
        ),
        None,
    )
    if split_column is not None:
        split_values = pd.to_numeric(out[split_column], errors="coerce").fillna(0.0)
        split_events = [
            {"date": str(session_date.date()), "ratio": float(ratio)}
            for session_date, ratio in split_values.items()
            if float(ratio) != 0.0
        ]
    non_trading_dates = [
        session_date for session_date in out.index.date
        if not is_trading_day(session_date)
    ]
    if non_trading_dates:
        raise ValueError(
            "Provider returned candles on non-trading US sessions: "
            + ", ".join(str(day) for day in non_trading_dates[:5])
        )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in out.columns
    ]

    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: {missing}. "
            f"Available: {list(out.columns)}"
        )

    for column in REQUIRED_COLUMNS:
        if out[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Provider returned boolean values in {column}.")
        out[column] = pd.to_numeric(out[column], errors="coerce")

    if out[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Provider returned missing or non-numeric OHLCV values.")
    values = out[list(REQUIRED_COLUMNS)].to_numpy(dtype=float)
    if not pd.notna(values).all() or not np.isfinite(values).all():
        raise ValueError("Provider returned non-finite OHLCV values.")

    out = _validate_ohlcv(out, strict=True)

    normalized = out[list(REQUIRED_COLUMNS)].copy()
    normalized.attrs["stock_splits"] = split_events
    return normalized


def fetch_ohlcv(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    auto_adjust: bool = False,
) -> pd.DataFrame:
    if interval != "1d":
        raise ValueError(
            "Historical provider supports daily candles only: interval='1d'."
        )

    raw = fetch_yahoo(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=auto_adjust,
    )

    normalized = normalize_ohlcv(raw)
    today = today_et()
    latest_completed = (
        today
        if is_trading_day(today) and now_et().time() >= regular_close_time(today)
        else previous_trading_day(today)
    )
    completed = normalized[normalized.index.date <= latest_completed]
    if completed.empty:
        raise ValueError(f"No completed daily candles available for {symbol!r}")
    return completed


def fetch_index(
    symbol: str = "^GSPC",
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    return fetch_ohlcv(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
    )
