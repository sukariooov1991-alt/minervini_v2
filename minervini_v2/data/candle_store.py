"""
Persistent daily-candle storage.
"""

import os
import warnings
from typing import Iterable
import pandas as pd

from .data_provider import fetch_ohlcv, REQUIRED_COLUMNS, _normalize_dt_index
from .market_time import is_trading_day, now_et, regular_close_time, today_et


WINDOW_SIZE = 300
DEFAULT_STORE_DIR = os.path.join(os.path.dirname(__file__), "store")


def _symbol_path(symbol: str, store_dir: str) -> str:
    safe = symbol.replace("^", "_").replace("/", "_")
    return os.path.join(store_dir, f"{safe}.csv")


def _load_raw(symbol: str, store_dir: str) -> pd.DataFrame:
    path = _symbol_path(symbol, store_dir)

    if not os.path.exists(path):
        return pd.DataFrame()

    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    df.index = _normalize_dt_index(df.index)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    return df


def _save_raw(symbol: str, df: pd.DataFrame, store_dir: str) -> None:
    os.makedirs(store_dir, exist_ok=True)
    df.to_csv(_symbol_path(symbol, store_dir))


def _completed_only(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    today = today_et()
    if is_trading_day(today) and now_et().time() < regular_close_time(today):
        return df[df.index.date < today]
    return df[df.index.date <= today]


def load_candles(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    df = _load_raw(symbol, store_dir)

    if df.empty:
        return df

    return df.tail(WINDOW_SIZE)


def sync_symbol(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    fresh = fetch_ohlcv(
        symbol,
        period="3y",
        interval="1d",
        auto_adjust=True,
    )

    fresh = _completed_only(fresh)

    if fresh.empty:
        raise ValueError(
            f"No completed daily candles returned for {symbol!r}"
        )

    existing = _load_raw(symbol, store_dir)

    if existing.empty:
        merged = fresh
    else:
        merged = pd.concat([existing, fresh])
        merged = merged[~merged.index.duplicated(keep="last")]
        merged = merged.sort_index()

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in merged.columns
    ]

    if missing:
        raise ValueError(
            f"Stored data for {symbol!r} is missing columns: {missing}"
        )

    merged = merged[list(REQUIRED_COLUMNS)].tail(WINDOW_SIZE)

    _save_raw(symbol, merged, store_dir)

    return merged


def sync_many(
    symbols: Iterable[str],
    store_dir: str = DEFAULT_STORE_DIR,
) -> dict:
    output: dict = {}

    for symbol in symbols:
        try:
            output[symbol] = sync_symbol(
                symbol,
                store_dir=store_dir,
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping {symbol!r}: {exc}",
                stacklevel=2,
            )

    return output
