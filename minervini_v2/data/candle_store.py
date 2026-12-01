"""
Persistent rolling window of completed daily candles.

Each symbol is stored independently as CSV. A sync merges fresh provider
data with the existing file, de-duplicates dates, and atomically retains the
latest WINDOW_SIZE completed sessions.
"""

import os
import tempfile
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Iterable

import pandas as pd

from .data_provider import fetch_ohlcv, REQUIRED_COLUMNS, _normalize_dt_index
from .market_time import is_trading_day, now_et, regular_close_time, today_et


WINDOW_SIZE = 300
DEFAULT_STORE_DIR = os.environ.get(
    "CANDLE_STORE_DIR",
    os.path.join(os.path.dirname(__file__), "store"),
)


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

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Stored data for {symbol!r} is missing columns: {missing}")
    return df[list(REQUIRED_COLUMNS)]


def _save_raw(symbol: str, df: pd.DataFrame, store_dir: str) -> None:
    os.makedirs(store_dir, exist_ok=True)
    target = _symbol_path(symbol, store_dir)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            prefix=f".{os.path.basename(target)}.",
            dir=store_dir,
            delete=False,
        ) as handle:
            temp_path = handle.name
            df.to_csv(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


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
    df = _completed_only(_load_raw(symbol, store_dir))
    if df.empty:
        return df
    return df.tail(WINDOW_SIZE)


def sync_symbol(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    existing = _load_raw(symbol, store_dir)
    try:
        fresh = fetch_ohlcv(
            symbol,
            period="3y",
            interval="1d",
            auto_adjust=True,
        )
        fresh = _completed_only(fresh)
        if fresh.empty:
            raise ValueError(f"No completed daily candles returned for {symbol!r}")
    except Exception as exc:
        if existing.empty:
            raise
        warnings.warn(
            f"Using {len(existing.tail(WINDOW_SIZE))} cached candles for {symbol!r}; "
            f"refresh failed: {exc}",
            stacklevel=2,
        )
        return _completed_only(existing).tail(WINDOW_SIZE)

    merged = pd.concat([existing, fresh]) if not existing.empty else fresh
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    missing = [column for column in REQUIRED_COLUMNS if column not in merged.columns]
    if missing:
        raise ValueError(f"Stored data for {symbol!r} is missing columns: {missing}")

    merged = _completed_only(merged[list(REQUIRED_COLUMNS)]).tail(WINDOW_SIZE)
    if merged.empty:
        raise ValueError(f"No completed daily candles available for {symbol!r}")

    _save_raw(symbol, merged, store_dir)
    return merged


def sync_many(
    symbols: Iterable[str],
    store_dir: str = DEFAULT_STORE_DIR,
    max_workers: int = 4,
    stop_callback=None,
    progress_callback=None,
) -> dict:
    """Synchronize a symbol universe concurrently and return each saved window."""
    symbol_list = list(symbols)
    if not symbol_list:
        return {}

    output: dict = {}
    pool = ThreadPoolExecutor(
        max_workers=max(1, min(int(max_workers), len(symbol_list)))
    )
    futures = {
        pool.submit(sync_symbol, symbol, store_dir): symbol
        for symbol in symbol_list
    }
    pending = set(futures)
    completed = 0
    stopped = False

    try:
        while pending:
            if stop_callback is not None and stop_callback():
                stopped = True
                for future in pending:
                    future.cancel()
                break

            done, pending = wait(
                pending,
                timeout=0.25,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                symbol = futures[future]
                completed += 1
                try:
                    output[symbol] = future.result()
                except Exception as exc:
                    warnings.warn(
                        f"Skipping {symbol!r}: {exc}",
                        stacklevel=2,
                    )
                if progress_callback is not None:
                    progress_callback(
                        completed,
                        len(symbol_list),
                        symbol,
                        len(output),
                    )
    finally:
        pool.shutdown(wait=True, cancel_futures=stopped)

    return {
        symbol: output[symbol]
        for symbol in symbol_list
        if symbol in output
    }
