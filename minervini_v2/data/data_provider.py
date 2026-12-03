"""
Historical data provider router.
"""

import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Iterable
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


def _validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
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
        out = out.dropna(subset=["date"]).set_index("date")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out[out.index.notna()]

    out.index = _normalize_dt_index(out.index)
    out.index.name = "date"
    out = out[out.index.notna()]
    out = out.sort_index()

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
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out = out.dropna(subset=list(REQUIRED_COLUMNS))
    finite_mask = pd.Series(True, index=out.index)
    for column in REQUIRED_COLUMNS:
        finite_mask &= out[column].map(
            lambda value: pd.notna(value) and abs(float(value)) != float("inf")
        )
    out = out[finite_mask]

    if out.empty:
        raise ValueError("DataFrame is empty after normalization.")

    out = _validate_ohlcv(out)

    if out.empty:
        raise ValueError("DataFrame is empty after OHLCV validation.")

    out = out[~out.index.duplicated(keep="last")]

    return out[list(REQUIRED_COLUMNS)]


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


def fetch_many(
    symbols: Iterable[str],
    period: str = "2y",
    interval: str = "1d",
    auto_adjust: bool = False,
    skip_errors: bool = True,
    max_workers: int = 4,
    stop_callback=None,
    progress_callback=None,
) -> dict:
    output: dict = {}
    symbol_list = list(symbols)

    if not symbol_list:
        return output

    def _task(sym: str):
        return sym, fetch_ohlcv(
            sym,
            period=period,
            interval=interval,
            auto_adjust=auto_adjust,
        )

    pool = ThreadPoolExecutor(
        max_workers=max(1, min(max_workers, len(symbol_list)))
    )
    futures = {pool.submit(_task, sym): sym for sym in symbol_list}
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
                sym = futures[future]
                completed += 1
                try:
                    _, df = future.result()
                    output[sym] = df
                except Exception as exc:
                    if not skip_errors:
                        for other in pending:
                            other.cancel()
                        raise
                    warnings.warn(
                        f"Skipping {sym!r}: {exc}",
                        stacklevel=2,
                    )

                if progress_callback is not None:
                    progress_callback(
                        completed,
                        len(symbol_list),
                        sym,
                        len(output),
                    )
    finally:
        # Do not keep the scan worker waiting for in-flight Yahoo requests.
        # Queued futures are cancelled; running requests finish in their own
        # worker threads, and their results are ignored after this function returns.
        pool.shutdown(wait=not stopped, cancel_futures=stopped)

    return {sym: output[sym] for sym in symbol_list if sym in output}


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
