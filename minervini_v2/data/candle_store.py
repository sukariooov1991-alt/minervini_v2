"""
Persistent rolling window of completed daily candles.

Each symbol is stored independently as CSV. A current 300-candle cache is
read without contacting the provider. When a new completed trading session is
available, only a short recent period is fetched, merged, de-duplicated, and
atomically saved as the latest WINDOW_SIZE candles.
"""

import logging
import os
import tempfile
import threading
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Iterable

import pandas as pd

from .data_provider import fetch_ohlcv, REQUIRED_COLUMNS, _normalize_dt_index, _validate_ohlcv
from .market_time import (
    is_trading_day,
    next_trading_day,
    now_et,
    previous_trading_day,
    regular_close_time,
    today_et,
)


logger = logging.getLogger("minervini_v2.data.candle_store")

WINDOW_SIZE = 300
CACHE_VERSION = "2-split-adjusted-raw-prices"
_CACHE_VERSION_LOCK = threading.Lock()
_CACHE_VERSION_CHECKED: set[str] = set()
INCREMENTAL_FETCH_PERIOD = "1mo"
MAX_INCREMENTAL_GAP_SESSIONS = 20
MAX_STALE_FALLBACK_SESSIONS = 2
DEFAULT_STORE_DIR = os.environ.get(
    "CANDLE_STORE_DIR",
    os.path.join(os.path.dirname(__file__), "store"),
)


def _symbol_path(symbol: str, store_dir: str) -> str:
    safe = symbol.replace("^", "_").replace("/", "_")
    return os.path.join(store_dir, f"{safe}.csv")


def _ensure_cache_version(store_dir: str) -> None:
    """Invalidate legacy dividend-adjusted caches after switching price basis."""
    os.makedirs(store_dir, exist_ok=True)
    cache_key = os.path.abspath(store_dir)
    with _CACHE_VERSION_LOCK:
        if cache_key in _CACHE_VERSION_CHECKED:
            return

        marker_path = os.path.join(store_dir, ".cache_version")
        try:
            with open(marker_path, "r", encoding="utf-8") as marker:
                current_version = marker.read().strip()
        except OSError:
            current_version = None

        if current_version != CACHE_VERSION:
            for filename in os.listdir(store_dir):
                if filename.endswith(".csv"):
                    try:
                        os.remove(os.path.join(store_dir, filename))
                    except FileNotFoundError:
                        pass
            temp_marker = marker_path + ".tmp"
            with open(temp_marker, "w", encoding="utf-8") as marker:
                marker.write(CACHE_VERSION)
                marker.flush()
                os.fsync(marker.fileno())
            os.replace(temp_marker, marker_path)

        _CACHE_VERSION_CHECKED.add(cache_key)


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

    # A syntactically readable CSV is not necessarily trustworthy. Validate
    # every cached OHLCV row before allowing a current 300-bar cache to bypass
    # Yahoo refresh; malformed rows are removed so sync_symbol can refill the
    # rolling window from the provider.
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=list(REQUIRED_COLUMNS))

    if not df.empty:
        finite_mask = pd.Series(True, index=df.index)
        for column in REQUIRED_COLUMNS:
            finite_mask &= df[column].map(
                lambda value: pd.notna(value) and abs(float(value)) != float("inf")
            )
        df = df[finite_mask]
        df = _validate_ohlcv(df)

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

    # Use the exchange calendar, not the wall-clock date alone: on weekends
    # and holidays the latest completed session is the prior trading day.
    latest_completed = _latest_completed_session()
    return df[df.index.date <= latest_completed]


def _latest_completed_session():
    """Return the latest US trading session whose daily candle is complete."""
    today = today_et()
    if is_trading_day(today) and now_et().time() >= regular_close_time(today):
        return today
    return previous_trading_day(today)


def _sessions_between(start_date, end_date) -> int:
    """Count trading sessions after start_date through end_date."""
    if start_date >= end_date:
        return 0

    count = 0
    cursor = start_date
    while cursor < end_date:
        cursor = next_trading_day(cursor)
        count += 1
    return count


def load_candles(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    _ensure_cache_version(store_dir)
    df = _completed_only(_load_raw(symbol, store_dir))
    if df.empty:
        return df
    return df.tail(WINDOW_SIZE)


def sync_symbol(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    """
    Return exactly the latest 300 completed candles when available.

    First run (or an undersized cache): fetch the full history.
    Same session: return the cache without a provider request.
    New session(s): fetch only a short recent period and roll the 300-row
    window forward. A long outage triggers a full refresh to repair gaps.
    """
    started_at = time.perf_counter()
    logger.info("CANDLE_SYNC_START | symbol=%s", symbol)
    _ensure_cache_version(store_dir)
    try:
        existing = _completed_only(_load_raw(symbol, store_dir))
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        # A damaged or incompatible cache must not permanently block this
        # symbol. Ignore it and rebuild from Yahoo's historical candles.
        warnings.warn(
            f"Ignoring unreadable candle cache for {symbol!r}; "
            f"performing a full refresh: {exc}",
            stacklevel=2,
        )
        existing = pd.DataFrame()

    if not existing.empty:
        existing = existing.tail(WINDOW_SIZE)

    expected_latest = _latest_completed_session()

    # A complete, current cache is authoritative: no Yahoo request.
    if (
        len(existing) == WINDOW_SIZE
        and existing.index[-1].date() == expected_latest
    ):
        logger.info("CANDLE_CACHE_HIT | symbol=%s | rows=%d | latest=%s | expected_latest=%s | elapsed_seconds=%.3f", symbol, len(existing), existing.index[-1], expected_latest, time.perf_counter() - started_at)
        return existing.tail(WINDOW_SIZE)

    fetch_period = "3y"
    if len(existing) == WINDOW_SIZE:
        last_cached_date = existing.index[-1].date()
        missing_sessions = _sessions_between(last_cached_date, expected_latest)
        if 0 < missing_sessions <= MAX_INCREMENTAL_GAP_SESSIONS:
            fetch_period = INCREMENTAL_FETCH_PERIOD

    logger.info("CANDLE_YAHOO_FETCH_START | symbol=%s | period=%s | interval=1d | cache_rows=%d", symbol, fetch_period, len(existing))
    try:
        fresh = fetch_ohlcv(
            symbol,
            period=fetch_period,
            interval="1d",
            auto_adjust=False,
        )
        fresh = _completed_only(fresh)
        if fresh.empty:
            raise ValueError(f"No completed daily candles returned for {symbol!r}")
        logger.info("CANDLE_YAHOO_FETCH_SUCCESS | symbol=%s | rows=%d | latest=%s | period=%s", symbol, len(fresh), fresh.index.max(), fetch_period)
    except Exception as exc:
        logger.exception("CANDLE_YAHOO_FETCH_FAILED | symbol=%s | period=%s | error=%s", symbol, fetch_period, exc)
        if existing.empty:
            raise

        cached_latest = existing.index[-1].date()
        stale_sessions = _sessions_between(cached_latest, expected_latest)
        if cached_latest > expected_latest or stale_sessions > MAX_STALE_FALLBACK_SESSIONS:
            raise ValueError(
                f"Refusing stale cached candles for {symbol!r}: latest cached "
                f"session is {cached_latest}, expected {expected_latest} "
                f"({stale_sessions} trading sessions behind); refresh failed: {exc}"
            ) from exc

        logger.warning("CANDLE_STALE_CACHE_FALLBACK | symbol=%s | cached_rows=%d | latest=%s | stale_sessions=%d | error=%s", symbol, len(existing), existing.index[-1], stale_sessions, exc)
        warnings.warn(
            f"Using {len(existing)} cached candles for {symbol!r}; "
            f"refresh failed with cache only {stale_sessions} trading "
            f"session(s) behind: {exc}",
            stacklevel=2,
        )
        return existing.tail(WINDOW_SIZE)

    merged = pd.concat([existing, fresh]) if not existing.empty else fresh
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    missing = [column for column in REQUIRED_COLUMNS if column not in merged.columns]
    if missing:
        raise ValueError(f"Stored data for {symbol!r} is missing columns: {missing}")

    merged = _completed_only(merged[list(REQUIRED_COLUMNS)]).tail(WINDOW_SIZE)
    if merged.empty:
        raise ValueError(f"No completed daily candles available for {symbol!r}")

    # Keep the persisted rolling window fixed at 300 whenever the symbol has
    # at least 300 completed sessions (newly listed symbols may have fewer).
    _save_raw(symbol, merged, store_dir)
    logger.info("CANDLE_SYNC_COMPLETE | symbol=%s | rows=%d | latest=%s | source=Yahoo_Finance | elapsed_seconds=%.3f", symbol, len(merged), merged.index.max(), time.perf_counter() - started_at)
    return merged


def sync_many(
    symbols: Iterable[str],
    store_dir: str = DEFAULT_STORE_DIR,
    max_workers: int = 4,
    stop_callback=None,
    progress_callback=None,
) -> dict:
    """Load current caches or incrementally synchronize stale symbols."""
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
        # Return promptly when Stop is requested. Pending tasks are cancelled;
        # already-running provider calls finish in their worker threads.
        pool.shutdown(wait=not stopped, cancel_futures=stopped)

    return {
        symbol: output[symbol]
        for symbol in symbol_list
        if symbol in output
    }
