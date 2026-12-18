"""
Persistent rolling window of completed daily candles.

Each symbol is stored independently as CSV. A current 600-candle cache is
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

WINDOW_SIZE = 600
CACHE_VERSION = "3-split-event-aware-raw-prices"
_CACHE_VERSION_LOCK = threading.Lock()
_CACHE_VERSION_CHECKED: set[str] = set()
_SYMBOL_SYNC_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_SYMBOL_SYNC_LOCKS_LOCK = threading.Lock()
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
    """Invalidate old caches once split-event-aware history refresh is enabled."""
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
    original_row_count = len(df)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    df.index = _normalize_dt_index(df.index)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # A cache row on a weekend or exchange holiday is not a valid daily bar.
    # Drop it so sync_symbol detects the repair and performs a full refresh.
    trading_session_mask = [is_trading_day(day) for day in df.index.date]
    df = df.loc[trading_session_mask]

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Stored data for {symbol!r} is missing columns: {missing}")

    # A syntactically readable CSV is not necessarily trustworthy. Validate
    # every cached OHLCV row before allowing a current 600-bar cache to bypass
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

    result = df[list(REQUIRED_COLUMNS)]
    result.attrs["cache_rows_dropped"] = max(0, original_row_count - len(result))
    return result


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


def _attach_freshness(
    df: pd.DataFrame,
    expected_latest,
    stale_sessions: int,
) -> pd.DataFrame:
    result = df.tail(WINDOW_SIZE).copy()
    result.attrs["data_stale"] = bool(stale_sessions > 0)
    result.attrs["stale_sessions"] = int(stale_sessions)
    result.attrs["expected_latest_session"] = str(expected_latest)
    result.attrs["latest_candle_session"] = (
        str(result.index[-1].date()) if not result.empty else None
    )
    return result


def load_candles(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    _ensure_cache_version(store_dir)
    df = _completed_only(_load_raw(symbol, store_dir))
    if df.empty:
        return df
    expected_latest = _latest_completed_session()
    stale_sessions = _sessions_between(df.index[-1].date(), expected_latest)
    return _attach_freshness(df, expected_latest, stale_sessions)


def _sync_symbol_unlocked(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    """
    Return the latest 600 completed candles when available.

    First run or a damaged/empty cache: fetch the full history.
    If the cache already contains the latest completed session, return it
    without another provider request, including for newly listed symbols
    whose complete history is shorter than WINDOW_SIZE.
    New session(s): fetch only a short recent period and roll the 600-row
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

    cache_rows_dropped = int(existing.attrs.get("cache_rows_dropped", 0) or 0)
    cache_needs_repair = cache_rows_dropped > 0
    if not existing.empty:
        existing = existing.tail(WINDOW_SIZE)

    expected_latest = _latest_completed_session()

    # A cache with rejected rows must be rebuilt even when its newest date is
    # current; otherwise an interior gap could silently contaminate indicators.
    # A clean, current cache remains a no-network hit, including short IPO history.
    if (
        not existing.empty
        and not cache_needs_repair
        and existing.index[-1].date() == expected_latest
    ):
        logger.info("CANDLE_CACHE_HIT | symbol=%s | rows=%d | latest=%s | expected_latest=%s | elapsed_seconds=%.3f", symbol, len(existing), existing.index[-1], expected_latest, time.perf_counter() - started_at)
        return _attach_freshness(existing, expected_latest, 0)

    fetch_period = "3y"
    if not existing.empty and not cache_needs_repair:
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
        split_events = fresh.attrs.get("stock_splits") or []
        if fetch_period != "3y" and split_events:
            # Yahoo's split-adjusted prices change the entire pre-split history.
            # A short incremental merge would mix old and new price bases.
            cache_needs_repair = True
            logger.warning(
                "CANDLE_SPLIT_DETECTED_FULL_REFRESH | symbol=%s | events=%s",
                symbol, split_events,
            )
            fetch_period = "3y"
            fresh = fetch_ohlcv(
                symbol,
                period=fetch_period,
                interval="1d",
                auto_adjust=False,
            )
            fresh = _completed_only(fresh)
            if fresh.empty:
                raise ValueError(f"No completed daily candles returned for {symbol!r} after split refresh")
        logger.info("CANDLE_YAHOO_FETCH_SUCCESS | symbol=%s | rows=%d | latest=%s | period=%s", symbol, len(fresh), fresh.index.max(), fetch_period)
    except Exception as exc:
        logger.exception("CANDLE_YAHOO_FETCH_FAILED | symbol=%s | period=%s | error=%s", symbol, fetch_period, exc)
        if existing.empty:
            raise
        if cache_needs_repair:
            raise ValueError(
                f"Refusing incomplete cached candles for {symbol!r}: "
                f"{cache_rows_dropped} invalid or duplicate row(s) were removed "
                "and the full historical refresh failed."
            ) from exc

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
        return _attach_freshness(existing, expected_latest, stale_sessions)

    merged = pd.concat([existing, fresh]) if not existing.empty else fresh
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    missing = [column for column in REQUIRED_COLUMNS if column not in merged.columns]
    if missing:
        raise ValueError(f"Stored data for {symbol!r} is missing columns: {missing}")

    merged = _completed_only(merged[list(REQUIRED_COLUMNS)]).tail(WINDOW_SIZE)
    if merged.empty:
        raise ValueError(f"No completed daily candles available for {symbol!r}")

    # A successful Yahoo response can still be stale or omit the latest
    # completed session. Do not silently treat an old response as current.
    merged_latest = merged.index[-1].date()
    stale_sessions = _sessions_between(merged_latest, expected_latest)
    if merged_latest > expected_latest or stale_sessions > MAX_STALE_FALLBACK_SESSIONS:
        raise ValueError(
            f"Yahoo returned stale candles for {symbol!r}: latest session "
            f"{merged_latest}, expected {expected_latest} "
            f"({stale_sessions} trading sessions behind)."
        )
    if stale_sessions:
        logger.warning(
            "CANDLE_PROVIDER_STALE_RESPONSE | symbol=%s | latest=%s | expected=%s | stale_sessions=%d",
            symbol, merged_latest, expected_latest, stale_sessions,
        )
        warnings.warn(
            f"Yahoo data for {symbol!r} is {stale_sessions} completed "
            "trading session(s) behind the latest expected session.",
            stacklevel=2,
        )

    # Keep the persisted rolling window fixed at 600 whenever the symbol has
    # at least 600 completed sessions (newly listed symbols may have fewer).
    _save_raw(symbol, merged, store_dir)
    logger.info("CANDLE_SYNC_COMPLETE | symbol=%s | rows=%d | latest=%s | source=Yahoo_Finance | stale_sessions=%d | elapsed_seconds=%.3f", symbol, len(merged), merged.index.max(), stale_sessions, time.perf_counter() - started_at)
    return _attach_freshness(merged, expected_latest, stale_sessions)


def sync_symbol(
    symbol: str,
    store_dir: str = DEFAULT_STORE_DIR,
) -> pd.DataFrame:
    """Serialize refreshes for the same symbol and cache directory."""
    key = (os.path.abspath(os.fspath(store_dir)), str(symbol).strip().upper())
    with _SYMBOL_SYNC_LOCKS_LOCK:
        lock = _SYMBOL_SYNC_LOCKS.setdefault(key, threading.Lock())
    with lock:
        return _sync_symbol_unlocked(symbol, store_dir)
