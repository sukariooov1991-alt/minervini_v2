"""
Yahoo Finance historical daily-candle provider.
"""

import random
import time
import threading
import pandas as pd


def _yahoo_symbol(symbol: str) -> str:
    value = str(symbol).strip().upper()
    if not value:
        raise ValueError("symbol must be a non-empty string")
    if value.upper().endswith(".US"):
        value = value[:-3]
    if "." in value and not value.startswith("^"):
        base, suffix = value.rsplit(".", 1)
        # Yahoo uses a hyphen for common US share classes (BRK.B -> BRK-B).
        # Other suffixes, including .L, .TO and .HK, identify exchanges and
        # must remain dotted.
        if suffix.upper() in {"A", "B"}:
            return f"{base}-{suffix}"
    return value


def _flatten_yahoo_columns(df: pd.DataFrame, requested_symbol: str) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    out = df.copy()
    requested = _yahoo_symbol(requested_symbol).upper()
    for level in range(out.columns.nlevels):
        labels = {str(value).upper() for value in out.columns.get_level_values(level)}
        if requested in labels:
            out = out.xs(requested, axis=1, level=level, drop_level=True)
            break
    if isinstance(out.columns, pd.MultiIndex):
        canonical = {"OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "ADJ CLOSE"}
        best_level = max(
            range(out.columns.nlevels),
            key=lambda level: len(canonical.intersection(
                {str(value).upper() for value in out.columns.get_level_values(level)}
            )),
        )
        out.columns = out.columns.get_level_values(best_level)
    return out


MAX_RETRIES = 4
RETRY_DELAY_SECONDS = 2
_YAHOO_DOWNLOAD_SEMAPHORE = threading.BoundedSemaphore(2)
_YAHOO_RATE_LIMIT_LOCK = threading.Lock()
_YAHOO_COOLDOWN_UNTIL = 0.0


def _wait_for_yahoo_cooldown() -> None:
    while True:
        with _YAHOO_RATE_LIMIT_LOCK:
            delay = _YAHOO_COOLDOWN_UNTIL - time.monotonic()
        if delay <= 0:
            return
        time.sleep(delay)


def _extend_yahoo_cooldown(delay_seconds: float) -> None:
    global _YAHOO_COOLDOWN_UNTIL
    with _YAHOO_RATE_LIMIT_LOCK:
        _YAHOO_COOLDOWN_UNTIL = max(
            _YAHOO_COOLDOWN_UNTIL,
            time.monotonic() + max(0.0, delay_seconds) + random.uniform(0.0, 1.0),
        )


def fetch_yahoo(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    auto_adjust: bool = False,
) -> pd.DataFrame:
    try:
        import yfinance as yf
        from yfinance.exceptions import YFRateLimitError
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed. Install it with:\n"
            "    pip install yfinance"
        ) from exc

    if interval != "1d":
        raise ValueError(
            "Yahoo provider supports historical daily candles only: "
            "interval='1d'."
        )

    last_error = None
    attempts_made = 0

    for attempt in range(1, MAX_RETRIES + 1):
        attempts_made = attempt
        try:
            yahoo_symbol = _yahoo_symbol(symbol)
            with _YAHOO_DOWNLOAD_SEMAPHORE:
                _wait_for_yahoo_cooldown()
                ticker = yf.Ticker(yahoo_symbol)
                df = ticker.history(
                    period=period,
                    interval=interval,
                    auto_adjust=auto_adjust,
                    actions=False,
                    prepost=False,
                    timeout=20,
                    raise_errors=True,
                )

            if df is None or df.empty:
                history_error = getattr(
                    getattr(ticker, "_price_history", None),
                    "_last_error",
                    None,
                )
                detail = f": {history_error}" if history_error else ""
                raise ValueError(
                    f"Yahoo Finance returned no data for {symbol!r}{detail}"
                )

            return _flatten_yahoo_columns(df, symbol)

        except Exception as exc:
            last_error = exc
            error_text = str(exc).lower()

            is_auth_error = (
                "401" in error_text
                or "unauthorized" in error_text
                or "invalid crumb" in error_text
            )
            is_rate_limit = (
                isinstance(exc, YFRateLimitError)
                or "too many requests" in error_text
                or "rate limited" in error_text
                or "429" in error_text
            )

            permanent_no_data = (
                "no data found" in error_text
                or "possibly delisted" in error_text
            )
            empty_response = "returned no data" in error_text
            if (
                attempt >= MAX_RETRIES
                or (is_auth_error and attempt >= 3)
                or (permanent_no_data and not (is_auth_error or is_rate_limit))
                or (
                    empty_response
                    and not (is_auth_error or is_rate_limit)
                    and attempt >= 2
                )
            ):
                break

            # Yahoo's 429 and crumb/401 limits are shared across the
            # provider session. Short retries (5/10/20s) can keep hitting
            # the same active limit, so use a longer exponential cooldown.
            delay = (
                30 * (2 ** (attempt - 1))
                if is_rate_limit or is_auth_error
                else RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
            )
            if is_rate_limit or is_auth_error:
                # Rate limits and crumb/auth failures can affect the shared
                # Yahoo session. Pause all workers, then retry with a fresh
                # Ticker instance on the next loop iteration.
                _extend_yahoo_cooldown(delay)
            else:
                time.sleep(delay)

    raise ValueError(
        f"Yahoo Finance failed for {symbol!r} after "
        f"{attempts_made} attempts: {last_error}"
    )
