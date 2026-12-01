"""
Yahoo Finance historical daily-candle provider.
"""

import time
import threading
import pandas as pd


def _yahoo_symbol(symbol: str) -> str:
    value = str(symbol).strip()
    if not value:
        raise ValueError("symbol must be a non-empty string")
    if value.upper().endswith(".US"):
        value = value[:-3]
    if "." in value and not value.startswith("^"):
        base, suffix = value.rsplit(".", 1)
        if suffix.isalpha() and len(suffix) <= 2:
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
_YAHOO_DOWNLOAD_SEMAPHORE = threading.BoundedSemaphore(4)


def fetch_yahoo(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    try:
        import yfinance as yf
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

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            yahoo_symbol = _yahoo_symbol(symbol)
            with _YAHOO_DOWNLOAD_SEMAPHORE:
                df = yf.download(
                    yahoo_symbol,
                    period=period,
                    interval=interval,
                    auto_adjust=auto_adjust,
                    progress=False,
                    threads=False,
                    timeout=20,
                )

            if df is None or df.empty:
                raise ValueError(
                    f"Yahoo Finance returned no data for {symbol!r}"
                )

            return _flatten_yahoo_columns(df, symbol)

        except Exception as exc:
            last_error = exc

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS * (2 ** (attempt - 1)))

    raise ValueError(
        f"Yahoo Finance failed for {symbol!r} after "
        f"{MAX_RETRIES} attempts: {last_error}"
    )
