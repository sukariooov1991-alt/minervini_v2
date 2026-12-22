"""
Yahoo Finance historical daily-candle provider.
"""

import random
import logging
import time
import threading
import pandas as pd

logger = logging.getLogger(__name__)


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
        canonical = {"OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "ADJ CLOSE", "STOCK SPLITS"}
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

    if not isinstance(auto_adjust, bool):
        raise ValueError("auto_adjust must be bool")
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
                history_kwargs = {
                    "period": period,
                    "interval": interval,
                    "auto_adjust": auto_adjust,
                    "actions": True,
                    "prepost": False,
                    "timeout": 20,
                    "raise_errors": True,
                    "repair": True,
                }
                try:
                    df = ticker.history(**history_kwargs)
                except TypeError as exc:
                    if "repair" not in str(exc).lower():
                        raise
                    history_kwargs.pop("repair")
                    df = ticker.history(**history_kwargs)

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


# Quarterly reported fundamentals are fetched separately from daily candles.
_FUNDAMENTALS_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_FUNDAMENTALS_CACHE_LOCK = threading.Lock()
_FUNDAMENTALS_CACHE_TTL_SECONDS = 6 * 60 * 60


def get_cached_yahoo_quarterly_fundamentals(symbol: str) -> pd.DataFrame | None:
    """Return a fresh in-memory quarterly statement without making a network request."""
    canonical = _yahoo_symbol(symbol)
    now = time.monotonic()
    with _FUNDAMENTALS_CACHE_LOCK:
        cached = _FUNDAMENTALS_CACHE.get(canonical)
        if cached and now - cached[0] < _FUNDAMENTALS_CACHE_TTL_SECONDS:
            return cached[1].copy()
    return None


def _statement_row(statement: pd.DataFrame, aliases: tuple[str, ...]) -> pd.Series | None:
    # yfinance returns compact keys such as TotalRevenue by default, while
    # pretty statements use "Total Revenue". Normalize both forms identically.
    def normalize(value: object) -> str:
        return "".join(char for char in str(value).casefold() if char.isalnum())

    rows = {normalize(label): label for label in statement.index}
    label = next((rows[normalize(name)] for name in aliases if normalize(name) in rows), None)
    if label is None:
        return None
    return pd.to_numeric(statement.loc[label], errors="coerce")


def fetch_yahoo_quarterly_fundamentals(symbol: str) -> pd.DataFrame:
    """Fetch quarterly EPS, revenue and profit data plus actual EPS release dates."""
    canonical = _yahoo_symbol(symbol)
    now = time.monotonic()
    with _FUNDAMENTALS_CACHE_LOCK:
        cached = _FUNDAMENTALS_CACHE.get(canonical)
        if cached and now - cached[0] < _FUNDAMENTALS_CACHE_TTL_SECONDS:
            return cached[1].copy()

    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required for Yahoo quarterly fundamentals") from exc

    ticker = None
    statement = None
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with _YAHOO_DOWNLOAD_SEMAPHORE:
                _wait_for_yahoo_cooldown()
                ticker = yf.Ticker(canonical)
                try:
                    statement = ticker.get_income_stmt(freq="quarterly")
                except (AttributeError, TypeError):
                    statement = getattr(ticker, "quarterly_income_stmt", None)
            if isinstance(statement, pd.DataFrame) and not statement.empty:
                break
            raise ValueError(f"Yahoo has no quarterly income statement for {symbol}")
        except Exception as exc:
            last_error = exc
            error_text = str(exc).lower()
            is_auth = "401" in error_text or "unauthorized" in error_text or "invalid crumb" in error_text
            is_rate = "429" in error_text or "too many requests" in error_text or "rate limited" in error_text
            if "no quarterly income statement" in error_text:
                break
            if attempt >= MAX_RETRIES or (is_auth and attempt >= 3):
                break
            delay = 30 * (2 ** (attempt - 1)) if is_auth or is_rate else RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
            if is_auth or is_rate:
                _extend_yahoo_cooldown(delay)
            else:
                time.sleep(delay)
    if not isinstance(statement, pd.DataFrame) or statement.empty:
        raise ValueError(f"Yahoo quarterly fundamentals fetch failed for {symbol} after retries: {last_error}")

    periods = pd.DatetimeIndex(
        pd.to_datetime(statement.columns, errors="coerce", utc=True)
    ).tz_convert(None)
    rows = {
        "eps": _statement_row(statement, ("diluted eps", "basic eps", "normalized diluted eps")),
        "revenue": _statement_row(statement, ("total revenue", "operating revenue", "revenue")),
        "net_income": _statement_row(statement, ("net income", "net income common stockholders")),
        "gross_profit": _statement_row(statement, ("gross profit",)),
        "operating_income": _statement_row(statement, ("operating income",)),
    }
    if rows["eps"] is None:
        raise ValueError(f"Yahoo quarterly statement is missing EPS for {symbol}")
    if rows["revenue"] is None:
        raise ValueError(f"Yahoo quarterly statement is missing reported revenue for {symbol}")

    out = pd.DataFrame({"period": periods})
    for name, values in rows.items():
        out[name] = values.to_numpy() if values is not None else float("nan")
    out = out.dropna(subset=["period", "eps", "revenue"])
    out = out.sort_values("period").drop_duplicates("period").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"Yahoo quarterly EPS/revenue rows are unusable for {symbol}")
    out["reported_at"] = pd.NaT

    # Yahoo exposes a shorter quarterly history than annual history. Fetch
    # annual statements separately so annual EPS is never guessed from too
    # few quarterly rows.
    annual_data = None
    try:
        with _YAHOO_DOWNLOAD_SEMAPHORE:
            _wait_for_yahoo_cooldown()
            annual_statement = ticker.get_income_stmt(freq="yearly")
        if isinstance(annual_statement, pd.DataFrame) and not annual_statement.empty:
            annual_eps = _statement_row(
                annual_statement, ("diluted eps", "basic eps", "normalized diluted eps")
            )
            annual_revenue = _statement_row(
                annual_statement, ("total revenue", "operating revenue", "revenue")
            )
            if annual_eps is not None and annual_revenue is not None:
                annual_periods = pd.DatetimeIndex(
                    pd.to_datetime(annual_statement.columns, errors="coerce", utc=True)
                ).tz_convert(None)
                annual_data = pd.DataFrame({
                    "period": annual_periods,
                    "eps": annual_eps.to_numpy(),
                    "revenue": annual_revenue.to_numpy(),
                }).dropna().sort_values("period").reset_index(drop=True)
                out.attrs["annual_data"] = annual_data
    except Exception as exc:
        logger.debug("Yahoo annual fundamentals unavailable | symbol=%s | error=%s", symbol, exc)

    # Cash-flow support is optional quality evidence, never a required field.
    try:
        with _YAHOO_DOWNLOAD_SEMAPHORE:
            _wait_for_yahoo_cooldown()
            cashflow = ticker.get_cash_flow(freq="quarterly")
        if isinstance(cashflow, pd.DataFrame) and not cashflow.empty:
            operating_cash_flow = _statement_row(
                cashflow,
                ("operating cash flow", "cash flow from continuing operating activities"),
            )
            if operating_cash_flow is not None:
                cash_periods = pd.DatetimeIndex(
                    pd.to_datetime(cashflow.columns, errors="coerce", utc=True)
                ).tz_convert(None)
                cash = pd.DataFrame({
                    "period": cash_periods,
                    "operating_cash_flow": operating_cash_flow.to_numpy(),
                }).dropna(subset=["period"]).drop_duplicates("period")
                out = out.merge(cash, on="period", how="left", validate="one_to_one")
    except Exception as exc:
        logger.debug("Yahoo quarterly cash-flow quality data unavailable | symbol=%s | error=%s", symbol, exc)

    # Map actual release dates to fiscal quarters only when a unique match exists.
    try:
        for attempt in range(1, 3):
            try:
                with _YAHOO_DOWNLOAD_SEMAPHORE:
                    _wait_for_yahoo_cooldown()
                    earnings = ticker.get_earnings_history()
                if isinstance(earnings, pd.DataFrame) and not earnings.empty:
                    actual_col = next(
                        (column for column in earnings.columns
                         if str(column).strip().casefold() in {"epsactual", "reported eps", "eps actual"}),
                        None,
                    )
                    if actual_col is not None:
                        dates = pd.DatetimeIndex(
                            pd.to_datetime(earnings.index, errors="coerce", utc=True)
                        ).tz_convert(None).normalize()
                        actual = pd.to_numeric(earnings[actual_col], errors="coerce")
                        valid_dates = sorted(set(dates[actual.notna().to_numpy() & ~dates.isna()]))
                        used_dates = set()
                        for index, period_end in enumerate(out["period"]):
                            upper = (
                                out["period"].iloc[index + 1]
                                if index + 1 < len(out)
                                else period_end + pd.Timedelta(days=120)
                            )
                            matches = [
                                date for date in valid_dates
                                if period_end.normalize() < date <= upper.normalize()
                                and date not in used_dates
                            ]
                            if len(matches) == 1:
                                out.loc[index, "reported_at"] = matches[0]
                                used_dates.add(matches[0])
                break
            except Exception as exc:
                if attempt >= 2:
                    logger.debug("Yahoo EPS release dates unavailable | symbol=%s | error=%s", symbol, exc)
                    break
                error_text = str(exc).lower()
                if "401" in error_text or "429" in error_text or "too many requests" in error_text:
                    _extend_yahoo_cooldown(30)
                else:
                    time.sleep(RETRY_DELAY_SECONDS)
    except Exception as exc:
        logger.debug("Yahoo EPS release-date mapping failed | symbol=%s | error=%s", symbol, exc)

    if isinstance(annual_data, pd.DataFrame):
        out.attrs["annual_data"] = annual_data.copy()
    with _FUNDAMENTALS_CACHE_LOCK:
        _FUNDAMENTALS_CACHE[canonical] = (now, out.copy())
    return out.copy()
