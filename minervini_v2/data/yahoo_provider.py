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


def fetch_yahoo_quarterly_fundamentals(symbol: str) -> pd.DataFrame:
    """Fetch reported quarterly EPS/revenue plus optional margin/surprise diagnostics."""
    import time as _time

    canonical = _yahoo_symbol(symbol)
    now = _time.monotonic()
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
                _time.sleep(delay)
    if not isinstance(statement, pd.DataFrame) or statement.empty:
        raise ValueError(f"Yahoo quarterly financials failed for {symbol} after retries: {last_error}")

    rows = {str(label).strip().casefold(): label for label in statement.index}
    def find_row(candidates):
        for candidate in candidates:
            if candidate.casefold() in rows:
                return statement.loc[rows[candidate.casefold()]]
        raise ValueError("Yahoo quarterly statement is missing " + " / ".join(candidates))

    eps = find_row(("Diluted EPS", "Basic EPS", "Normalized Diluted EPS"))
    periods = pd.to_datetime(statement.columns, errors="coerce")
    try:
        revenue = find_row(("Total Revenue", "Operating Revenue", "Revenue"))
    except ValueError:
        # Minervini qualification uses reported EPS only. Preserve missing
        # revenue as an optional diagnostic rather than blocking EPS analysis.
        revenue = pd.Series([float("nan")] * len(periods), index=periods)

    def optional_row(candidates):
        for candidate in candidates:
            if candidate.casefold() in rows:
                return pd.to_numeric(statement.loc[rows[candidate.casefold()]].to_numpy(), errors="coerce")
        return [float("nan")] * len(periods)

    out = pd.DataFrame({
        "period": periods,
        "eps": pd.to_numeric(eps.to_numpy(), errors="coerce"),
        "revenue": pd.to_numeric(revenue.to_numpy(), errors="coerce"),
        "gross_profit": optional_row(("Gross Profit",)),
        "operating_income": optional_row(("Operating Income", "Operating Income Loss")),
        "net_income": optional_row(("Net Income", "Net Income Common Stockholders")),
    }).dropna(subset=["period", "eps"]).sort_values("period").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"Yahoo quarterly EPS rows are unusable for {symbol}")

    # Only map unambiguous actual release dates; do not guess from fiscal period ends.
    out["reported_at"] = pd.NaT
    surprise_data = pd.DataFrame(columns=["reported_at", "actual", "estimate", "surprise_pct"])
    for attempt in range(1, 3):
        try:
            with _YAHOO_DOWNLOAD_SEMAPHORE:
                _wait_for_yahoo_cooldown()
                earnings = ticker.get_earnings_history()
            if isinstance(earnings, pd.DataFrame) and not earnings.empty:
                actual_col = next((c for c in earnings.columns if str(c).casefold() in
                                   {"epsactual", "reported eps", "eps actual"}), None)
                if actual_col is not None:
                    dates = pd.DatetimeIndex(
                        pd.to_datetime(earnings.index, errors="coerce", utc=True)
                    ).tz_convert(None).normalize()
                    actual = pd.to_numeric(earnings[actual_col], errors="coerce")
                    estimate_col = next((c for c in earnings.columns if str(c).casefold() in
                                         {"epsestimate", "eps estimate", "estimated eps"}), None)
                    if estimate_col is not None:
                        estimate = pd.to_numeric(earnings[estimate_col], errors="coerce")
                        yahoo_surprise_col = next(
                            (c for c in earnings.columns if str(c).casefold() == "surprisepercent"),
                            None,
                        )
                        if yahoo_surprise_col is not None:
                            surprise_pct = pd.to_numeric(earnings[yahoo_surprise_col], errors="coerce") * 100.0
                        else:
                            surprise_pct = ((actual / estimate) - 1.0) * 100.0
                            surprise_pct = surprise_pct.where(estimate > 0)
                        surprise_data = pd.DataFrame({
                            "reported_at": dates,
                            "actual": actual.to_numpy(),
                            "estimate": estimate.to_numpy(),
                            "surprise_pct": surprise_pct.to_numpy(),
                        }).dropna(subset=["reported_at", "actual", "estimate"])
                    release_dates = sorted(set(dates[actual.notna() & ~dates.isna()]))
                    used = set()
                    for i, period_end in enumerate(out["period"]):
                        upper = out["period"].iloc[i + 1] if i + 1 < len(out) else period_end + pd.Timedelta(days=120)
                        matches = [
                            d for d in release_dates
                            if period_end.normalize() < d <= upper.normalize() and d not in used
                        ]
                        if len(matches) == 1:
                            out.loc[i, "reported_at"] = matches[0]
                            used.add(matches[0])
            break
        except Exception as exc:
            error_text = str(exc).lower()
            is_auth = "401" in error_text or "unauthorized" in error_text or "invalid crumb" in error_text
            is_rate = "429" in error_text or "too many requests" in error_text or "rate limited" in error_text
            if attempt >= 2:
                break
            if is_auth or is_rate:
                _extend_yahoo_cooldown(30)
            else:
                _time.sleep(RETRY_DELAY_SECONDS)

    annual_fundamentals = pd.DataFrame(columns=["period", "eps", "revenue"])
    annual_request_rate_limited = False
    try:
        with _YAHOO_DOWNLOAD_SEMAPHORE:
            _wait_for_yahoo_cooldown()
            annual_statement = ticker.get_income_stmt(freq="yearly")
        if isinstance(annual_statement, pd.DataFrame) and not annual_statement.empty:
            annual_rows = {
                str(label).strip().casefold(): label
                for label in annual_statement.index
            }
            annual_revenue_label = next(
                (annual_rows[name] for name in ("total revenue", "operating revenue", "revenue")
                 if name in annual_rows),
                None,
            )
            annual_eps_label = next(
                (annual_rows[name] for name in ("diluted eps", "basic eps", "normalized diluted eps")
                 if name in annual_rows),
                None,
            )
            if annual_revenue_label is not None and annual_eps_label is not None:
                annual_periods = pd.to_datetime(annual_statement.columns, errors="coerce")
                annual_fundamentals = pd.DataFrame({
                    "period": annual_periods,
                    "eps": pd.to_numeric(
                        annual_statement.loc[annual_eps_label].to_numpy(), errors="coerce"
                    ),
                    "revenue": pd.to_numeric(
                        annual_statement.loc[annual_revenue_label].to_numpy(), errors="coerce"
                    ),
                }).dropna().sort_values("period").reset_index(drop=True)
    except Exception as exc:
        error_text = str(exc).lower()
        annual_request_rate_limited = (
            "429" in error_text or "too many requests" in error_text or "rate limited" in error_text
        )
        if annual_request_rate_limited:
            _extend_yahoo_cooldown(60)
        logger.debug(
            "Yahoo annual financial statement unavailable | symbol=%s | error=%s",
            symbol, exc,
        )

    analyst_estimates: dict[str, pd.DataFrame] = {}
    for method_name in (
        "get_eps_revisions",
        "get_eps_trend",
        "get_earnings_estimate",
        "get_revenue_estimate",
        "get_growth_estimates",
    ):
        if annual_request_rate_limited:
            break
        method = getattr(ticker, method_name, None)
        if not callable(method):
            continue
        try:
            with _YAHOO_DOWNLOAD_SEMAPHORE:
                _wait_for_yahoo_cooldown()
                table = method()
            if isinstance(table, pd.DataFrame) and not table.empty:
                analyst_estimates[method_name] = table.copy()
        except Exception as exc:
            error_text = str(exc).lower()
            if "429" in error_text or "too many requests" in error_text or "rate limited" in error_text:
                _extend_yahoo_cooldown(60)
                break
            logger.debug(
                "Yahoo optional analyst table unavailable | symbol=%s | table=%s | error=%s",
                symbol,
                method_name,
                exc,
            )

    out.attrs["earnings_surprises"] = surprise_data.sort_values("reported_at").reset_index(drop=True)
    out.attrs["annual_fundamentals"] = annual_fundamentals
    out.attrs["analyst_estimates"] = analyst_estimates
    with _FUNDAMENTALS_CACHE_LOCK:
        _FUNDAMENTALS_CACHE[canonical] = (now, out.copy())
    return out.copy()
