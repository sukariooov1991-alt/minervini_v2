"""
General Market Health Filter.

Implements the user's supplied reference:
- 50-day SMA rising versus six sessions earlier.
- 200-day SMA rising versus twenty-two sessions earlier.
- Distribution days: at least a 0.2% decline on higher volume; they expire after a 5% index rally or 25 sessions.
- Bullish: close above both averages, both averages rising, and <= 2
  distribution days.
- Bearish: close below both averages, or >= 5 distribution days.
- Otherwise sideways.
- Market state is diagnostic/warning-only; it never gates a stock card.
"""

import numpy as np
import pandas as pd

from .ohlcv_validation import validate_daily_ohlcv


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
    return out.reset_index(drop=True)


def count_distribution_days(
    index_df: pd.DataFrame,
    lookback: int = 25,
    *,
    min_decline_pct: float = 0.2,
    expiration_gain_pct: float = 5.0,
) -> int | None:
    """Count distribution days: >=0.2% decline on higher volume, with 5% expiry."""
    if isinstance(lookback, (bool, np.bool_)) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 1:
        raise ValueError("lookback must be a positive integer")
    for name, value in (
        ("min_decline_pct", min_decline_pct),
        ("expiration_gain_pct", expiration_gain_pct),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    if not isinstance(index_df, pd.DataFrame) or not {"close", "volume"}.issubset(index_df.columns):
        return None
    lookback = int(lookback)
    if len(index_df) < lookback + 1:
        return None

    recent = _prepare_df(index_df).tail(lookback + 1)
    if (
        recent["close"].map(lambda value: isinstance(value, (bool, np.bool_))).any()
        or recent["volume"].map(lambda value: isinstance(value, (bool, np.bool_))).any()
    ):
        return None
    close = pd.to_numeric(recent["close"], errors="coerce")
    volume = pd.to_numeric(recent["volume"], errors="coerce")
    if not (
        np.isfinite(close.to_numpy(dtype=float)).all()
        and np.isfinite(volume.to_numpy(dtype=float)).all()
    ) or (close <= 0).any() or (volume < 0).any():
        return None

    expiration_multiple = 1.0 + float(expiration_gain_pct) / 100.0
    count = 0
    for position in range(1, len(recent)):
        decline_pct = (float(close.iloc[position]) / float(close.iloc[position - 1]) - 1.0) * 100.0
        higher_volume = float(volume.iloc[position]) > float(volume.iloc[position - 1])
        if decline_pct > -float(min_decline_pct) or not higher_volume:
            continue
        distribution_close = float(close.iloc[position])
        subsequent = close.iloc[position + 1:]
        expired = bool((subsequent >= distribution_close * expiration_multiple).any())
        if not expired:
            count += 1
    return count


def check_market_regime(
    index_df: pd.DataFrame,
    breadth_pct: float = None,
    min_breadth_pct: float = 25.0,
) -> dict:
    result = {
        "market_favorable": None,
        "regime": "UNKNOWN",
        "above_sma200": False,
        "above_sma50": False,
        "sma50_above_sma200": False,
        "sma50_rising_6d": False,
        "sma200_rising_22d": False,
        "distribution_days": None,
        "breadth_ok": None,
        "breadth_available": False,
        "breadth_pct": None,
        "conditions": {},
        "reasons": [],
        "data_stale": False,
        "stale_sessions": 0,
    }

    data_attrs = getattr(index_df, "attrs", {}) or {}
    data_stale = bool(data_attrs.get("data_stale", False))
    try:
        stale_sessions = max(0, int(data_attrs.get("stale_sessions", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        stale_sessions = 0
    result["data_stale"] = data_stale
    result["stale_sessions"] = stale_sessions

    required = {"open", "high", "low", "close", "volume"}
    if (
        not isinstance(index_df, pd.DataFrame)
        or not required.issubset(index_df.columns)
        or len(index_df) < 260
    ):
        result["reasons"].append(
            "requires at least 260 completed OHLCV index bars"
        )
        return result

    try:
        clean = validate_daily_ohlcv(index_df, min_rows=260)
    except (TypeError, ValueError) as exc:
        result.update({
            "market_favorable": None,
            "distribution_days": None,
            "breadth_pct": breadth_pct,
            "breadth_available": False,
            "breadth_ok": None,
            "reasons": [f"Index OHLCV data failed validation: {exc}"],
        })
        return result

    close = clean["close"].reset_index(drop=True)
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()

    price = float(close.iloc[-1])
    current_sma50 = float(sma50.iloc[-1])
    current_sma200 = float(sma200.iloc[-1])
    sma50_prior = float(sma50.iloc[-7])
    sma200_prior = float(sma200.iloc[-23])

    above_50 = price > current_sma50
    above_200 = price > current_sma200
    sma50_rising = current_sma50 > sma50_prior
    sma200_rising = current_sma200 > sma200_prior
    distribution_days = count_distribution_days(clean, lookback=25)

    try:
        breadth_value = (
            None if isinstance(breadth_pct, (bool, np.bool_))
            else float(breadth_pct) if breadth_pct is not None else None
        )
    except (TypeError, ValueError, OverflowError):
        breadth_value = None
    if breadth_value is not None and (not np.isfinite(breadth_value) or not 0.0 <= breadth_value <= 100.0):
        breadth_value = None
    if isinstance(min_breadth_pct, (bool, np.bool_)):
        raise ValueError("min_breadth_pct must be between 0 and 100")
    try:
        minimum_breadth = float(min_breadth_pct)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_breadth_pct must be a finite number") from exc
    if not np.isfinite(minimum_breadth) or not 0.0 <= minimum_breadth <= 100.0:
        raise ValueError("min_breadth_pct must be between 0 and 100")
    breadth_available = (
        breadth_value is not None
        and np.isfinite(breadth_value)
    )
    breadth_ok = (
        breadth_value >= minimum_breadth
        if breadth_available else None
    )

    bullish = bool(
        above_50
        and above_200
        and sma50_rising
        and sma200_rising
        and distribution_days <= 2
    )
    bearish = bool(
        (not above_50 and not above_200)
        or distribution_days >= 5
    )
    regime = "BULLISH" if bullish else "BEARISH" if bearish else "SIDEWAYS"

    reasons = []
    if not above_50:
        reasons.append("index is below 50-day SMA")
    if not above_200:
        reasons.append("index is below 200-day SMA")
    if not sma50_rising:
        reasons.append("50-day SMA is not rising versus six sessions earlier")
    if not sma200_rising:
        reasons.append("200-day SMA is not rising versus twenty-two sessions earlier")
    if distribution_days > 2:
        reasons.append(f"{distribution_days} distribution days exceed the bullish limit of 2")
    if data_stale:
        reasons.append("market index candles are stale; regime is UNKNOWN until fresh data arrives")
    if data_stale:
        reasons.append("market index candles are stale; regime is UNKNOWN until fresh data arrives")
    if breadth_available and not breadth_ok:
        reasons.append(
            f"market breadth is weak ({float(breadth_pct):.1f}% < {min_breadth_pct}%)"
        )
    elif not breadth_available:
        reasons.append("market breadth unavailable in manual single-symbol mode")

    result.update({
        "market_favorable": None if data_stale or regime == "SIDEWAYS" else bullish,
        "regime": "UNKNOWN" if data_stale else regime,
        "above_sma200": above_200,
        "above_sma50": above_50,
        "sma50_above_sma200": current_sma50 > current_sma200,
        "sma50_rising_6d": sma50_rising,
        "sma200_rising_22d": sma200_rising,
        "distribution_days": distribution_days,
        "breadth_ok": breadth_ok,
        "breadth_available": bool(breadth_available),
        "breadth_pct": float(breadth_pct) if breadth_available else None,
        "conditions": {
            "close_above_sma50": above_50,
            "close_above_sma200": above_200,
            "sma50_rising_6d": sma50_rising,
            "sma200_rising_22d": sma200_rising,
            "distribution_days_within_bullish_limit": distribution_days <= 2,
            "index_data_fresh": not data_stale,
            "index_data_fresh": not data_stale,
        },
        "reasons": reasons,
    })
    return result


__all__ = ["count_distribution_days", "check_market_regime"]
