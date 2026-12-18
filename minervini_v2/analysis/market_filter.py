"""
General Market Health Filter.

Implements the user's supplied reference:
- 50-day SMA rising versus six sessions earlier.
- 200-day SMA rising versus twenty-two sessions earlier.
- Distribution days: lower close with higher volume in the latest 25 sessions.
- Bullish: close above both averages, both averages rising, and <= 2
  distribution days.
- Bearish: close below both averages, or >= 5 distribution days.
- Otherwise sideways.
- Follow-through day is reported independently and does not change regime.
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


def count_distribution_days(index_df: pd.DataFrame, lookback: int = 25) -> int | None:
    if isinstance(lookback, (bool, np.bool_)) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 1:
        raise ValueError("lookback must be a positive integer")
    lookback = int(lookback)
    if index_df is None or not {"close", "volume"}.issubset(index_df.columns):
        return None
    if len(index_df) < lookback + 1:
        return None

    recent = _prepare_df(index_df).tail(lookback + 1)
    close = pd.to_numeric(recent["close"], errors="coerce")
    volume = pd.to_numeric(recent["volume"], errors="coerce")
    if not (
        np.isfinite(close.to_numpy(dtype=float)).all()
        and np.isfinite(volume.to_numpy(dtype=float)).all()
    ):
        return None
    distribution = (close < close.shift(1)) & (volume > volume.shift(1))
    return int(distribution.fillna(False).iloc[1:].sum())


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
        "follow_through_day_today": False,
        "breadth_ok": None,
        "breadth_available": False,
        "breadth_pct": None,
        "conditions": {},
        "reasons": [],
    }

    required = {"open", "high", "low", "close", "volume"}
    if (
        index_df is None
        or not required.issubset(index_df.columns)
        or len(index_df) < 260
    ):
        result["reasons"].append(
            "requires at least 260 completed OHLCV index bars"
        )
        return result

    clean = _prepare_df(index_df)
    for column in required:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.dropna(subset=list(required))
    finite_mask = np.isfinite(clean[list(required)].to_numpy(dtype=float)).all(axis=1)
    if not finite_mask.all():
        result.update({
            "market_favorable": None,
            "distribution_days": None,
            "breadth_pct": breadth_pct,
            "breadth_available": False,
            "breadth_ok": None,
            "follow_through_day_today": False,
            "reasons": [
                "Index data contains non-finite values; market regime is not evaluated."
            ],
        })
        return result
    if len(clean) < 260:
        result["reasons"].append("insufficient valid OHLCV index bars")
        return result

    close = clean["close"].reset_index(drop=True)
    volume = clean["volume"].reset_index(drop=True)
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

    previous_close = float(close.iloc[-2])
    current_volume = float(volume.iloc[-1])
    previous_volume = float(volume.iloc[-2])
    ftd_today = bool(
        price >= previous_close * 1.015
        and current_volume > previous_volume
    )

    try:
        breadth_value = float(breadth_pct) if breadth_pct is not None else None
    except (TypeError, ValueError, OverflowError):
        breadth_value = None
    try:
        minimum_breadth = float(min_breadth_pct)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_breadth_pct must be a finite number") from exc
    if not np.isfinite(minimum_breadth):
        raise ValueError("min_breadth_pct must be a finite number")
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
    if breadth_available and not breadth_ok:
        reasons.append(
            f"market breadth is weak ({float(breadth_pct):.1f}% < {min_breadth_pct}%)"
        )
    elif not breadth_available:
        reasons.append("market breadth unavailable in manual single-symbol mode")
    if ftd_today:
        reasons.append("follow-through day detected today")

    result.update({
        "market_favorable": bullish,
        "regime": regime,
        "above_sma200": above_200,
        "above_sma50": above_50,
        "sma50_above_sma200": current_sma50 > current_sma200,
        "sma50_rising_6d": sma50_rising,
        "sma200_rising_22d": sma200_rising,
        "distribution_days": distribution_days,
        "follow_through_day_today": ftd_today,
        "breadth_ok": breadth_ok,
        "breadth_available": bool(breadth_available),
        "breadth_pct": float(breadth_pct) if breadth_available else None,
        "conditions": {
            "close_above_sma50": above_50,
            "close_above_sma200": above_200,
            "sma50_rising_6d": sma50_rising,
            "sma200_rising_22d": sma200_rising,
            "distribution_days_within_bullish_limit": distribution_days <= 2,
            "ftd_today": ftd_today,
        },
        "reasons": reasons,
    })
    return result


__all__ = ["count_distribution_days", "check_market_regime"]
