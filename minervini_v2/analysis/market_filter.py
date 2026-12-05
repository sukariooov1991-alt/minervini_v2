"""
General Market Health Filter.
"""

import pandas as pd


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if isinstance(out.index, pd.DatetimeIndex) and not out.index.is_monotonic_increasing:
        out = out.sort_index()

    return out.reset_index(drop=True)


def count_distribution_days(
    index_df: pd.DataFrame,
    lookback: int = 25,
    drop_threshold_pct: float = -0.2,
    rally_invalidation_pct: float = 5.0,
) -> int:
    if index_df is None or not {"close", "volume"}.issubset(index_df.columns):
        return 0

    if len(index_df) < lookback + 1:
        return 0

    recent = _prepare_df(index_df).tail(lookback + 1).copy()

    close = pd.to_numeric(recent["close"], errors="coerce")
    high = pd.to_numeric(recent["high"], errors="coerce") if "high" in recent.columns else close
    volume = pd.to_numeric(recent["volume"], errors="coerce")

    pct_change = close.pct_change() * 100.0
    volume_higher = volume > volume.shift(1)

    distribution_mask = (
        (pct_change <= drop_threshold_pct)
        & volume_higher
    )

    distribution_mask.iloc[0] = False

    valid_count = 0

    for position in range(1, len(recent)):
        if not bool(distribution_mask.iloc[position]):
            continue

        distribution_close = float(close.iloc[position])

        if not pd.notna(distribution_close):
            continue

        # IBD distribution days expire after a 5% intraday rally
        # from the distribution day's close.
        future_highs = high.iloc[position + 1:]
        threshold = distribution_close * (
            1.0 + rally_invalidation_pct / 100.0
        )

        if future_highs.notna().any() and (future_highs >= threshold).any():
            continue

        valid_count += 1

    return valid_count


def check_market_regime(
    index_df: pd.DataFrame,
    breadth_pct: float = None,
    min_breadth_pct: float = 25.0,
    max_distribution_days: int = 5,
    drop_threshold_pct: float = -0.2,
    rally_invalidation_pct: float = 5.0,
) -> dict:
    result = {
        "market_favorable": False,
        "regime": "UNKNOWN",
        "above_sma200": False,
        "above_sma50": False,
        "sma50_above_sma200": False,
        "distribution_days": 0,
        "breadth_ok": None,
        "breadth_available": False,
        "breadth_pct": None,
        "reasons": [],
    }

    if (
        index_df is None
        or not {"close", "volume"}.issubset(index_df.columns)
        or len(index_df) < 200
    ):
        result["reasons"].append(
            "requires at least 200 bars of index close and volume"
        )
        return result

    clean_df = _prepare_df(index_df)

    for column in ("close", "volume"):
        clean_df[column] = pd.to_numeric(
            clean_df[column],
            errors="coerce",
        )

    clean_df = clean_df.dropna(subset=["close", "volume"])

    if len(clean_df) < 200:
        result["reasons"].append("insufficient valid close values")
        return result

    close = clean_df["close"].reset_index(drop=True)

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    price = float(close.iloc[-1])

    above_200 = price > sma200
    above_50 = price > sma50
    aligned = sma50 > sma200

    distribution_days = count_distribution_days(
        clean_df,
        drop_threshold_pct=drop_threshold_pct,
        rally_invalidation_pct=rally_invalidation_pct,
    )

    breadth_available = breadth_pct is not None and pd.notna(breadth_pct)
    breadth_ok = (
        float(breadth_pct) >= min_breadth_pct
        if breadth_available
        else None
    )

    if not above_200:
        result["reasons"].append("index is below 200-day SMA")

    if not above_50:
        result["reasons"].append("index is below 50-day SMA")

    if not aligned:
        result["reasons"].append("50-day SMA is below 200-day SMA")

    if distribution_days > max_distribution_days:
        result["reasons"].append(
            f"high distribution days ({distribution_days} > {max_distribution_days})"
        )

    if breadth_available and breadth_ok is False:
        result["reasons"].append(
            f"weak market breadth ({float(breadth_pct):.1f}% < {min_breadth_pct}%)"
        )
    elif not breadth_available:
        result["reasons"].append("market breadth unavailable; market context is incomplete")

    favorable = bool(
        above_200
        and above_50
        and aligned
        and distribution_days <= max_distribution_days
        and breadth_ok is True
    )

    if favorable and aligned:
        regime = "CONFIRMED_UPTREND"
    elif (
        not breadth_available
        and above_200
        and above_50
        and aligned
        and distribution_days <= max_distribution_days
    ):
        regime = "UPTREND_BREADTH_UNAVAILABLE"
    elif above_200 and distribution_days <= max_distribution_days + 1:
        regime = "UPTREND_UNDER_PRESSURE"
    else:
        regime = "CORRECTION_OR_DOWNTREND"

    result.update({
        "market_favorable": favorable,
        "regime": regime,
        "above_sma200": above_200,
        "above_sma50": above_50,
        "sma50_above_sma200": aligned,
        "distribution_days": distribution_days,
        "breadth_ok": breadth_ok,
        "breadth_available": bool(breadth_available),
        "breadth_pct": float(breadth_pct) if breadth_available else None,
    })

    return result
