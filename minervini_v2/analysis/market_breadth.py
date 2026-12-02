"""Calculate constituent market breadth from real daily OHLCV history."""

from __future__ import annotations

from datetime import date
from typing import Mapping
import pandas as pd


def calculate_market_breadth(
    constituent_data: Mapping[str, pd.DataFrame],
    universe_size: int,
    min_samples: int = 100,
    min_coverage: float = 0.60,
    max_staleness_days: int = 7,
    reference_date: date | pd.Timestamp | None = None,
) -> dict:
    valid = 0
    above_50 = 0
    above_200 = 0
    above_both = 0
    latest_dates = [
        pd.Timestamp(frame.index.max()).date()
        for frame in constituent_data.values()
        if (
            isinstance(frame, pd.DataFrame)
            and not frame.empty
            and "close" in frame.columns
        )
    ]
    if reference_date is not None:
        reference_date = pd.Timestamp(reference_date).date()
    else:
        reference_date = max(latest_dates) if latest_dates else None
    for frame in constituent_data.values():
        if frame is None or not isinstance(frame, pd.DataFrame) or "close" not in frame:
            continue
        close = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if reference_date is not None:
            last_date = pd.Timestamp(close.index[-1]).date() if len(close) else None
            age_days = (reference_date - last_date).days if last_date is not None else None
            if age_days is None or age_days < 0 or age_days > max_staleness_days:
                continue
        if len(close) < 200:
            continue
        price = float(close.iloc[-1])
        sma50 = float(close.tail(50).mean())
        sma200 = float(close.tail(200).mean())
        if not all(pd.notna(x) for x in (price, sma50, sma200)) or sma50 <= 0 or sma200 <= 0:
            continue
        valid += 1
        is_above_50 = price > sma50
        is_above_200 = price > sma200
        above_50 += int(is_above_50)
        above_200 += int(is_above_200)
        above_both += int(is_above_50 and is_above_200)

    coverage = valid / universe_size if universe_size else 0.0
    available = valid >= min_samples and coverage >= min_coverage
    return {
        "available": available,
        "source": "Yahoo Finance daily OHLCV for the configured large-cap universe",
        "universe_size": int(universe_size),
        "sample_size": valid,
        "coverage_pct": round(coverage * 100.0, 2),
        "reference_date": str(reference_date) if reference_date else None,
        "max_staleness_days": int(max_staleness_days),
        "above_sma50_pct": round(above_50 / valid * 100.0, 2) if valid else None,
        "above_sma200_pct": round(above_200 / valid * 100.0, 2) if valid else None,
        "above_both_pct": round(above_both / valid * 100.0, 2) if valid else None,
        "reason": None if available else (
            f"insufficient breadth coverage: {valid}/{universe_size} valid constituents; "
            f"minimum {min_samples} samples and {min_coverage:.0%} coverage required"
        ),
    }
