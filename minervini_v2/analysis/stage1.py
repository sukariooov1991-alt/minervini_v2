"""
Historical Stage 1 base detector.

Stage 1 is treated as a prior sideways/base phase that must occur
before the current Stage 2 Trend Template confirmation. The detector
searches backward for a qualifying base instead of requiring a flat
200-day average and a fully established Stage 2 uptrend on the same bar.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def _prepare_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    data = df.copy()
    aliases = {
        "open": "open",
        "Open": "open",
        "high": "high",
        "High": "high",
        "low": "low",
        "Low": "low",
        "close": "close",
        "Close": "close",
        "volume": "volume",
        "Volume": "volume",
    }
    rename = {
        source: target
        for source, target in aliases.items()
        if source in data.columns and target not in data.columns
    }
    if rename:
        data = data.rename(columns=rename)

    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    if isinstance(data.index, pd.DatetimeIndex):
        data = data.sort_index()
        data = data[~data.index.duplicated(keep="last")]

    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=required)

    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (data["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (data["high"] < data["low"]).any():
        raise ValueError("High cannot be lower than Low")
    if (
        (data["close"] > data["high"])
        | (data["close"] < data["low"])
        | (data["open"] > data["high"])
        | (data["open"] < data["low"])
    ).any():
        raise ValueError("Invalid OHLC relationship")

    return data


def find_prior_stage1_base(
    df: pd.DataFrame,
    lookback_bars: int = 252,
) -> Dict[str, Any]:
    """
    Find the most recent qualifying Stage 1 base before the latest bar.

    A Stage 1 base is screened with the project's current quantitative heuristic; the exact numeric thresholds below are implementation choices, not numeric rules stated verbatim in Minervini's Stage 1 description:
    - Flat 200-day SMA (within 2% over the 65-bar base window).
    - Price near the 200-day SMA and a relatively tight 65-bar range.
    - Volume context is reported for diagnostics only, not used as a Stage 1 gate.

    Minervini describes Stage 1 as the neglect/consolidation phase and Stage 2
    as the advancing/accumulation phase. A Vol50 < Vol250 comparison is not
    stated as a Stage 1 rule in the source, so it must not reject an otherwise
    qualifying price base. The volume comparison remains visible as context.
    """
    if lookback_bars < 1:
        raise ValueError("lookback_bars must be >= 1")

    data = _prepare_ohlcv(df)
    # The earliest candidate needs 264 preceding bars: SMA200 must first
    # exist, then be compared with its value 64 sessions earlier. Add the
    # requested prior-candidate window and the current (excluded) session.
    minimum_bars = 264 + lookback_bars
    if len(data) < minimum_bars:
        return {
            "passed": False,
            "status": "INSUFFICIENT_DATA",
            "reason": (
                f"At least {minimum_bars} bars are required to inspect the full "
                f"{lookback_bars}-bar prior Stage 1 lookback; "
                f"received {len(data)}."
            ),
            "lookback_bars": lookback_bars,
            "base_date": None,
            "bars_ago": None,
            "conditions": {},
        }

    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    sma200 = close.rolling(200, min_periods=200).mean()

    sma200_64 = sma200.shift(64)
    sma200_32 = sma200.shift(32)
    slope_64 = (sma200 - sma200_64).abs() / sma200_64
    slope_32 = (sma200 - sma200_32).abs() / sma200_32
    flat_200 = pd.concat([slope_64, slope_32], axis=1).max(axis=1) <= 0.02

    price_distance = (close - sma200).abs() / sma200
    high_65 = high.rolling(65, min_periods=65).max()
    low_65 = low.rolling(65, min_periods=65).min()
    base_range = (high_65 - low_65) / low_65
    sideways_base = (price_distance <= 0.06) & (base_range <= 0.22)

    # Volume is retained as descriptive context only. The source separates
    # Stage 1 neglect/consolidation from Stage 2 institutional accumulation;
    # Vol50 < Vol250 is not a published Stage 1 qualification rule.
    volume_50 = volume.rolling(50, min_periods=50).mean()
    volume_250 = volume.rolling(250, min_periods=250).mean()
    quiet_volume = (volume_50 < volume_250).fillna(False)

    stage1_mask = (
        flat_200
        & sideways_base
    ).fillna(False)

    # Exclude the current Stage 2 bar while preserving each candidate's
    # original date. Shifting the boolean mask would move the signal onto
    # the following bar's index and report the wrong base date.
    recent_prior = stage1_mask.iloc[:-1].tail(lookback_bars)
    matches = recent_prior[recent_prior]

    if matches.empty:
        return {
            "passed": False,
            "status": "NO_PRIOR_STAGE1_BASE",
            "reason": (
                f"No qualifying Stage 1 base was found in the prior "
                f"{lookback_bars} trading bars."
            ),
            "lookback_bars": lookback_bars,
            "base_date": None,
            "bars_ago": None,
            "conditions": {
                "flat_200": False,
                "sideways_base": False,
                "quiet_volume": False,
            },
        }

    base_index = matches.index[-1]
    base_position = data.index.get_loc(base_index)
    bars_ago = len(data) - 1 - int(base_position)

    base_conditions = {
        "flat_200": bool(flat_200.loc[base_index]),
        "sideways_base": bool(sideways_base.loc[base_index]),
        "quiet_volume": bool(quiet_volume.loc[base_index]),
    }

    def _rounded(series: pd.Series, index) -> float | None:
        value = series.loc[index]
        return round(float(value), 4) if pd.notna(value) else None

    return {
        "passed": True,
        "status": "PRIOR_STAGE1_CONFIRMED",
        "reason": (
            f"A qualifying Stage 1 price base was found {bars_ago} bars ago; "
            "volume is reported as context, not as a Stage 1 qualification gate."
        ),
        "lookback_bars": lookback_bars,
        "base_date": str(base_index),
        "bars_ago": int(bars_ago),
        "support_floor": round(float(low_65.loc[base_index]), 4),
        "resistance_ceiling": round(float(high_65.loc[base_index]), 4),
        "base_range_pct": round(float(base_range.loc[base_index]) * 100, 2),
        "sma200_slope_pct": round(
            max(
                float(slope_64.loc[base_index]),
                float(slope_32.loc[base_index]),
            ) * 100,
            2,
        ),
        "volume_50": _rounded(volume_50, base_index),
        "volume_250": _rounded(volume_250, base_index),
        "volume_context": {
            "quiet_vs_250d": bool(quiet_volume.loc[base_index]),
            "qualification_role": "diagnostic_only",
        },
        "conditions": base_conditions,
    }


__all__ = ["find_prior_stage1_base"]
