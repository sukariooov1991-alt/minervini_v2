"""
Pullback detector implementing the user's five-rule reference filter.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class PullbackResult:
    date: object
    close: float

    pullback_active: bool
    resume_signal: bool
    resume_candidate: bool

    reference_ma: Optional[str]
    ma_distance_pct: Optional[float]
    near_ma: bool

    pullback_high: Optional[float]
    pullback_depth_pct: Optional[float]
    pullback_bars: Optional[int]

    pullback_volume_contraction: bool
    pullback_volume_ratio: Optional[float]

    support_tested: bool


    resume_close: Optional[float]
    resume_gain_pct: Optional[float]
    resume_volume_ratio: Optional[float]
    resume_volume_expansion: bool
    resume_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    aliases = {str(column).strip().lower(): column for column in df.columns}
    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in aliases]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    data = df[[aliases[column] for column in required]].copy()
    data.columns = required
    if isinstance(data.index, pd.DatetimeIndex):
        data = data.sort_index()
        data = data[~data.index.duplicated(keep="last")]

    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=required)
    if not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite")
    if len(data) < 51:
        raise ValueError(
            f"Need at least 51 bars for the 50-bar prior volume baseline; received {len(data)}."
        )

    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (data["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (
        (data["high"] < data[["open", "close", "low"]].max(axis=1))
        | (data["low"] > data[["open", "close", "high"]].min(axis=1))
    ).any():
        raise ValueError("Invalid OHLC relationship")

    return data


def detect_pullback(
    df: pd.DataFrame,
    pullback_lookback: int = 20,
    proximity_pct: float = 2.0,
    min_pullback_depth_pct: float = 3.0,
    max_pullback_depth_pct: float = 12.0,
    volume_lookback: int = 50,
    pullback_volume_window: int = 3,
    pullback_volume_contraction_ratio: float = 0.85,
    resume_volume_threshold: float = 1.40,
    min_sma50_price_ratio: float = 0.99,
    allow_resume: bool = True,
) -> PullbackResult:
    """
    Apply the five reference conditions:
    1) 3%-12% pullback from the highest high in the last 20 bars to today's low.
    2) Today's low is within 2% of EMA21 or SMA50, while close >= 99% of SMA50.
    3) Mean volume of the prior three bars is below 85% of the prior 50-bar mean.
    4) Today's close is above today's open and yesterday's high.
    5) Today's volume is above 1.4 times the prior 50-bar mean.
    """
    data = _prepare_df(df)
    for name, value in (
        ("pullback_lookback", pullback_lookback),
        ("volume_lookback", volume_lookback),
        ("pullback_volume_window", pullback_volume_window),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    numeric_parameters = (
        proximity_pct,
        min_pullback_depth_pct,
        max_pullback_depth_pct,
        pullback_volume_contraction_ratio,
        resume_volume_threshold,
        min_sma50_price_ratio,
    )
    if not all(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(value)
        for value in numeric_parameters
    ):
        raise ValueError("Pullback thresholds must be finite numeric values")
    if not isinstance(allow_resume, bool):
        raise ValueError("allow_resume must be a boolean")
    if pullback_volume_window > volume_lookback:
        raise ValueError("Pullback volume window cannot exceed its baseline lookback")
    if len(data) < max(pullback_lookback, volume_lookback + 1):
        raise ValueError("Insufficient bars for the requested pullback lookback windows")
    if not 0 < min_pullback_depth_pct <= max_pullback_depth_pct:
        raise ValueError("Invalid pullback depth range")
    if (
        proximity_pct <= 0
        or pullback_volume_contraction_ratio <= 0
        or resume_volume_threshold <= 0
        or min_sma50_price_ratio <= 0
    ):
        raise ValueError("Pullback thresholds must be positive")

    last = data.iloc[-1]
    previous = data.iloc[-2]
    current_close = float(last["close"])
    current_low = float(last["low"])
    current_open = float(last["open"])
    current_volume = float(last["volume"])
    previous_high = float(previous["high"])

    sma50 = data["close"].rolling(50, min_periods=50).mean()
    ema21 = data["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    sma50_value = float(sma50.iloc[-1])
    ema21_value = float(ema21.iloc[-1])

    distance_ema21 = abs(current_low - ema21_value) / ema21_value
    distance_sma50 = abs(current_low - sma50_value) / sma50_value
    near_ema21 = distance_ema21 <= proximity_pct / 100.0
    near_sma50 = distance_sma50 <= proximity_pct / 100.0
    near_ma = bool(near_ema21 or near_sma50)
    above_sma50 = current_close >= sma50_value * min_sma50_price_ratio
    support = bool(near_ma and above_sma50)

    reference_ma = (
        "EMA_21" if near_ema21
        else "SMA_50" if near_sma50
        else None
    )
    ma_distance_pct = None
    if reference_ma == "EMA_21":
        ma_distance_pct = (current_low - ema21_value) / ema21_value * 100.0
    elif reference_ma == "SMA_50":
        ma_distance_pct = (current_low - sma50_value) / sma50_value * 100.0

    prior = data.iloc[:-1]
    recent = data.tail(pullback_lookback)
    pullback_high = float(recent["high"].max())
    pullback_depth_pct = (
        (pullback_high - current_low) / pullback_high * 100.0
        if pullback_high > 0 else 0.0
    )
    depth_ok = (
        min_pullback_depth_pct <= pullback_depth_pct <= max_pullback_depth_pct
    )

    baseline_values = prior["volume"].tail(volume_lookback)
    baseline_volume = float(baseline_values.mean())
    pullback_values = prior["volume"].tail(pullback_volume_window)
    pullback_average_volume = float(pullback_values.mean())

    low_volume = (
        baseline_volume > 0
        and pullback_average_volume
        < pullback_volume_contraction_ratio * baseline_volume
    )
    pullback_volume_ratio = (
        pullback_average_volume / baseline_volume
        if baseline_volume > 0 else None
    )

    bounce = current_close > current_open and current_close > previous_high
    volume_expansion = (
        baseline_volume > 0
        and current_volume > resume_volume_threshold * baseline_volume
    )
    resume_volume_ratio = (
        current_volume / baseline_volume if baseline_volume > 0 else None
    )

    pullback_active = bool(depth_ok and support and low_volume)
    resume_candidate = bool(pullback_active and bounce and volume_expansion)
    resume_signal = bool(allow_resume and resume_candidate)

    if resume_signal:
        resume_reason = (
            "All five reference Pullback conditions passed: controlled depth, "
            "EMA21/SMA50 support, contracting pullback volume, bullish reclaim, "
            "and volume expansion."
        )
    elif not allow_resume and resume_candidate:
        resume_reason = (
            "Intraday Pullback resume conditions are present; final "
            "confirmation is deferred until the daily candle closes."
        )
    elif not allow_resume and pullback_active:
        resume_reason = (
            "Pullback conditions are forming; resume confirmation is "
            "deferred until the daily candle closes."
        )
    else:
        failed = []
        if not depth_ok:
            failed.append("pullback depth is outside 3%-12%")
        if not support:
            failed.append("price did not test EMA21/SMA50 support while holding near SMA50")
        if not low_volume:
            failed.append("pullback volume did not contract below 85% of baseline")
        if not bounce:
            failed.append("close is not above both today's open and yesterday's high")
        if not volume_expansion:
            failed.append("today's volume did not exceed 1.4x the prior 50-bar average")
        resume_reason = "; ".join(failed)

    bars_from_high = None
    high_positions = recent["high"].to_numpy()
    if len(high_positions):
        bars_from_high = int(len(high_positions) - 1 - high_positions.argmax())

    resume_gain_pct = (
        (current_close - float(previous["close"]))
        / float(previous["close"]) * 100.0
    )

    return PullbackResult(
        date=data.index[-1],
        close=current_close,
        pullback_active=pullback_active,
        resume_signal=resume_signal,
        resume_candidate=resume_candidate,
        reference_ma=reference_ma,
        ma_distance_pct=ma_distance_pct,
        near_ma=near_ma,
        pullback_high=pullback_high,
        pullback_depth_pct=float(pullback_depth_pct),
        pullback_bars=bars_from_high,
        pullback_volume_contraction=bool(low_volume),
        pullback_volume_ratio=pullback_volume_ratio,
        support_tested=support,
        resume_close=current_close if resume_signal else None,
        resume_gain_pct=float(resume_gain_pct),
        resume_volume_ratio=resume_volume_ratio,
        resume_volume_expansion=bool(volume_expansion),
        resume_reason=resume_reason,
    )


def pullback_path_passed(result: PullbackResult) -> bool:
    return result.resume_signal

__all__ = ["PullbackResult", "detect_pullback", "pullback_path_passed"]
