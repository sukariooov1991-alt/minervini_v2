"""
Pullback and resume detector.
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

    reference_ma: Optional[int]
    ma_distance_pct: Optional[float]
    near_ma: bool
    reclaimed_ma: bool

    pullback_high: Optional[float]
    pullback_depth_pct: Optional[float]
    pullback_bars: Optional[int]

    pullback_volume_contraction: bool
    pullback_volume_ratio: Optional[float]

    support_zone_low: Optional[float]
    support_zone_high: Optional[float]
    support_tested: bool

    atr_contracted: bool
    atr_ratio: Optional[float]

    resume_close: Optional[float]
    resume_gain_pct: Optional[float]
    resume_volume_ratio: Optional[float]
    resume_volume_expansion: bool
    resume_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if isinstance(out.index, pd.DatetimeIndex):
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]

    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in out.columns]

    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    for column in required:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out = out.dropna(subset=required)
    return out


def _sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length, min_periods=length).mean()


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    return true_range.rolling(period, min_periods=period).mean()


def _detect_swing_lows(
    low: pd.Series,
    left: int = 3,
    right: int = 3,
) -> pd.Series:
    window = left + right + 1

    rolling_min = low.rolling(
        window=window,
        center=True,
        min_periods=window,
    ).min()

    return (low == rolling_min).astype(bool)


def _build_support_zones(
    df: pd.DataFrame,
    swing_lows: pd.Series,
    lookback: int = 120,
    zone_atr_multiple: float = 0.75,
    max_zones: int = 5,
) -> list[tuple[float, float]]:
    if df.empty:
        return []

    low = df["low"]
    atr = _compute_atr(df, period=14)
    recent = df.tail(lookback)

    zones: list[tuple[float, float]] = []

    for index in recent.index:
        if not bool(swing_lows.loc[index]):
            continue

        swing_low = float(low.loc[index])
        atr_value = float(atr.loc[index])

        if not np.isfinite(atr_value) or atr_value <= 0:
            continue

        zone_height = atr_value * zone_atr_multiple

        zones.append((
            swing_low - zone_height,
            swing_low + zone_height,
        ))

    return zones[-max_zones:]


def _in_any_zone(
    price: float,
    zones: list[tuple[float, float]],
) -> tuple[bool, Optional[tuple[float, float]]]:
    for zone in reversed(zones):
        if zone[0] <= price <= zone[1]:
            return True, zone

    return False, None


def detect_pullback(
    df: pd.DataFrame,
    ma_lengths: tuple[int, ...] = (10, 20, 50),
    proximity_pct: float = 3.0,
    min_pullback_bars: int = 2,
    max_pullback_bars: int = 15,
    max_pullback_depth_pct: float = 12.0,
    volume_lookback: int = 50,
    pullback_volume_window: int = 5,
    pullback_volume_contraction_ratio: float = 0.80,
    resume_volume_threshold: float = 1.20,
    min_resume_gain_pct: float = 0.50,
    swing_left: int = 3,
    swing_right: int = 3,
    support_lookback: int = 120,
    support_zone_atr_multiple: float = 0.75,
    require_atr_contraction: bool = False,
    atr_period: int = 14,
    max_atr_ratio: float = 0.85,
) -> PullbackResult:
    data = _prepare_df(df)

    needed_bars = max(
        max(ma_lengths),
        volume_lookback,
        support_lookback,
        atr_period + 20,
    ) + 5

    if len(data) < needed_bars:
        raise ValueError(
            f"Need at least {needed_bars} bars; received {len(data)}."
        )

    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    last_idx = data.index[-1]
    current_close = float(close.loc[last_idx])
    current_open = float(data["open"].loc[last_idx])
    current_high = float(high.loc[last_idx])
    current_volume = float(volume.loc[last_idx])

    prev_close = float(close.iloc[-2])
    prev_high = float(high.iloc[-2])

    mas = {
        length: _sma(close, length)
        for length in ma_lengths
    }

    reference_ma: Optional[int] = None
    ma_distance_pct: Optional[float] = None

    for length in sorted(ma_lengths):
        ma_value = mas[length].loc[last_idx]

        if not np.isfinite(ma_value):
            continue

        distance = (current_close - ma_value) / ma_value * 100.0

        if -2.0 <= distance <= proximity_pct:
            reference_ma = length
            ma_distance_pct = float(distance)
            break

    reference_ma_value = (
        float(mas[reference_ma].loc[last_idx])
        if reference_ma is not None
        else np.nan
    )
    previous_reference_ma_value = (
        float(mas[reference_ma].iloc[-2])
        if reference_ma is not None and pd.notna(mas[reference_ma].iloc[-2])
        else np.nan
    )

    near_ma = bool(
        reference_ma is not None
        and np.isfinite(reference_ma_value)
        and -2.0 <= ma_distance_pct <= proximity_pct
    )

    reclaimed_ma = bool(
        reference_ma is not None
        and np.isfinite(reference_ma_value)
        and np.isfinite(previous_reference_ma_value)
        and current_close > reference_ma_value
        and prev_close <= previous_reference_ma_value
    )

    pullback_window = high.iloc[-max_pullback_bars:]
    pullback_high_idx = pullback_window.idxmax()
    pullback_high = float(high.loc[pullback_high_idx])

    pullback_depth_pct = (
        (pullback_high - current_close) / pullback_high * 100.0
    )

    pullback_bars = int(
        len(data.loc[pullback_high_idx:last_idx]) - 1
    )

    shallow_and_short = bool(
        pullback_depth_pct > 0
        and pullback_depth_pct <= max_pullback_depth_pct
        and min_pullback_bars <= pullback_bars <= max_pullback_bars
    )

    baseline_volume = volume.shift(1).rolling(
        volume_lookback,
        min_periods=volume_lookback,
    ).mean()

    baseline_volume_value = float(baseline_volume.loc[last_idx])

    effective_volume_window = min(
        pullback_volume_window,
        max(min_pullback_bars, pullback_bars),
    )

    pullback_volume_values = volume.iloc[-effective_volume_window - 1:-1]
    pullback_avg_volume = (
        float(pullback_volume_values.mean())
        if len(pullback_volume_values) >= min_pullback_bars
        else float("nan")
    )

    pullback_volume_contraction = bool(
        np.isfinite(baseline_volume_value)
        and baseline_volume_value > 0
        and np.isfinite(pullback_avg_volume)
        and pullback_avg_volume
        <= baseline_volume_value * pullback_volume_contraction_ratio
    )

    pullback_volume_ratio = (
        pullback_avg_volume / baseline_volume_value
        if np.isfinite(baseline_volume_value)
        and baseline_volume_value > 0
        and np.isfinite(pullback_avg_volume)
        else None
    )

    swing_lows = _detect_swing_lows(
        low,
        left=swing_left,
        right=swing_right,
    )

    support_zones = _build_support_zones(
        data,
        swing_lows,
        lookback=support_lookback,
        zone_atr_multiple=support_zone_atr_multiple,
    )

    support_tested = False
    support_zone: Optional[tuple[float, float]] = None

    if support_zones:
        pullback_segment_low = float(
            low.loc[pullback_high_idx:last_idx].min()
        )
        support_tested, support_zone = _in_any_zone(
            pullback_segment_low,
            support_zones,
        )

    atr = _compute_atr(data, period=atr_period)
    recent_atr = (
        float(atr.loc[last_idx])
        if pd.notna(atr.loc[last_idx])
        else np.nan
    )

    prior_atr_values = atr.iloc[-20:-5].dropna()
    prior_atr = (
        float(prior_atr_values.mean())
        if len(prior_atr_values) > 0
        else np.nan
    )

    atr_ratio = (
        recent_atr / prior_atr
        if np.isfinite(recent_atr)
        and np.isfinite(prior_atr)
        and prior_atr > 0
        else None
    )

    atr_contracted = bool(
        atr_ratio is not None
        and atr_ratio <= max_atr_ratio
    )

    atr_filter_ok = (
        not require_atr_contraction
        or atr_contracted
    )

    pullback_active = bool(
        shallow_and_short
        and pullback_volume_contraction
        and atr_filter_ok
        and (near_ma or support_tested)
    )

    bullish_close = bool(
        current_close > current_open
        and current_close > prev_close
    )

    higher_high = bool(current_high > prev_high)

    resume_gain_pct = (
        (current_close - prev_close) / prev_close * 100.0
    )

    minimum_gain_ok = bool(
        resume_gain_pct >= min_resume_gain_pct
    )

    current_volume_ratio: Optional[float] = None
    resume_volume_expansion = False

    if (
        np.isfinite(baseline_volume_value)
        and baseline_volume_value > 0
    ):
        current_volume_ratio = current_volume / baseline_volume_value
        resume_volume_expansion = bool(
            current_volume_ratio >= resume_volume_threshold
        )

    resumed_from_support = bool(
        support_tested
        and bullish_close
        and higher_high
    )

    resume_signal = bool(
        pullback_active
        and bullish_close
        and higher_high
        and minimum_gain_ok
        and resume_volume_expansion
        and (reclaimed_ma or resumed_from_support)
    )

    resume_close: Optional[float] = (
        current_close if resume_signal else None
    )

    if resume_signal:
        if reclaimed_ma:
            resume_reason = (
                "Bullish close, higher high, and volume expansion after "
                f"reclaiming the {reference_ma}-day SMA."
            )
        elif resumed_from_support:
            resume_reason = (
                "Bullish close, higher high, and volume expansion after "
                "testing an automatically detected support zone."
            )
        else:
            resume_reason = (
                "Bullish close, higher high, and volume expansion after a "
                "controlled pullback."
            )
    elif not pullback_active:
        resume_reason = "No qualifying pullback."
    elif not bullish_close or not higher_high:
        resume_reason = "Price has not yet resumed upward."
    elif not minimum_gain_ok:
        resume_reason = "Upward move is too weak for resume confirmation."
    elif not resume_volume_expansion:
        resume_reason = "Upward close lacks volume expansion."
    elif not reclaimed_ma and not resumed_from_support:
        resume_reason = (
            "Price has not reclaimed the reference MA or resumed from support."
        )
    else:
        resume_reason = "Resume conditions are not fully satisfied."

    return PullbackResult(
        date=last_idx,
        close=current_close,
        pullback_active=pullback_active,
        resume_signal=resume_signal,
        reference_ma=reference_ma,
        ma_distance_pct=ma_distance_pct,
        near_ma=near_ma,
        reclaimed_ma=reclaimed_ma,
        pullback_high=pullback_high,
        pullback_depth_pct=float(pullback_depth_pct),
        pullback_bars=pullback_bars,
        pullback_volume_contraction=pullback_volume_contraction,
        pullback_volume_ratio=pullback_volume_ratio,
        support_zone_low=support_zone[0] if support_zone else None,
        support_zone_high=support_zone[1] if support_zone else None,
        support_tested=support_tested,
        atr_contracted=atr_contracted,
        atr_ratio=atr_ratio,
        resume_close=resume_close,
        resume_gain_pct=float(resume_gain_pct),
        resume_volume_ratio=current_volume_ratio,
        resume_volume_expansion=resume_volume_expansion,
        resume_reason=resume_reason,
    )


def pullback_path_passed(result: PullbackResult) -> bool:
    # A controlled pullback is only a forming setup. The path is confirmed
    # after the resume trigger (bullish close, higher high, volume expansion,
    # and reclaim/support response) has also completed.
    return result.resume_signal


def filter_pullbacks(
    prices: dict[str, pd.DataFrame],
    **kwargs,
) -> list[str]:
    passed: list[str] = []

    for symbol, df in prices.items():
        try:
            result = detect_pullback(df, **kwargs)
        except (ValueError, KeyError):
            continue

        if result.pullback_active:
            passed.append(symbol)

    return passed
