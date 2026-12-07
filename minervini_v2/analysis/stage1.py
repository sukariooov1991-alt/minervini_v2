"""
Stage 1 base and accumulation analysis.

The existing base detector identifies the sideways base; the existing
institutional-volume analysis measures accumulation. evaluate_stage1_accumulation
combines those two existing analyses into the Stage 1 qualification gate.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete,
    last_trading_day_of_week,
    today_et,
)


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
    if not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV data must contain only finite values")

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

    A Stage 1 base is screened with the project's current quantitative heuristic; the exact numeric thresholds below are implementation choices, not numeric rules stated verbatim in Weinstein's Stage 1 description:
    - Flat 200-day SMA (within 2% over the 65-bar base window).
    - Price near the 200-day SMA and a relatively tight 65-bar range.
    - Volume context is reported for diagnostics only, not used as a Stage 1 gate.

    The base detector retains the project's existing price-base rules.
    Institutional accumulation is evaluated separately by
    analyze_institutional_accumulation and combined by
    evaluate_stage1_accumulation; no new numeric thresholds are introduced.
    """
    if (
        isinstance(lookback_bars, bool)
        or not isinstance(lookback_bars, int)
        or lookback_bars < 1
    ):
        raise ValueError("lookback_bars must be a positive integer")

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

    # Volume context is calculated here for display. The full existing
    # institutional-accumulation analysis is combined by the Stage 1 wrapper.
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


def analyze_institutional_accumulation(
    df: pd.DataFrame,
    daily_window: int = 50,
    weekly_window: int = 10,
    weekly_bars: int = 13,
) -> Dict[str, Any]:
    """Measure high-volume up/down participation for Stage 1.

    This function returns the daily/weekly evidence. The Stage 1 wrapper
    evaluate_stage1_accumulation uses FAVORABLE as its existing qualification
    gate; this helper itself does not decide card visibility or monitoring.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    for name, value in (
        ("daily_window", daily_window),
        ("weekly_window", weekly_window),
        ("weekly_bars", weekly_bars),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    aliases = {str(column).strip().lower(): column for column in df.columns}
    missing = [name for name in ("close", "volume") if name not in aliases]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    data = df[[aliases["close"], aliases["volume"]]].copy()
    data.columns = ["close", "volume"]
    if isinstance(data.index, pd.DatetimeIndex):
        data = data.sort_index()
        data = data[~data.index.duplicated(keep="last")]
    for column in ("close", "volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna()
    if not np.isfinite(data[["close", "volume"]].to_numpy(dtype=float)).all():
        raise ValueError("Accumulation OHLCV values must be finite")
    if (data["close"] <= 0).any() or (data["volume"] < 0).any():
        raise ValueError("Close must be positive and volume non-negative")

    result_base = {
        "qualification_role": "diagnostic_only",
        "daily": {"available": False, "up_volume_days": 0, "down_volume_days": 0},
        "weekly": {"available": False, "up_volume_weeks": 0, "down_volume_weeks": 0},
    }
    if len(data) < daily_window + 2 or not isinstance(data.index, pd.DatetimeIndex):
        return {
            "status": "INSUFFICIENT_DATA",
            **result_base,
            "reason": (
                f"At least {daily_window + 2} dated daily bars are required "
                "for daily and weekly accumulation diagnostics."
            ),
        }

    daily_reference = data["volume"].shift(1).rolling(
        daily_window, min_periods=daily_window
    ).mean()
    daily_up = data["close"] > data["close"].shift(1)
    daily_down = data["close"] < data["close"].shift(1)
    daily_above_average = data["volume"] > daily_reference

    # Evaluate the same approximate horizon as the weekly diagnostic:
    # 13 weeks * 5 trading sessions = 65 daily bars by default.
    # The 50-session reference remains backward-looking and unchanged.
    daily_evaluation_bars = weekly_bars * 5
    recent_daily = slice(-daily_evaluation_bars, None)
    recent_up = daily_up.iloc[recent_daily]
    recent_down = daily_down.iloc[recent_daily]
    recent_above_average = daily_above_average.iloc[recent_daily]
    recent_reference = daily_reference.iloc[recent_daily]
    recent_volume = data["volume"].iloc[recent_daily]

    daily_up_count = int((recent_up & recent_above_average).sum())
    daily_down_count = int((recent_down & recent_above_average).sum())
    daily_low_volume_pullbacks = int(
        (recent_down & recent_volume.lt(recent_reference)).sum()
    )

    # Borrow the ZIP's capped relative-volume weighting without importing its
    # separate A/D grade, RS proxy, dry-up score, or pivot-distance rules.
    # This is an additional diagnostic; it does not change eligibility/status.
    relative_volume = recent_volume.div(recent_reference)
    volume_weight = relative_volume.clip(lower=0.0, upper=3.0).fillna(0.0)
    up_pressure = float(volume_weight.where(
        recent_up & recent_above_average, 0.0
    ).sum())
    down_pressure = float(volume_weight.where(
        recent_down & recent_above_average, 0.0
    ).sum())
    total_pressure = up_pressure + down_pressure
    up_pressure_pct = (
        round(100.0 * up_pressure / total_pressure, 2)
        if total_pressure > 0 else 50.0
    )

    weekly = data.resample("W-FRI").agg(
        {"close": "last", "volume": "sum"}
    ).dropna()
    today = today_et()
    current_week_end = today + pd.Timedelta(days=4 - today.weekday())
    if not current_trading_week_is_complete():
        weekly = weekly[weekly.index < pd.Timestamp(current_week_end)]
    else:
        # Calendar close alone is insufficient if Yahoo has not supplied the
        # final scheduled session's candle for the just-completed week.
        expected_last_session = last_trading_day_of_week(today)
        if (
            expected_last_session is not None
            and not weekly.empty
            and weekly.index[-1].date() == pd.Timestamp(current_week_end).date()
            and data.index[-1].date() < expected_last_session
        ):
            weekly = weekly[weekly.index < pd.Timestamp(current_week_end)]
    weekly_reference = weekly["volume"].shift(1).rolling(
        weekly_window, min_periods=weekly_window
    ).mean()
    weekly_up = weekly["close"] > weekly["close"].shift(1)
    weekly_down = weekly["close"] < weekly["close"].shift(1)
    weekly_above_average = weekly["volume"] > weekly_reference
    weekly_up_count = int((weekly_up & weekly_above_average).tail(weekly_bars).sum())
    weekly_down_count = int((weekly_down & weekly_above_average).tail(weekly_bars).sum())
    weekly_low_volume_pullbacks = int((weekly_down & weekly["volume"].lt(weekly_reference)).tail(weekly_bars).sum())

    daily_available = bool(
        len(recent_reference) == daily_evaluation_bars
        and recent_reference.notna().all()
    )
    weekly_reference_window = weekly_reference.tail(weekly_bars)
    weekly_available = bool(
        len(weekly_reference_window) == weekly_bars
        and weekly_reference_window.notna().all()
    )

    def _direction(up: int, down: int) -> str:
        if up > down:
            return "FAVORABLE"
        if down > up:
            return "UNFAVORABLE"
        return "BALANCED"

    daily_status = _direction(daily_up_count, daily_down_count)
    weekly_status = _direction(weekly_up_count, weekly_down_count)
    if not daily_available or not weekly_available:
        status = "INSUFFICIENT_DATA"
    elif daily_status == weekly_status == "FAVORABLE":
        status = "FAVORABLE"
    elif daily_status == weekly_status == "UNFAVORABLE":
        status = "UNFAVORABLE"
    else:
        status = "MIXED"

    return {
        "status": status,
        "qualification_role": "diagnostic_only",
        "daily": {
            "available": daily_available,
            "reference_window_bars": daily_window,
            "evaluated_bars": daily_evaluation_bars,
            "up_volume_days": daily_up_count,
            "down_volume_days": daily_down_count,
            "low_volume_down_days": daily_low_volume_pullbacks,
            "weighted_up_volume_pressure": round(up_pressure, 3),
            "weighted_down_volume_pressure": round(down_pressure, 3),
            "up_volume_pressure_pct": up_pressure_pct,
            "status": daily_status,
        },
        "weekly": {
            "available": weekly_available,
            "reference_window_weeks": weekly_window,
            "evaluated_weeks": weekly_bars,
            "up_volume_weeks": weekly_up_count,
            "down_volume_weeks": weekly_down_count,
            "low_volume_down_weeks": weekly_low_volume_pullbacks,
            "status": weekly_status,
        },
        "reason": (
            "Compares above-average-volume advances with above-average-volume "
            "declines on recent daily and weekly bars. Daily volume pressure "
            "uses capped relative-volume weighting. Diagnostic only; not an eligibility gate."
        ),
    }



def evaluate_stage1_accumulation(df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate Stage 1 using the existing base and accumulation analyses.

    Stage 1 passes only when the existing Stage 1 base detector confirms a
    base and the existing daily/weekly institutional-volume analysis reports
    FAVORABLE. No new numeric thresholds are introduced here.
    """
    base = find_prior_stage1_base(df)
    accumulation = analyze_institutional_accumulation(df)
    accumulation_passed = accumulation.get("status") == "FAVORABLE"
    passed = bool(base.get("passed") and accumulation_passed)

    reasons = []
    if not base.get("passed"):
        reasons.append("لم تتأكد قاعدة المرحلة الأولى.")
    if not accumulation_passed:
        status_labels = {
            "UNFAVORABLE": "ضغط البيع أعلى من التجميع.",
            "MIXED": "إشارات التجميع اليومية والأسبوعية غير متوافقة.",
            "INSUFFICIENT_DATA": "بيانات التجميع غير كافية.",
            "BALANCED": "التجميع والبيع متوازنان.",
        }
        accumulation_status = str(accumulation.get("status") or "UNKNOWN").upper()
        reasons.append(status_labels.get(
            accumulation_status,
            "لم تتأكد إشارات التجميع المؤسسي.",
        ))

    return {
        **base,
        "passed": passed,
        "status": "STAGE1_ACCUMULATION_CONFIRMED" if passed else "STAGE1_NOT_CONFIRMED",
        "stage_name": "ACCUMULATION",
        "base_status": base.get("status"),
        "accumulation_passed": accumulation_passed,
        "institutional_accumulation": accumulation,
        "qualification_role": "stage_gate",
        "reason": (
            "اجتازت قاعدة المرحلة الأولى وإشارات التجميع المؤسسي."
            if passed else " ".join(reasons)
        ),
    }


__all__ = [
    "find_prior_stage1_base",
    "analyze_institutional_accumulation",
    "evaluate_stage1_accumulation",
]

