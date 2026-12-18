"""Minervini Trend Template qualification using the user-selected seven-rule subset.

The original book lists eight Trend Template rules; relative strength is
intentionally excluded here at the user's request. Only the remaining seven
conditions below determine qualification. Weekly structure and volume are
supporting evidence and cannot create an eighth gate.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import last_trading_day_of_week
from .ohlcv_validation import validate_daily_index


@dataclass(frozen=True)
class TrendTemplateConfig:
    ma_short: int = 50
    ma_intermediate: int = 150
    ma_long: int = 200
    minimum_daily_bars: int = 252
    lookback_52w_days: int = 252
    ma200_slope_lookback: int = 21
    minimum_ma200_slope_pct: float = 0.0
    minimum_advance_from_52w_low_pct: float = 30.0
    maximum_distance_from_52w_high_pct: float = 25.0
    price_tolerance: float = 1e-9
    ohlc_validation_tolerance: float = 1e-9
    weekly_structure_enabled: bool = True
    drop_last_week: bool = True
    core_weight: float = 65.0
    weekly_structure_weight: float = 10.0
    volume_evidence_weight: float = 10.0
    absolute_advance_weight: float = 5.0
    moving_average_weight: float = 5.0
    trend_quality_weight: float = 5.0


DEFAULT_CONFIG = TrendTemplateConfig()


def _validate_config(config: TrendTemplateConfig) -> None:
    if not isinstance(config, TrendTemplateConfig):
        raise TypeError("config must be a TrendTemplateConfig")
    integer_fields = (
        "ma_short", "ma_intermediate", "ma_long", "minimum_daily_bars",
        "lookback_52w_days", "ma200_slope_lookback",
    )
    for name in integer_fields:
        value = getattr(config, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not (config.ma_short < config.ma_intermediate < config.ma_long):
        raise ValueError("Moving-average periods must satisfy short < intermediate < long")
    if config.ma200_slope_lookback > 252:
        raise ValueError("ma200_slope_lookback must be <= 252")
    if config.lookback_52w_days < config.ma_long + config.ma200_slope_lookback:
        raise ValueError("lookback_52w_days must cover the long MA and slope history")
    if config.minimum_daily_bars < max(
        config.lookback_52w_days, config.ma_long + config.ma200_slope_lookback
    ):
        raise ValueError("minimum_daily_bars does not cover all required history")
    numeric_fields = (
        "minimum_ma200_slope_pct", "minimum_advance_from_52w_low_pct",
        "maximum_distance_from_52w_high_pct", "price_tolerance",
        "ohlc_validation_tolerance", "core_weight",
        "weekly_structure_weight", "volume_evidence_weight",
        "absolute_advance_weight", "moving_average_weight",
        "trend_quality_weight",
    )
    for name in numeric_fields:
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if config.minimum_ma200_slope_pct < 0:
        raise ValueError("minimum_ma200_slope_pct cannot be negative")
    if config.minimum_advance_from_52w_low_pct < 0:
        raise ValueError("minimum_advance_from_52w_low_pct cannot be negative")
    if not 0 <= config.maximum_distance_from_52w_high_pct < 100:
        raise ValueError("maximum_distance_from_52w_high_pct must be in [0, 100)")
    if config.price_tolerance < 0 or config.ohlc_validation_tolerance < 0:
        raise ValueError("Tolerances cannot be negative")
    weight_names = (
        "core_weight", "weekly_structure_weight", "volume_evidence_weight",
        "absolute_advance_weight", "moving_average_weight", "trend_quality_weight",
    )
    if any(getattr(config, name) < 0 for name in weight_names):
        raise ValueError("Score weights cannot be negative")
    if sum(getattr(config, name) for name in weight_names) <= 0:
        raise ValueError("At least one score weight must be positive")
    if not isinstance(config.weekly_structure_enabled, bool) or not isinstance(config.drop_last_week, bool):
        raise ValueError("weekly_structure_enabled and drop_last_week must be booleans")


def _normalize_ohlcv(data: pd.DataFrame, ohlc_validation_tolerance: float = 1e-9) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("data must have a DatetimeIndex")
    if data.empty:
        raise ValueError("data is empty")
    names: dict[str, Any] = {}
    for column in data.columns:
        key = str(column).strip().lower().replace(" ", "_")
        if key in names:
            raise ValueError(f"Duplicate normalized column name: {key}")
        names[key] = column
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")
    frame = data[[names[name] for name in required]].copy()
    frame.columns = list(required)
    index = pd.to_datetime(frame.index, errors="coerce")
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("data index must be a DatetimeIndex")
    frame.index = validate_daily_index(index)
    frame = frame.sort_index()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=list(required))
    if not np.isfinite(frame[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite")
    prices = frame[["open", "high", "low", "close"]]
    if (prices <= 0).any().any() or (frame["volume"] < 0).any():
        raise ValueError("OHLC prices must be positive and volume non-negative")
    tol = float(ohlc_validation_tolerance)
    invalid = (
        (frame["high"] + tol < frame[["open", "close", "low"]].max(axis=1))
        | (frame["low"] - tol > frame[["open", "close", "high"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError("Invalid OHLC relationship")
    if frame.empty:
        raise ValueError("No valid OHLCV rows remain")
    return frame


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _safe_pct_change(current: float, previous: float) -> float | None:
    if not np.isfinite(current) or not np.isfinite(previous) or previous <= 0:
        return None
    return (current / previous - 1.0) * 100.0


def _score_pass(passed: bool) -> float:
    return 100.0 if bool(passed) else 0.0


def _weekly_bars(data: pd.DataFrame, drop_last_week: bool = True) -> pd.DataFrame:
    weekly = data.resample("W-FRI", label="right", closed="right").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna(subset=["close"])
    if drop_last_week and not weekly.empty and not data.empty:
        expected_last_session = last_trading_day_of_week(weekly.index[-1].date())
        latest_data_session = data.index[-1].date()
        if expected_last_session is not None and latest_data_session < expected_last_session:
            weekly = weekly.iloc[:-1]
    return weekly


def _weekly_structure(data: pd.DataFrame, config: TrendTemplateConfig) -> dict[str, Any]:
    if not config.weekly_structure_enabled:
        return {"available": False, "score": None, "passed": None, "reason": "disabled"}
    weekly = _weekly_bars(data, config.drop_last_week)
    if len(weekly) < 8:
        return {"available": False, "score": None, "passed": None,
                "reason": "At least eight completed weekly bars are required."}
    recent = weekly.tail(4)
    prior = weekly.iloc[-8:-4]
    higher_highs = bool(recent["high"].max() > prior["high"].max())
    higher_lows = bool(recent["low"].min() > prior["low"].min())
    passed = higher_highs and higher_lows
    return {
        "available": True, "passed": passed, "score": _score_pass(passed),
        "higher_highs": higher_highs, "higher_lows": higher_lows,
        "recent_high": float(recent["high"].max()),
        "prior_high": float(prior["high"].max()),
        "recent_low": float(recent["low"].min()),
        "prior_low": float(prior["low"].min()),
        "weekly_bars": int(len(weekly)),
        "reason": "Four-week range comparison is supporting evidence only; it is not a confirmed swing-pivot sequence.",
    }


def _volume_evidence(data: pd.DataFrame, config: TrendTemplateConfig) -> dict[str, Any]:
    weekly = _weekly_bars(data, config.drop_last_week)
    if len(weekly) < 3:
        return {"available": False, "score": None, "passed": None,
                "reason": "Insufficient completed weekly volume history."}
    previous_close = weekly["close"].shift(1)
    up = weekly["close"] > previous_close
    down = weekly["close"] < previous_close
    up_volumes = weekly.loc[up, "volume"]
    down_volumes = weekly.loc[down, "volume"]
    if up_volumes.empty or down_volumes.empty:
        return {"available": False, "score": None, "passed": None,
                "reason": "Both advancing and declining weeks are required for a volume comparison."}
    average_up = float(up_volumes.mean())
    average_down = float(down_volumes.mean())
    reference = float(weekly["volume"].iloc[1:].mean())
    high_volume = weekly["volume"] > reference
    high_up = int((up & high_volume).sum())
    high_down = int((down & high_volume).sum())
    passed = average_up > average_down
    score = 0.5 * _score_pass(passed) + 0.5 * _score_pass(high_up > high_down)
    return {
        "available": True, "passed": passed, "score": score,
        "average_up_week_volume": average_up,
        "average_down_week_volume": average_down,
        "up_weeks_on_above_average_volume": high_up,
        "down_weeks_on_above_average_volume": high_down,
        "average_weekly_volume_reference": reference,
        "more_high_volume_up_weeks_than_down_weeks": high_up > high_down,
        "reason": "Weekly demand/supply volume evidence is supporting only; it does not identify institutional traders.",
    }


def _build_result(
    *, status: str, passed: bool, criteria: dict[str, bool | None],
    score: int | None, overall_score: float | None, metrics: dict[str, Any],
    component_scores: dict[str, float | None], score_details: dict[str, Any],
    config: TrendTemplateConfig, reason: str, errors: list[str] | None = None,
    methodology_notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status, "passed": bool(passed), "score": score,
        "score_text": f"{score}/7" if score is not None else None,
        "total_criteria": 7, "criteria": criteria, "conditions": criteria,
        "core_conditions_count": 7, "core_conditions_passed": int(score or 0),
        "overall_score": round(float(overall_score), 2) if overall_score is not None else None,
        "metrics": metrics, "component_scores": component_scores,
        "score_details": score_details, "normalized_over_available_components": True,
        "config": asdict(config), "errors": list(errors or []), "reason": reason,
        "methodology_notes": list(methodology_notes or []),
    }


def analyze_trend_template(
    data: pd.DataFrame, config: TrendTemplateConfig = DEFAULT_CONFIG, *,
    current_price: float | None = None, current_high: float | None = None,
    current_low: float | None = None, include_current_range: bool = True,
    live_bar_in_frame: bool = False,
) -> dict[str, Any]:
    """Evaluate the seven mandatory Trend Template conditions and optional evidence."""
    _validate_config(config)
    if not isinstance(include_current_range, bool) or not isinstance(live_bar_in_frame, bool):
        raise ValueError("include_current_range and live_bar_in_frame must be booleans")
    if live_bar_in_frame and (current_price is None or include_current_range):
        raise ValueError("live_bar_in_frame requires a live price and include_current_range=False")
    frame = _normalize_ohlcv(data, config.ohlc_validation_tolerance)
    has_live_price = current_price is not None
    live_range_replaces_current = (
        has_live_price and include_current_range and not live_bar_in_frame
    )
    minimum_required_bars = (
        config.minimum_daily_bars - 1
        if live_range_replaces_current
        else config.minimum_daily_bars
    )
    if len(frame) < minimum_required_bars:
        return _build_result(
            status="INSUFFICIENT_DATA", passed=False, criteria={}, score=None,
            overall_score=None, metrics={"daily_bars": len(frame)},
            component_scores={}, score_details={}, config=config,
            reason=(
                f"At least {minimum_required_bars} daily bars are required"
                f"{' including the current session candle' if live_bar_in_frame else ' plus the current live session range' if live_range_replaces_current else ' (completed daily candles only)' if has_live_price else ''}; "
                f"received {len(frame)}."
            ),
            methodology_notes=["Insufficient history is not a pass."],
        )
    price = (
        float(frame["close"].iloc[-1])
        if current_price is None
        else _finite_float(current_price, "current_price")
    )
    # When a live price is supplied, the frame contains completed prior
    # candles. Missing live high/low must therefore default to the live price,
    # not yesterday's range. Historical evaluation still uses the final bar's
    # actual high/low when no live price is supplied.
    live_high = (
        float(frame["high"].iloc[-1]) if current_high is None and not has_live_price
        else price if current_high is None
        else _finite_float(current_high, "current_high")
    )
    live_low = (
        float(frame["low"].iloc[-1]) if current_low is None and not has_live_price
        else price if current_low is None
        else _finite_float(current_low, "current_low")
    )
    if min(price, live_high, live_low) <= 0 or live_high < live_low or not (live_low <= price <= live_high):
        raise ValueError("Live price/high/low values are inconsistent")

    close = frame["close"]
    sma50 = close.rolling(config.ma_short, min_periods=config.ma_short).mean()
    sma150 = close.rolling(config.ma_intermediate, min_periods=config.ma_intermediate).mean()
    sma200 = close.rolling(config.ma_long, min_periods=config.ma_long).mean()
    if has_live_price:
        if live_bar_in_frame:
            # The current session's completed candle is already the last row:
            # replace its close with the current quote, rather than adding a
            # second observation or dropping an extra historical session.
            ma50 = float((close.tail(config.ma_short).sum() - close.iloc[-1] + price) / config.ma_short)
            ma150 = float((close.tail(config.ma_intermediate).sum() - close.iloc[-1] + price) / config.ma_intermediate)
            ma200 = float((close.tail(config.ma_long).sum() - close.iloc[-1] + price) / config.ma_long)
            old_ma200 = float(sma200.iloc[-1 - config.ma200_slope_lookback])
        else:
            # No current-session candle is in the frame. Replace the oldest
            # observation in each rolling window with the live quote.
            ma50 = float((close.tail(config.ma_short - 1).sum() + price) / config.ma_short)
            ma150 = float((close.tail(config.ma_intermediate - 1).sum() + price) / config.ma_intermediate)
            ma200 = float((close.tail(config.ma_long - 1).sum() + price) / config.ma_long)
            old_ma200 = float(sma200.iloc[-config.ma200_slope_lookback])
    else:
        ma50, ma150, ma200 = map(float, (sma50.iloc[-1], sma150.iloc[-1], sma200.iloc[-1]))
        old_ma200 = float(sma200.iloc[-1 - config.ma200_slope_lookback])
    ma200_slope_pct = _safe_pct_change(ma200, old_ma200)
    if ma200_slope_pct is None:
        raise ValueError("MA200 slope history is unavailable")

    # The source prefers a 4–5 month rising 200-day average. This longer
    # 100-session slope is context only; the one-month slope above remains
    # the sole mandatory Trend Template test.
    preferred_slope_lookback = 100
    preferred_slope_offset = (
        preferred_slope_lookback
        if has_live_price and not live_bar_in_frame
        else preferred_slope_lookback + 1
    )
    preferred_ma200_start = None
    if len(sma200) >= preferred_slope_offset:
        candidate = float(sma200.iloc[-preferred_slope_offset])
        if math.isfinite(candidate) and candidate > 0:
            preferred_ma200_start = candidate
    preferred_ma200_slope_pct = (
        _safe_pct_change(ma200, preferred_ma200_start)
        if preferred_ma200_start is not None
        else None
    )
    preferred_ma200_uptrend = (
        None if preferred_ma200_slope_pct is None
        else preferred_ma200_slope_pct > 0
    )
    tolerance = config.price_tolerance
    # The 52-week window contains 252 sessions in total. When a live range
    # replaces a not-yet-completed current session, use 251 prior bars plus
    # that range. Otherwise retain all 252 completed bars already in the frame.
    completed_window = config.lookback_52w_days - (
        1 if live_range_replaces_current else 0
    )
    last_52w = frame.tail(completed_window)
    if has_live_price and include_current_range:
        low_52w = min(float(last_52w["low"].min()), live_low)
        high_52w = max(float(last_52w["high"].max()), live_high)
    else:
        low_52w = float(last_52w["low"].min())
        high_52w = float(last_52w["high"].max())
    percent_above_low = (price / low_52w - 1.0) * 100.0
    percent_below_high = (1.0 - price / high_52w) * 100.0

    criteria = {
        "1_price_above_ma150_and_ma200": price > ma150 * (1.0 + tolerance) and price > ma200 * (1.0 + tolerance),
        "2_ma150_above_ma200": ma150 > ma200,
        "3_ma200_trending_up": ma200_slope_pct > config.minimum_ma200_slope_pct,
        "4_ma50_above_ma150_and_ma200": ma50 > ma150 and ma50 > ma200,
        "5_price_above_ma50": price > ma50 * (1.0 + tolerance),
        "6_price_at_least_30_percent_above_52w_low": percent_above_low >= config.minimum_advance_from_52w_low_pct,
        "7_price_within_25_percent_of_52w_high": percent_below_high <= config.maximum_distance_from_52w_high_pct,
    }
    passed_count = sum(value is True for value in criteria.values())
    passed = passed_count == 7

    weekly = _weekly_structure(frame, config)
    volume = _volume_evidence(frame, config)
    components = {
        "core_seven_conditions": 100.0 if passed else 0.0,
        "weekly_structure": weekly.get("score"),
        "volume_evidence": volume.get("score"),
        "absolute_advance_from_52w_low": min(100.0, max(0.0, percent_above_low)),
        "moving_average_alignment": 100.0 if criteria["2_ma150_above_ma200"] and criteria["4_ma50_above_ma150_and_ma200"] else 0.0,
        "ma200_trend_quality": min(100.0, max(0.0, ma200_slope_pct * 10.0)),
    }
    weights = {
        "core_seven_conditions": config.core_weight,
        "weekly_structure": config.weekly_structure_weight,
        "volume_evidence": config.volume_evidence_weight,
        "absolute_advance_from_52w_low": config.absolute_advance_weight,
        "moving_average_alignment": config.moving_average_weight,
        "ma200_trend_quality": config.trend_quality_weight,
    }
    available = [(key, value, weights[key]) for key, value in components.items() if value is not None and weights[key] > 0]
    denominator = sum(weight for _, _, weight in available)
    overall_score = sum(value * weight for _, value, weight in available) / denominator if denominator else None
    reason = "All seven mandatory Trend Template conditions passed." if passed else f"Trend Template failed: {7 - passed_count} of the seven mandatory conditions did not pass."
    notes = [
        "The user-selected seven Trend Template conditions are the only mandatory Trend Template gate; the book's relative-strength rule is intentionally excluded.",
        "No relative-strength rating, benchmark, or market-index comparison is used.",
        "MA200 must rise strictly versus 21 trading sessions earlier; a flat or falling MA200 fails.",
        "A 100-session MA200 slope is reported as preferred 4–5 month context only and is not a qualification condition.",
        "Weekly structure and volume are supporting evidence only and never change passed.",
        "The weighted overall score is a project ranking aid, not a gate; absolute_advance_from_52w_low is an absolute price change, not relative strength.",
        "The weekly higher-high/higher-low comparison uses four-week ranges, not confirmed swing pivots.",
        "When drop_last_week is true, only an incomplete final weekly bucket is excluded; completed Friday and holiday-shortened weeks remain included.",
        "Live SMAs replace the oldest observation in each rolling window with the current quote; extended-hours quotes do not redefine regular-session 52-week extremes.",
        "The weighted overall_score is a project ranking aid, not an official Minervini score; score is the count of passed core rules out of seven.",
    ]
    return _build_result(
        status="TREND_TEMPLATE_CONFIRMED" if passed else "TREND_TEMPLATE_NOT_CONFIRMED",
        passed=passed, criteria=criteria, score=passed_count,
        overall_score=overall_score,
        metrics={
            "price": round(price, 4), "ma50": round(ma50, 4),
            "ma150": round(ma150, 4), "ma200": round(ma200, 4),
            "ma200_slope_pct": round(ma200_slope_pct, 4),
            "ma200_slope_lookback_sessions": config.ma200_slope_lookback,
            "ma200_slope_start": round(old_ma200, 4),
            "ma200_slope_end": round(ma200, 4),
            "ma200_preferred_slope_pct": (
                round(preferred_ma200_slope_pct, 4)
                if preferred_ma200_slope_pct is not None else None
            ),
            "ma200_preferred_slope_lookback_sessions": preferred_slope_lookback,
            "ma200_preferred_uptrend": preferred_ma200_uptrend,
            "high_52w": round(high_52w, 4), "low_52w": round(low_52w, 4),
            "percent_above_52w_low": round(percent_above_low, 3),
            "percent_below_52w_high": round(percent_below_high, 3),
            "daily_bars": int(len(frame)),
            "live_bar_in_frame": bool(live_bar_in_frame),
            "current_range_included": bool(has_live_price and include_current_range),
        },
        component_scores=components,
        score_details={
            "weights": weights,
            "available_components": [key for key, _, _ in available],
            "normalized_over_available_components": True,
            "weekly_structure": weekly, "volume_evidence": volume,
        },
        config=config, reason=reason, methodology_notes=notes,
    )


def check_trend_template(
    df: pd.DataFrame, *,
    current_price: float | None = None,
    current_high: float | None = None,
    current_low: float | None = None,
    include_current_range: bool = True,
    live_bar_in_frame: bool = False,
    config: TrendTemplateConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Evaluate Trend Template using completed candles and optional live price inputs."""
    return analyze_trend_template(
        df,
        config,
        current_price=current_price,
        current_high=current_high,
        current_low=current_low,
        include_current_range=include_current_range,
        live_bar_in_frame=live_bar_in_frame,
    )


__all__ = ["TrendTemplateConfig", "DEFAULT_CONFIG", "analyze_trend_template", "check_trend_template"]
