"""Independent Weinstein Stage 1-4 analysis for the Minervini V2 scanner.

All four weekly stage reports are evaluated independently. A uniquely
confirmed Weinstein Stage 2 is the first qualification gate before the
separate Minervini daily Trend Template. Stage 1, 3 and 4 remain visible
diagnostic classifications and never remove a stock card. Thresholds are
configurable project screening proxies, not numeric rules attributed to
Stan Weinstein.
"""
from __future__ import annotations

from typing import Any
import math

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import last_trading_day_of_week, now_et


def _normalise_daily(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("daily_data must be a pandas DataFrame")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("daily_data must have a DatetimeIndex")
    names = {str(column).strip().lower(): column for column in data.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    frame = data[[names[name] for name in required]].copy()
    frame.columns = ["Open", "High", "Low", "Close", "Volume"]
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("America/New_York").tz_localize(None)
    frame = frame[~frame.index.isna()]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        raise ValueError("No valid OHLCV rows")
    prices = frame[["Open", "High", "Low", "Close"]]
    valid = (
        (prices > 0).all(axis=1)
        & (frame["Volume"] >= 0)
        & (frame["High"] >= prices[["Open", "Low", "Close"]].max(axis=1))
        & (frame["Low"] <= prices[["Open", "High", "Close"]].min(axis=1))
    )
    return frame.loc[valid]


def _weekly_bars(daily: pd.DataFrame, market_session: str | None) -> pd.DataFrame:
    weekly = daily.resample("W-FRI", label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    if weekly.empty:
        return weekly
    # Never classify from a partially formed current week during regular hours.
    # Do not discard a fully completed prior week merely because the live quote
    # monitor is running in the following week's regular session.
    last_daily_date = daily.index[-1].date()
    if str(market_session or "").upper() == "REGULAR":
        today = now_et().date()
        current_week_start = today - pd.Timedelta(days=today.weekday())
        last_bar_week_start = last_daily_date - pd.Timedelta(days=last_daily_date.weekday())
        if last_bar_week_start == current_week_start:
            return weekly.iloc[:-1]
    # A week is complete only when its final scheduled NYSE session is present.
    scheduled_last_session = last_trading_day_of_week(last_daily_date)
    if scheduled_last_session is None or last_daily_date != scheduled_last_session:
        weekly = weekly.iloc[:-1]
    return weekly


def _pct_change(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    start, end = float(series.iloc[-periods - 1]), float(series.iloc[-1])
    if not math.isfinite(start) or start <= 0 or not math.isfinite(end):
        return None
    return (end / start - 1.0) * 100.0


def _base_report(stage: str, weekly: pd.DataFrame, required: int) -> dict[str, Any]:
    if len(weekly) < required:
        return {
            "stage": stage, "available": False, "is_stage": False,
            "score": None, "threshold": None, "conditions": {},
            "metrics": {"completed_weekly_bars": int(len(weekly)), "required_weekly_bars": required},
            "reason": f"Need {required} completed weekly bars; received {len(weekly)}.",
        }
    return {}


def _finish(stage: str, conditions: dict, weights: dict, metrics: dict,
            threshold: float, required_conditions: tuple[str, ...]) -> dict[str, Any]:
    score = round(sum(weights[key] for key, passed in conditions.items() if passed), 2)
    passed = all(conditions[key] for key in required_conditions) and score >= threshold
    return {
        "stage": stage, "available": True, "is_stage": bool(passed),
        "score": score, "threshold": threshold, "conditions": conditions,
        "metrics": metrics,
        "reason": (
            f"{stage} structure confirmed by the configured screening rules."
            if passed else f"{stage} structure not confirmed; review the individual conditions."
        ),
    }


def detect_weinstein_stage1(weekly: pd.DataFrame, *, base_weeks: int = 26,
                            previous_weeks: int = 26, threshold: float = 70.0) -> dict[str, Any]:
    required = 30 + base_weeks + previous_weeks
    missing = _base_report("STAGE_1", weekly, required)
    if missing:
        return missing
    base = weekly.tail(base_weeks)
    previous = weekly.iloc[-(base_weeks + previous_weeks):-base_weeks]
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    ma_at_base_start = float(ma30.iloc[-(base_weeks + 1)])
    ma_before_base = float(ma30.iloc[-(base_weeks + 14)])
    prior_ma_slope = (ma_at_base_start / ma_before_base - 1.0) * 100 if ma_before_base > 0 else None
    current_ma_slope = (float(ma30.iloc[-1]) / float(ma30.iloc[-5]) - 1.0) * 100 if float(ma30.iloc[-5]) > 0 else None
    base_change = _pct_change(base["Close"], base_weeks - 1)
    prior_change = _pct_change(previous["Close"], previous_weeks - 1)
    base_width = (float(base["High"].max()) / float(base["Low"].min()) - 1.0) * 100
    distance = (float(weekly["Close"].iloc[-1]) / float(ma30.iloc[-1]) - 1.0) * 100
    half = max(1, base_weeks // 2)
    early_volume = float(base["Volume"].iloc[:half].mean())
    late_volume = float(base["Volume"].iloc[-half:].mean())
    volume_ratio = late_volume / early_volume if early_volume > 0 else None
    conditions = {
        "preceding_price_decline": prior_change is not None and prior_change <= -10.0,
        "preceding_30_week_average_declining": prior_ma_slope is not None and prior_ma_slope < 0,
        "sideways_base": base_change is not None and abs(base_change) <= 15.0,
        "base_range_not_excessively_wide": base_width <= 40.0,
        "30_week_average_flattening": current_ma_slope is not None and abs(current_ma_slope) <= 3.5,
        "price_near_30_week_average": abs(distance) <= 15.0,
        "volume_drying_up": volume_ratio is not None and volume_ratio < 1.0,
    }
    weights = {"preceding_price_decline": 15, "preceding_30_week_average_declining": 10,
               "sideways_base": 20, "base_range_not_excessively_wide": 10,
               "30_week_average_flattening": 25, "price_near_30_week_average": 15,
               "volume_drying_up": 5}
    return _finish("STAGE_1", conditions, weights, {
        "base_period_weeks": base_weeks, "previous_period_weeks": previous_weeks,
        "base_high": float(base["High"].max()), "base_low": float(base["Low"].min()),
        "base_width_pct": round(base_width, 3), "base_change_pct": base_change,
        "preceding_period_change_pct": prior_change, "preceding_ma30_slope_pct": prior_ma_slope,
        "ma30_slope_4w_pct": current_ma_slope, "price_distance_from_ma30_pct": round(distance, 3),
        "base_late_vs_early_volume_ratio": round(volume_ratio, 4) if volume_ratio is not None else None,
    }, threshold, ("preceding_price_decline", "preceding_30_week_average_declining",
                   "sideways_base", "30_week_average_flattening"))


def detect_weinstein_stage2(weekly: pd.DataFrame, *, breakout_lookback: int = 26,
                            min_breakout_volume_ratio: float = 2.0,
                            threshold: float = 70.0) -> dict[str, Any]:
    required = max(43, breakout_lookback + 1)
    missing = _base_report("STAGE_2", weekly, required)
    if missing:
        return missing
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    current = float(weekly["Close"].iloc[-1])
    average = float(ma30.iloc[-1])
    slope = (average / float(ma30.iloc[-14]) - 1.0) * 100 if float(ma30.iloc[-14]) > 0 else None
    trend_13w = _pct_change(weekly["Close"], 13)
    prior_high = float(weekly["High"].iloc[-(breakout_lookback + 1):-1].max())
    breakout = current > prior_high
    prior_volume = float(weekly["Volume"].iloc[-5:-1].mean())
    volume_ratio = float(weekly["Volume"].iloc[-1]) / prior_volume if prior_volume > 0 else None
    prior_four_week_volume = float(weekly["Volume"].iloc[-8:-4].mean())
    recent_four_week_volume = float(weekly["Volume"].iloc[-4:].mean())
    buildup_ratio = (
        recent_four_week_volume / prior_four_week_volume
        if prior_four_week_volume > 0 else None
    )
    # Match the additional confirmation path in Stock Stage System 1.4.0:
    # a sustained four-week build-up can confirm demand even without a single
    # week reaching the 2x spike threshold.
    volume_spike_confirmed = (
        volume_ratio is not None and volume_ratio >= min_breakout_volume_ratio
    )
    volume_buildup_confirmed = (
        buildup_ratio is not None
        and buildup_ratio >= 2.0
        and float(weekly["Volume"].iloc[-1]) > float(weekly["Volume"].iloc[-2])
    )
    volume_confirmed = breakout and (volume_spike_confirmed or volume_buildup_confirmed)
    conditions = {
        "price_above_30_week_average": current > average,
        "30_week_average_rising": slope is not None and slope > 0,
        "positive_13_week_price_trend": trend_13w is not None and trend_13w > 0,
        "breakout_above_prior_resistance": breakout,
        "breakout_volume_expansion": volume_confirmed,
    }
    weights = {"price_above_30_week_average": 35, "30_week_average_rising": 35,
               "positive_13_week_price_trend": 20, "breakout_above_prior_resistance": 5,
               "breakout_volume_expansion": 5}
    return _finish("STAGE_2", conditions, weights, {
        "current_close": current, "ma30": average, "ma30_slope_13w_pct": slope,
        "price_return_13w_pct": trend_13w, "prior_resistance": prior_high,
        "breakout": breakout, "latest_volume_vs_previous_4_week_average": volume_ratio,
        "recent_4w_vs_prior_4w_volume_ratio": buildup_ratio,
        "breakout_volume_spike_confirmed": volume_spike_confirmed,
        "breakout_volume_buildup_confirmed": volume_buildup_confirmed,
        "breakout_volume_confirmed": volume_confirmed,
        "breakout_volume_ratio_threshold": min_breakout_volume_ratio,
        "breakout_volume_buildup_ratio_threshold": 2.0,
    }, threshold, ("price_above_30_week_average", "30_week_average_rising",
                   "positive_13_week_price_trend"))


def detect_weinstein_stage3(weekly: pd.DataFrame, *, prior_advance_min_pct: float = 20.0,
                            range_lookback: int = 26, threshold: float = 65.0) -> dict[str, Any]:
    required = max(43, range_lookback * 2)
    missing = _base_report("STAGE_3", weekly, required)
    if missing:
        return missing
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    prior = weekly["Close"].iloc[-2 * range_lookback:-range_lookback]
    current_window = weekly.iloc[-range_lookback:]
    prior_advance = _pct_change(prior, len(prior) - 1)
    base_change = _pct_change(current_window["Close"], range_lookback - 1)
    slope = (float(ma30.iloc[-1]) / float(ma30.iloc[-5]) - 1.0) * 100 if float(ma30.iloc[-5]) > 0 else None
    distance = (float(weekly["Close"].iloc[-1]) / float(ma30.iloc[-1]) - 1.0) * 100
    last13 = weekly.iloc[-13:]
    down = last13.loc[last13["Close"].diff() < 0, "Volume"].mean()
    up = last13.loc[last13["Close"].diff() > 0, "Volume"].mean()
    distribution_ratio = float(down / up) if pd.notna(down) and pd.notna(up) and up > 0 else None
    conditions = {
        "substantial_preceding_advance": prior_advance is not None and prior_advance >= prior_advance_min_pct,
        "30_week_average_flattening": slope is not None and abs(slope) <= 3.5,
        "sideways_or_topping_price_action": base_change is not None and abs(base_change) <= 20.0,
        "price_interacting_with_30_week_average": abs(distance) <= 15.0,
        "heavier_volume_on_down_weeks": distribution_ratio is not None and distribution_ratio > 1.0,
    }
    weights = {"substantial_preceding_advance": 25, "30_week_average_flattening": 25,
               "sideways_or_topping_price_action": 20, "price_interacting_with_30_week_average": 15,
               "heavier_volume_on_down_weeks": 15}
    return _finish("STAGE_3", conditions, weights, {
        "preceding_advance_pct": prior_advance, "topping_window_weeks": range_lookback,
        "topping_window_change_pct": base_change,
        "topping_range_high": float(current_window["High"].max()),
        "topping_range_low": float(current_window["Low"].min()),
        "price_distance_from_ma30_pct": round(distance, 3),
        "down_week_vs_up_week_average_volume_ratio": distribution_ratio,
    }, threshold, ("substantial_preceding_advance", "30_week_average_flattening",
                   "sideways_or_topping_price_action"))


def detect_weinstein_stage4(weekly: pd.DataFrame, *, structure_lookback: int = 13,
                            threshold: float = 70.0) -> dict[str, Any]:
    required = max(43, structure_lookback + 30)
    missing = _base_report("STAGE_4", weekly, required)
    if missing:
        return missing
    ma30 = weekly["Close"].rolling(30, min_periods=30).mean()
    current = float(weekly["Close"].iloc[-1])
    average = float(ma30.iloc[-1])
    slope = (average / float(ma30.iloc[-14]) - 1.0) * 100 if float(ma30.iloc[-14]) > 0 else None
    trend_13w = _pct_change(weekly["Close"], 13)
    recent = weekly.tail(structure_lookback)
    midpoint = max(4, structure_lookback // 2)
    first, second = recent.iloc[:midpoint], recent.iloc[midpoint:]
    lower_highs = float(second["High"].max()) < float(first["High"].max())
    lower_lows = float(second["Low"].min()) < float(first["Low"].min())
    prior_support = float(weekly["Low"].iloc[-27:-1].min())
    support_break = current < prior_support
    conditions = {
        "price_below_30_week_average": current < average,
        "30_week_average_declining": slope is not None and slope < 0,
        "negative_13_week_price_trend": trend_13w is not None and trend_13w < 0,
        "lower_highs_and_lower_lows": lower_highs and lower_lows,
        "breakdown_below_prior_26_week_support": support_break,
    }
    weights = {"price_below_30_week_average": 30, "30_week_average_declining": 30,
               "negative_13_week_price_trend": 20, "lower_highs_and_lower_lows": 10,
               "breakdown_below_prior_26_week_support": 10}
    return _finish("STAGE_4", conditions, weights, {
        "current_close": current, "ma30": average, "ma30_slope_13w_pct": slope,
        "price_return_13w_pct": trend_13w, "lower_highs": lower_highs,
        "lower_lows": lower_lows, "prior_26_week_support": prior_support,
        "support_breakdown": support_break,
    }, threshold, ("price_below_30_week_average", "30_week_average_declining",
                   "negative_13_week_price_trend"))


def analyze_weinstein_stages(daily_data: pd.DataFrame, *,
                             market_session: str | None = None) -> dict[str, Any]:
    """Evaluate all four Weinstein stages independently from completed weekly bars.

    This is a diagnostic filter group only. Its output must not affect whether a
    stock is analyzed, displayed as a card, qualified by Minervini or monitored.
    """
    daily = _normalise_daily(daily_data)
    weekly = _weekly_bars(daily, market_session)
    detectors = {
        "STAGE_1": lambda: detect_weinstein_stage1(weekly),
        "STAGE_2": lambda: detect_weinstein_stage2(weekly),
        "STAGE_3": lambda: detect_weinstein_stage3(weekly),
        "STAGE_4": lambda: detect_weinstein_stage4(weekly),
    }
    reports: dict[str, dict[str, Any]] = {}
    for name, detector in detectors.items():
        try:
            reports[name] = detector()
        except Exception as exc:
            reports[name] = {
                "stage": name, "available": False, "is_stage": False,
                "score": None, "threshold": None, "conditions": {},
                "metrics": {}, "reason": str(exc), "error": str(exc),
            }
    available = any(report.get("available") for report in reports.values())
    candidates = [name for name, report in reports.items() if report.get("is_stage")]
    if len(candidates) == 1:
        label, confirmed = candidates[0], True
    elif not available:
        label, confirmed = "UNAVAILABLE", False
    else:
        label, confirmed = "TRANSITION_OR_UNCONFIRMED", False
    return {
        "stage": label,
        "label": {
            "STAGE_1": "Stage 1 — التجميع",
            "STAGE_2": "Stage 2 — الاتجاه الصاعد",
            "STAGE_3": "Stage 3 — التوزيع",
            "STAGE_4": "Stage 4 — الاتجاه الهابط",
            "TRANSITION_OR_UNCONFIRMED": "مرحلة انتقالية / غير مؤكدة",
            "UNAVAILABLE": "بيانات أسبوعية غير كافية",
        }.get(label, label),
        "available": available,
        "is_confirmed": confirmed,
        "confirmed_candidate_count": len(candidates),
        "completed_weekly_bars": int(len(weekly)),
        "as_of_week": weekly.index[-1].date().isoformat() if len(weekly) else None,
        "stage_results": reports,
        "scores_are_probabilities": False,
        "qualification_role": "qualification_gate",
        "reason": (
            "Weinstein Stage 2 is confirmed; the stock may advance to Minervini Trend Template."
            if label == "STAGE_2" and confirmed else
            f"Weinstein {label.replace('_', ' ')} is confirmed; it does not satisfy the Stage 2 entry gate."
            if confirmed else
            "No single Weinstein stage was confirmed; all four detector results remain available for review."
        ),
    }
