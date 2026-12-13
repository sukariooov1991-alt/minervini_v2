"""
Standalone Stage 1 analyzer — Minervini-aligned quantitative implementation.

Integrated Stage 1 analyzer for the Minervini V2 application. The quantitative
core is kept independent, while compatibility adapters preserve the public
interfaces consumed by the application pipeline.

Strategy interpretation:
- Stage 1 = Neglect / Consolidation.
- Core source concepts: sideways price action; price oscillating around the
  200-day or 40-week moving average without a meaningful trend; volume
  generally contracts during the base; a preceding Stage 4 decline is common
  context but is not mandatory.
- ATR contraction, weekly-range contraction, liquidity diagnostics, scoring,
  and all numerical thresholds are project-defined quantitative proxies.
  They are not numerical rules published by Mark Minervini.

The Stage 1 classifier in this module does NOT confirm Stage 2 or generate buy
signals. A separate compatibility diagnostic reports observable price/volume
clues consistent with institutional demand; it cannot identify the traders.

Input:
    pandas DataFrame with DatetimeIndex and Open, High, Low, Close, Volume
    columns (case-insensitive), containing daily OHLCV data.

Dependencies:
    pandas >= 1.5
    numpy >= 1.23

Important data conventions:
    By default the most recent weekly bucket is excluded. This avoids
    accidentally treating an in-progress week as complete (including Friday
    data whose market session may not yet have closed). Set
    drop_last_week=False only when the caller can guarantee that the last
    weekly bar is complete.

    OHLC prices must use one consistent corporate-action basis across the
    full history. The application's stock-history path currently requests
    Yahoo Finance with auto_adjust=False: Yahoo's split-adjusted OHLC values
    are used, but cash distributions are not back-adjusted. Do not mix this
    series with auto_adjust=True data or Adj Close-derived prices. Changing
    this basis requires rebuilding the candle cache and validating all
    downstream price/volume calculations. This module cannot detect or repair
    corporate-action discontinuities from OHLCV values alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from minervini_v2.data.market_time import (
    current_trading_week_is_complete, last_trading_day_of_week, today_et,
)


@dataclass(frozen=True)
class Stage1Config:
    # History
    base_weeks: int = 26
    recent_weeks: int = 4
    comparison_weeks: int = 13
    minimum_daily_bars: int = 260
    drop_last_week: bool = True

    # Sideways-base thresholds (project proxies, not source-published values)
    maximum_base_range_pct: float = 30.0
    maximum_net_drift_pct: float = 8.0

    # Moving-average behaviour
    ma_proximity_pct: float = 10.0
    minimum_weeks_near_either_ma_pct: float = 60.0
    maximum_ma200_slope_pct: float = 6.0
    maximum_ma40_slope_pct: float = 6.0
    ma_slope_lookback_weeks: int = 13

    # Contraction ratios: final 4 base weeks / 13 completed weeks before the base
    atr_period: int = 14
    maximum_atr_ratio: float = 0.90
    maximum_weekly_range_ratio: float = 0.90
    maximum_volume_ratio: float = 0.85
    maximum_non_expanding_volume_ratio: float = 1.00

    # Liquidity context threshold for diagnostics only; it never gates Stage 1.
    minimum_average_daily_dollar_volume: float = 1_000_000.0

    # Classification thresholds
    qualified_score: float = 70.0
    watch_score: float = 50.0


DEFAULT_CONFIG = Stage1Config()


def _normalise_daily_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("data must have a pandas DatetimeIndex")

    names = {str(col).strip().lower(): col for col in data.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    frame = data[[names[name] for name in required]].copy()
    frame.columns = ["Open", "High", "Low", "Close", "Volume"]

    # Make timestamps consistently timezone-naive without changing their
    # displayed wall-clock dates. Yahoo daily bars are date-labelled sessions.
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)

    frame = frame[~frame.index.isna()]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()

    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite")
    positive_prices = (frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
    nonnegative_volume = frame["Volume"] >= 0
    valid_high = frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1)
    valid_low = frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1)
    if not (valid_high & valid_low).all():
        raise ValueError("Invalid OHLC relationship")
    frame = frame[positive_prices & nonnegative_volume]

    if frame.empty:
        raise ValueError("No valid OHLCV rows remain after data validation")
    return frame


def _make_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.resample("W-FRI", label="right", closed="right").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    ).dropna(subset=["Open", "High", "Low", "Close"])


def _true_range(daily: pd.DataFrame) -> pd.Series:
    previous_close = daily["Close"].shift(1)
    return pd.concat(
        [
            daily["High"] - daily["Low"],
            (daily["High"] - previous_close).abs(),
            (daily["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return None
    return float(numerator / denominator)


def _lower_is_better_score(
    value: Optional[float], target: float, zero_score_at: float
) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    if value <= target:
        return 100.0
    if value >= zero_score_at:
        return 0.0
    return float(100.0 * (zero_score_at - value) / (zero_score_at - target))


def _result(
    status: str,
    score: float,
    reason: str,
    metrics: Optional[dict] = None,
    component_scores: Optional[dict] = None,
    checks: Optional[dict] = None,
    config: Stage1Config = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    return {
        "status": status,
        "score": round(float(score), 2),
        "reason": reason,
        "metrics": metrics or {},
        "component_scores": component_scores or {},
        "checks": checks or {},
        "config": asdict(config),
    }


def analyze_stage1(
    data: pd.DataFrame,
    config: Stage1Config = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """
    Evaluate a daily OHLCV series for a Stage 1-like consolidation base.

    Status values:
      STAGE1_QUALIFIED: core gates pass and quality score >= qualified_score
      STAGE1_WATCH: core gates pass but score is below qualified_score
      STAGE1_NOT_QUALIFIED: a core gate fails or the quality score is below the watch threshold
      INSUFFICIENT_DATA: required history or indicator data is unavailable

    The score is a ranking aid, not a probability.
    """
    if not isinstance(config, Stage1Config):
        raise TypeError("config must be a Stage1Config")
    integer_fields = (
        "base_weeks", "recent_weeks", "comparison_weeks",
        "minimum_daily_bars", "atr_period", "ma_slope_lookback_weeks",
    )
    for name in integer_fields:
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(config.drop_last_week, bool):
        raise ValueError("drop_last_week must be a boolean")
    numeric_fields = (
        "maximum_base_range_pct",
        "maximum_net_drift_pct",
        "ma_proximity_pct",
        "minimum_weeks_near_either_ma_pct",
        "maximum_ma200_slope_pct",
        "maximum_ma40_slope_pct",
        "maximum_atr_ratio",
        "maximum_weekly_range_ratio",
        "maximum_volume_ratio",
        "maximum_non_expanding_volume_ratio",
        "minimum_average_daily_dollar_volume",
        "qualified_score",
        "watch_score",
    )
    for name in numeric_fields:
        value = getattr(config, name)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
    if config.base_weeks < 8:
        raise ValueError("base_weeks must be at least 8")
    if config.recent_weeks < 1 or config.comparison_weeks < 1:
        raise ValueError("recent_weeks and comparison_weeks must be positive")
    if config.recent_weeks + config.comparison_weeks > config.base_weeks:
        raise ValueError("recent_weeks + comparison_weeks must not exceed base_weeks")
    if not 0 <= config.watch_score <= config.qualified_score <= 100:
        raise ValueError("Require 0 <= watch_score <= qualified_score <= 100")
    positive_fields = {
        "minimum_daily_bars": config.minimum_daily_bars,
        "atr_period": config.atr_period,
        "ma_slope_lookback_weeks": config.ma_slope_lookback_weeks,
    }
    if any(value < 1 for value in positive_fields.values()):
        raise ValueError(f"Configuration values must be positive: {positive_fields}")
    if config.minimum_average_daily_dollar_volume < 0:
        raise ValueError("minimum_average_daily_dollar_volume cannot be negative")
    if not 0 <= config.minimum_weeks_near_either_ma_pct <= 100:
        raise ValueError("minimum_weeks_near_either_ma_pct must be between 0 and 100")
    for name in ("maximum_base_range_pct", "maximum_net_drift_pct",
                 "ma_proximity_pct", "maximum_ma200_slope_pct",
                 "maximum_ma40_slope_pct", "maximum_atr_ratio",
                 "maximum_weekly_range_ratio", "maximum_volume_ratio",
                 "maximum_non_expanding_volume_ratio"):
        value = getattr(config, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")

    daily = _normalise_daily_ohlcv(data)
    if len(daily) < config.minimum_daily_bars:
        return _result(
            "INSUFFICIENT_DATA", 0,
            f"Need {config.minimum_daily_bars} daily bars; received {len(daily)}.",
            {"daily_bars": int(len(daily))}, config=config,
        )

    weekly_all = _make_weekly(daily)
    weekly = weekly_all.iloc[:-1] if config.drop_last_week and len(weekly_all) else weekly_all
    # Need 40 weekly observations before the first base week so MA40 exists
    # throughout the base. The extra slope lookback is covered by the base
    # itself; daily history must also support MA200 before the base begins.
    required_weeks = max(
        config.base_weeks + config.comparison_weeks,
        config.base_weeks + 40,
    )
    if len(weekly) < required_weeks:
        return _result(
            "INSUFFICIENT_DATA", 0,
            f"Need {required_weeks} completed weekly bars; received {len(weekly)}.",
            {"completed_weekly_bars": int(len(weekly))}, config=config,
        )

    base = weekly.tail(config.base_weeks)
    base_start = base.index[0]
    base_end = base.index[-1]
    recent = base.tail(config.recent_weeks)
    # Compare the newest base weeks with the completed weeks immediately
    # before the base (the prior decline/transition), not with weeks inside
    # the base itself. This keeps the ATR, range and volume contraction
    # comparisons anchored to the same pre-base reference window.
    comparison = weekly.loc[weekly.index < base_start].tail(config.comparison_weeks)
    if len(comparison) != config.comparison_weeks:
        return _result(
            "INSUFFICIENT_DATA", 0,
            f"Need {config.comparison_weeks} completed pre-base comparison weeks.",
            {"pre_base_comparison_weeks": int(len(comparison))}, config=config,
        )

    # A) Sideways price action.
    base_high = float(base["High"].max())
    base_low = float(base["Low"].min())
    base_range_pct = (base_high / base_low - 1.0) * 100.0
    first_close = float(base["Close"].iloc[0])
    last_close = float(base["Close"].iloc[-1])
    net_drift_pct = abs(last_close / first_close - 1.0) * 100.0

    # B) Relationship to long-term averages. Require enough weekly history
    # for a genuine 40-week average across the entire base.
    daily = daily.copy()
    daily["MA200"] = daily["Close"].rolling(200, min_periods=200).mean()
    weekly_ma40 = weekly["Close"].rolling(40, min_periods=40).mean()

    daily_weekly = daily.loc[(daily.index > base_start - pd.Timedelta(days=7)) &
                             (daily.index <= base_end)].copy()
    daily_weekly["week_end"] = daily_weekly.index.to_period("W-FRI").end_time.normalize()
    daily_weekly_last = daily_weekly.groupby("week_end").tail(1).set_index("week_end")
    ma200_weekly = daily_weekly_last["MA200"].reindex(base.index)
    ma40_base = weekly_ma40.reindex(base.index)

    close = base["Close"]
    near_200 = (
        (close.sub(ma200_weekly).abs() / ma200_weekly) * 100.0
        <= config.ma_proximity_pct
    )
    near_40 = (
        (close.sub(ma40_base).abs() / ma40_base) * 100.0
        <= config.ma_proximity_pct
    )
    valid_ma = ma200_weekly.notna() & ma40_base.notna()
    if int(valid_ma.sum()) < config.base_weeks:
        return _result(
            "INSUFFICIENT_DATA", 0,
            "Complete MA200/MA40 coverage is unavailable across the base window.",
            {"base_weeks": int(len(base)), "valid_ma_weeks": int(valid_ma.sum())},
            config=config,
        )
    near_either_pct = float((near_200 | near_40).mean() * 100.0)

    def percentage_slope(series: pd.Series, lookback: int) -> Optional[float]:
        clean = series.dropna()
        if len(clean) <= lookback:
            return None
        start_value = float(clean.iloc[-(lookback + 1)])
        end_value = float(clean.iloc[-1])
        if start_value <= 0:
            return None
        return (end_value / start_value - 1.0) * 100.0

    ma200_slope = percentage_slope(ma200_weekly, config.ma_slope_lookback_weeks)
    ma40_slope = percentage_slope(ma40_base, config.ma_slope_lookback_weeks)
    if ma200_slope is None or ma40_slope is None:
        return _result(
            "INSUFFICIENT_DATA", 0,
            "Not enough valid MA200 and MA40 observations to calculate both slopes.",
            {"ma200_slope_available": ma200_slope is not None,
             "ma40_slope_available": ma40_slope is not None},
            config=config,
        )

    # C) ATR% contraction, recent N weeks versus preceding comparison window.
    # Wilder ATR (RMA), rather than a simple rolling mean.
    true_range = _true_range(daily)
    # Wilder's RMA starts from an SMA seed; pandas EWM with
    # adjust=False/min_periods does not reproduce that initialization.
    atr = pd.Series(float("nan"), index=true_range.index, dtype="float64")
    if len(true_range) >= config.atr_period:
        seed_index = config.atr_period - 1
        atr.iloc[seed_index] = float(true_range.iloc[:config.atr_period].mean())
        for index in range(config.atr_period, len(true_range)):
            atr.iloc[index] = (
                atr.iloc[index - 1] * (config.atr_period - 1)
                + float(true_range.iloc[index])
            ) / config.atr_period
    daily["ATR"] = atr
    daily["ATR_pct"] = daily["ATR"] / daily["Close"] * 100.0
    # Match daily observations to the exact W-FRI buckets used by the weekly
    # resample. This avoids hand-built date offsets and remains correct when
    # the first trading session of a week is Tuesday/Wednesday after holidays.
    daily_week_periods = daily.index.to_period("W-FRI")
    recent_periods = recent.index.to_period("W-FRI")
    comparison_periods = comparison.index.to_period("W-FRI")
    recent_atr_values = daily.loc[
        daily_week_periods.isin(recent_periods), "ATR_pct"
    ].dropna()
    comparison_atr_values = daily.loc[
        daily_week_periods.isin(comparison_periods), "ATR_pct"
    ].dropna()
    atr_ratio = _ratio(
        float(recent_atr_values.mean()) if len(recent_atr_values) else np.nan,
        float(comparison_atr_values.mean()) if len(comparison_atr_values) else np.nan,
    )

    # D) Weekly range contraction: average (High-Low)/Close.
    weekly_range_pct = (weekly["High"] - weekly["Low"]) / weekly["Close"] * 100.0
    recent_range_mean = float(weekly_range_pct.reindex(recent.index).mean())
    comparison_range_mean = float(weekly_range_pct.reindex(comparison.index).mean())
    weekly_range_ratio = _ratio(recent_range_mean, comparison_range_mean)

    # E) Volume contraction uses the same pre-base reference window.
    recent_volume_mean = float(recent["Volume"].mean())
    comparison_volume_mean = float(comparison["Volume"].mean())
    volume_ratio = _ratio(recent_volume_mean, comparison_volume_mean)

    # F) Liquidity safeguard, not an accumulation signal.
    average_dollar_volume = float((daily["Close"] * daily["Volume"]).tail(20).mean())
    liquidity_ok = (
        config.minimum_average_daily_dollar_volume <= 0
        or average_dollar_volume >= config.minimum_average_daily_dollar_volume
    )

    # Stage 4 context is diagnostic only: prior 52-week closing drawdown
    # ending before the base starts, not a qualification gate.
    context_daily = daily.loc[daily.index < base_start].tail(260)
    if len(context_daily):
        prior_peak = float(context_daily["Close"].max())
        prebase_last = float(context_daily["Close"].iloc[-1])
        prior_decline_pct = (
            (prior_peak - prebase_last) / prior_peak * 100.0 if prior_peak > 0 else None
        )
    else:
        prior_decline_pct = None

    sideways_ok = (
        base_range_pct <= config.maximum_base_range_pct
        and net_drift_pct <= config.maximum_net_drift_pct
    )
    ma200_slope_ok = abs(ma200_slope) <= config.maximum_ma200_slope_pct
    ma40_slope_ok = abs(ma40_slope) <= config.maximum_ma40_slope_pct
    # A week qualifies only when price is near an average whose own slope is
    # sufficiently flat. This prevents proximity to a strongly trending MA
    # from being mistaken for consolidation.
    near_stable_either = (near_200 & ma200_slope_ok) | (near_40 & ma40_slope_ok)
    near_stable_pct = float(near_stable_either.mean() * 100.0)
    ma_stability_ok = near_stable_pct >= config.minimum_weeks_near_either_ma_pct
    volume_non_expanding = (
        volume_ratio is not None
        and volume_ratio <= config.maximum_non_expanding_volume_ratio
    )
    # The source mapping defines Stage 1 through sideways action, stable-MA
    # proximity, and non-expanding volume. Liquidity remains diagnostic only.
    core_ok = sideways_ok and ma_stability_ok and volume_non_expanding

    sideways_score = 0.5 * (
        _lower_is_better_score(
            base_range_pct, config.maximum_base_range_pct,
            config.maximum_base_range_pct * 1.5,
        )
        + _lower_is_better_score(
            net_drift_pct, config.maximum_net_drift_pct,
            config.maximum_net_drift_pct * 1.5,
        )
    )
    proximity_score = min(
        100.0,
        near_stable_pct / max(config.minimum_weeks_near_either_ma_pct, 1e-9) * 100.0,
    )

    # Score the two moving averages independently; never let a flat MA hide a
    # sharply trending other MA. If one is unavailable, score the available one.
    ma_slope_scores = []
    if ma200_slope is not None:
        ma_slope_scores.append(
            _lower_is_better_score(
                abs(ma200_slope), config.maximum_ma200_slope_pct,
                config.maximum_ma200_slope_pct * 2.0,
            )
        )
    if ma40_slope is not None:
        ma_slope_scores.append(
            _lower_is_better_score(
                abs(ma40_slope), config.maximum_ma40_slope_pct,
                config.maximum_ma40_slope_pct * 2.0,
            )
        )
    slope_score = float(np.mean(ma_slope_scores)) if ma_slope_scores else 0.0
    ma_score = 0.7 * proximity_score + 0.3 * slope_score

    atr_score = _lower_is_better_score(
        atr_ratio, config.maximum_atr_ratio, config.maximum_atr_ratio * 1.5
    )
    range_score = _lower_is_better_score(
        weekly_range_ratio, config.maximum_weekly_range_ratio,
        config.maximum_weekly_range_ratio * 1.5,
    )
    volume_score = _lower_is_better_score(
        volume_ratio, config.maximum_volume_ratio,
        config.maximum_volume_ratio * 1.5,
    )
    # Weights are project choices, not Minervini rules. Normalize the
    # remaining five quality components; liquidity is not part of the score.
    component_scores = {
        "sideways_price_action": round(sideways_score, 2),
        "moving_average_stability": round(ma_score, 2),
        "atr_contraction": round(atr_score, 2),
        "weekly_range_contraction": round(range_score, 2),
        "volume_contraction": round(volume_score, 2),
    }
    score = (
        0.25 * sideways_score
        + 0.20 * ma_score
        + 0.15 * atr_score
        + 0.15 * range_score
        + 0.15 * volume_score
    ) / 0.90

    if not core_ok:
        status = "STAGE1_NOT_QUALIFIED"
        failed = []
        if not sideways_ok:
            failed.append("sideways price action")
        if not ma_stability_ok:
            failed.append("stable proximity to MA200/MA40")
        if not volume_non_expanding:
            failed.append("non-expanding volume during the base")
        reason = "Failed core condition(s): " + ", ".join(failed) + "."
    elif score >= config.qualified_score:
        status = "STAGE1_QUALIFIED"
        reason = "Core Stage 1 conditions pass and quantitative base quality meets threshold."
    elif score >= config.watch_score:
        status = "STAGE1_WATCH"
        reason = "Core Stage 1 conditions pass; supporting base quality warrants monitoring."
    else:
        status = "STAGE1_NOT_QUALIFIED"
        reason = "Core gates pass, but the quantitative base-quality score is below the watch threshold."

    metrics = {
        "daily_bars": int(len(daily)),
        "completed_weekly_bars": int(len(weekly)),
        "base_weeks": int(len(base)),
        "base_start": base_start.date().isoformat(),
        "base_end": base_end.date().isoformat(),
        "base_range_pct": round(base_range_pct, 3),
        "net_drift_pct": round(net_drift_pct, 3),
        "weeks_near_ma200_or_ma40_pct": round(near_either_pct, 2),
        "weeks_near_flat_ma200_or_ma40_pct": round(near_stable_pct, 2),
        "ma200_slope_pct_over_lookback": (
            round(ma200_slope, 3) if ma200_slope is not None else None
        ),
        "ma40_slope_pct_over_lookback": (
            round(ma40_slope, 3) if ma40_slope is not None else None
        ),
        "recent_to_comparison_atr_pct_ratio": (
            round(atr_ratio, 4) if atr_ratio is not None else None
        ),
        "recent_to_comparison_weekly_range_ratio": (
            round(weekly_range_ratio, 4) if weekly_range_ratio is not None else None
        ),
        "recent_to_comparison_volume_ratio": (
            round(volume_ratio, 4) if volume_ratio is not None else None
        ),
        "average_daily_dollar_volume_20d": round(average_dollar_volume, 2),
        "prior_decline_pct_diagnostic_only": (
            round(prior_decline_pct, 3) if prior_decline_pct is not None else None
        ),
    }
    checks = {
        "sideways_price_action_pass": bool(sideways_ok),
        "price_near_flat_ma200_or_ma40_pass": bool(ma_stability_ok),
        "ma200_slope_within_limit": bool(ma200_slope_ok),
        "ma40_slope_within_limit": bool(ma40_slope_ok),
        "liquidity_safeguard_pass": bool(liquidity_ok),
        "liquidity_is_diagnostic_only": True,
        "atr_contraction_diagnostic_pass": bool(
            atr_ratio is not None and atr_ratio <= config.maximum_atr_ratio
        ),
        "weekly_range_contraction_diagnostic_pass": bool(
            weekly_range_ratio is not None
            and weekly_range_ratio <= config.maximum_weekly_range_ratio
        ),
        "volume_contraction_diagnostic_pass": bool(
            volume_ratio is not None and volume_ratio <= config.maximum_volume_ratio
        ),
        "volume_non_expanding_core_pass": bool(volume_non_expanding),
        "prior_stage4_decline_required": False,
        "institutional_accumulation_evaluated": False,
        "stage2_or_buy_signal_confirmed": False,
        "core_conditions_pass": bool(core_ok),
    }

    return {
        "status": status,
        "score": round(float(score), 2),
        "reason": reason,
        "interpretation": (
            "Stage 1-like consolidation candidate only; this is not Stage 2 confirmation "
            "and not a buy signal."
        ),
        "metrics": metrics,
        "component_scores": component_scores,
        "checks": checks,
        "methodology_notes": [
            "Stage 1 is Neglect / Consolidation, not institutional accumulation.",
            "A preceding Stage 4 decline is common context, not a mandatory condition.",
            "ATR, weekly-range contraction, liquidity, weights and thresholds are project-defined proxies.",
            "A non-expanding volume ratio is a project-defined core safeguard; stronger contraction improves the score.",
            "Liquidity is reported as diagnostic context only and does not gate Stage 1 or affect its score.",
            "Input OHLC prices must use one consistent corporate-action basis. The application uses Yahoo auto_adjust=False (split-adjusted OHLC without cash-distribution back-adjustment); corporate actions are not auto-detected.",
            "Daily ATR observations are assigned to the exact W-FRI weekly buckets used by the base and comparison windows.",
            "Volume contraction is a base-quality diagnostic and is not proof of institutional buying.",
            "No Stage 2 breakout, institutional accumulation confirmation, or buy signal is produced.",
            "The score is a heuristic ranking score, not a statistical probability.",
        ],
        "config": asdict(config),
    }


if __name__ == "__main__":
    print(
        "Standalone Stage 1 analyzer. Import analyze_stage1(data) and pass "
        "a daily OHLCV DataFrame. See module docstring for assumptions."
    )

# ---------------------------------------------------------------------------
# Application compatibility layer
# ---------------------------------------------------------------------------
# The quantitative analyzer above is the source of truth. These adapters retain
# the established Stage 1 API expected by pipeline.py, stage2.py, and the UI.

STAGE1_PROXY = {
    "minimum_completed_weeks": 66,
    "base_lookback_weeks": DEFAULT_CONFIG.base_weeks,
    "maximum_base_range_pct": DEFAULT_CONFIG.maximum_base_range_pct,
    "maximum_net_drift_pct": DEFAULT_CONFIG.maximum_net_drift_pct,
    "ma_proximity_pct": DEFAULT_CONFIG.ma_proximity_pct,
    "minimum_weeks_near_either_ma_pct": DEFAULT_CONFIG.minimum_weeks_near_either_ma_pct,
    "recent_volume_weeks": DEFAULT_CONFIG.recent_weeks,
    "comparison_volume_weeks": DEFAULT_CONFIG.comparison_weeks,
    "maximum_non_expanding_volume_ratio": DEFAULT_CONFIG.maximum_non_expanding_volume_ratio,
    "maximum_atr_ratio": DEFAULT_CONFIG.maximum_atr_ratio,
    "maximum_weekly_range_ratio": DEFAULT_CONFIG.maximum_weekly_range_ratio,
    "stage4_context_decline_pct": 20.0,
}


def _compat_completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    weekly = _make_weekly(data)
    if weekly.empty:
        return weekly
    today = today_et()
    week_end = today + timedelta(days=4 - today.weekday())
    if not current_trading_week_is_complete() and weekly.index[-1].date() == week_end:
        weekly = weekly.iloc[:-1]
    else:
        expected = last_trading_day_of_week(weekly.index[-1].date())
        if expected is not None and data.index[-1].date() < expected:
            weekly = weekly.iloc[:-1]
    return weekly


def find_prior_stage1_base(df: pd.DataFrame) -> dict[str, Any]:
    """Return the quantitative Stage 1 result in the application's legacy schema."""
    quantitative = analyze_stage1(df)
    status = quantitative["status"]
    available = status != "INSUFFICIENT_DATA"
    passed = status == "STAGE1_QUALIFIED" if available else None
    status_map = {
        "STAGE1_QUALIFIED": "STAGE1_CONFIRMED",
        "STAGE1_WATCH": "STAGE1_WATCH",
        "STAGE1_NOT_QUALIFIED": "STAGE1_NOT_CONFIRMED",
        "INSUFFICIENT_DATA": "INSUFFICIENT_DATA",
    }
    metrics = dict(quantitative.get("metrics") or {})
    if "net_drift_pct" in metrics:
        metrics.setdefault("absolute_net_drift_pct", metrics["net_drift_pct"])
    if "weeks_near_ma200_or_ma40_pct" in metrics:
        metrics.setdefault(
            "weeks_with_close_within_10pct_of_ma200_pct",
            metrics["weeks_near_ma200_or_ma40_pct"],
        )
    checks = dict(quantitative.get("checks") or {})
    conditions = {
        "sideways_base": checks.get("sideways_price_action_pass"),
        "price_oscillates_around_ma200": checks.get("price_near_flat_ma200_or_ma40_pass"),
        "volume_contracts": checks.get("volume_contraction_diagnostic_pass"),
        "prior_stage4_decline_context": (
            metrics.get("prior_decline_pct_diagnostic_only") is not None
            and metrics["prior_decline_pct_diagnostic_only"] >= STAGE1_PROXY["stage4_context_decline_pct"]
        ) if metrics.get("prior_decline_pct_diagnostic_only") is not None else None,
    }
    try:
        daily = _normalise_daily_ohlcv(df)
        weekly = _make_weekly(daily)
        if DEFAULT_CONFIG.drop_last_week and len(weekly):
            weekly = weekly.iloc[:-1]
        ma200 = daily["Close"].rolling(200, min_periods=200).mean()
        ma40 = weekly["Close"].rolling(40, min_periods=40).mean()
        ma200_value = float(ma200.iloc[-1]) if len(ma200) and pd.notna(ma200.iloc[-1]) else None
        ma40_value = float(ma40.iloc[-1]) if len(ma40) and pd.notna(ma40.iloc[-1]) else None
        weekly_bars = int(len(weekly))
    except (TypeError, ValueError, KeyError):
        ma200_value = ma40_value = None
        weekly_bars = int(metrics.get("completed_weekly_bars", 0))

    return {
        "available": bool(available),
        "passed": passed,
        "status": status_map.get(status, status),
        "stage_name": "NEGLECT_CONSOLIDATION",
        "qualification_role": "stage_classification",
        "qualification_source": "stage1_quantitative_proxy",
        "reason": quantitative.get("reason"),
        "score": quantitative.get("score"),
        "interpretation": quantitative.get("interpretation"),
        "proxy_thresholds": dict(STAGE1_PROXY),
        "moving_averages": {
            "ma200_daily": round(ma200_value, 4) if ma200_value is not None else None,
            "ma40_weekly": round(ma40_value, 4) if ma40_value is not None else None,
        },
        "weekly_bars": weekly_bars,
        "conditions": conditions,
        "metrics": metrics,
        "component_scores": quantitative.get("component_scores") or {},
        "checks": checks,
        "methodology_notes": quantitative.get("methodology_notes") or [],
        "quantitative_result": quantitative,
    }


def analyze_institutional_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """
    Measure observable demand/supply clues described by Minervini.

    This is evidence reporting, not proof of institutional ownership and not
    an independent buy/qualification gate. The book does not prescribe a
    universal numeric threshold or lookback for these observations.
    """
    data = _normalise_daily_ohlcv(df)
    weekly = _compat_completed_weekly(data)
    daily = data.copy()

    if len(weekly) < 2:
        return {
            "status": "INSUFFICIENT_DATA",
            "qualification_role": "diagnostic_only",
            "weeks_analyzed": int(len(weekly)),
            "up_weeks": 0,
            "down_weeks": 0,
            "average_up_week_volume": None,
            "average_down_week_volume": None,
            "daily_evidence": {"status": "INSUFFICIENT_DATA"},
            "reason": "At least two completed weekly bars are required.",
        }

    # Weekly demand/supply comparison.
    previous_week_close = weekly["Close"].shift(1)
    up_week = weekly["Close"] > previous_week_close
    down_week = weekly["Close"] < previous_week_close
    up_week_volume = weekly.loc[up_week, "Volume"]
    down_week_volume = weekly.loc[down_week, "Volume"]
    average_up_week_volume = (
        float(up_week_volume.mean()) if not up_week_volume.empty else None
    )
    average_down_week_volume = (
        float(down_week_volume.mean()) if not down_week_volume.empty else None
    )
    average_week_volume = float(weekly["Volume"].iloc[1:].mean())
    high_volume_week = weekly["Volume"] > average_week_volume
    up_week_volume_total = float(up_week_volume.sum())
    down_week_volume_total = float(down_week_volume.sum())
    directional_week_volume = up_week_volume_total + down_week_volume_total

    weekly_volume_ratio = (
        average_up_week_volume / average_down_week_volume
        if average_up_week_volume is not None
        and average_down_week_volume not in (None, 0.0)
        else None
    )
    weekly_status = (
        "UP_WEEKS_AVERAGE_VOLUME_HIGHER"
        if average_up_week_volume is not None
        and average_down_week_volume is not None
        and average_up_week_volume > average_down_week_volume
        else "DOWN_WEEKS_AVERAGE_VOLUME_HIGHER"
        if average_up_week_volume is not None
        and average_down_week_volume is not None
        and average_up_week_volume < average_down_week_volume
        else "INCOMPLETE_COMPARISON"
    )

    weekly_return_pct = (weekly["Close"] / previous_week_close - 1.0) * 100.0
    weekly_range = (weekly["High"] - weekly["Low"]).replace(0, np.nan)
    weekly_close_location = (weekly["Close"] - weekly["Low"]) / weekly_range * 100.0

    # Daily demand/supply comparison. The 50-session prior-volume reference is
    # an explicitly disclosed implementation proxy, not a book-mandated rule.
    previous_close = daily["Close"].shift(1)
    up_day = daily["Close"] > previous_close
    down_day = daily["Close"] < previous_close
    up_day_volume = daily.loc[up_day, "Volume"]
    down_day_volume = daily.loc[down_day, "Volume"]
    average_up_day_volume = (
        float(up_day_volume.mean()) if not up_day_volume.empty else None
    )
    average_down_day_volume = (
        float(down_day_volume.mean()) if not down_day_volume.empty else None
    )
    daily_volume_ratio = (
        average_up_day_volume / average_down_day_volume
        if average_up_day_volume is not None
        and average_down_day_volume not in (None, 0.0)
        else None
    )

    prior_50_session_average = daily["Volume"].shift(1).rolling(
        50, min_periods=20
    ).mean()
    above_average_volume = daily["Volume"] > prior_50_session_average
    high_volume_up_days = up_day & above_average_volume
    high_volume_down_days = down_day & above_average_volume

    daily_return_pct = (daily["Close"] / previous_close - 1.0) * 100.0
    daily_range = (daily["High"] - daily["Low"]).replace(0, np.nan)
    daily_close_location = (daily["Close"] - daily["Low"]) / daily_range * 100.0

    valid_volume_reference = prior_50_session_average.notna() & (
        prior_50_session_average > 0
    )
    volume_multiple = (
        daily["Volume"] / prior_50_session_average
    ).where(valid_volume_reference)
    up_volume_multiples = volume_multiple.where(up_day)
    largest_up_volume_multiple = (
        float(up_volume_multiples.max())
        if up_volume_multiples.notna().any()
        else None
    )
    largest_up_day_return_on_above_average_volume = (
        float(daily_return_pct.loc[high_volume_up_days].max())
        if high_volume_up_days.any()
        else None
    )

    # A demand day is considered followed by heavier supply if one of the
    # next five sessions closes down on greater volume than that demand day.
    # Five sessions is a monitoring window chosen by the implementation,
    # not a numeric rule stated by Minervini.
    demand_day_positions = np.flatnonzero(high_volume_up_days.to_numpy())
    heavier_supply_follow_through = 0
    for position in demand_day_positions:
        demand_volume = float(daily["Volume"].iloc[position])
        future = daily.iloc[position + 1: position + 6]
        future_previous_close = daily["Close"].shift(1).iloc[position + 1: position + 6]
        future_down = future["Close"] < future_previous_close
        if bool((future_down & (future["Volume"] > demand_volume)).any()):
            heavier_supply_follow_through += 1

    # Report whether up days are more frequent, without turning it into a
    # hard gate; Minervini describes this as supporting evidence.
    directional_days = int(up_day.sum() + down_day.sum())
    directional_weeks = int(up_week.sum() + down_week.sum())
    daily_up_share = (
        float(up_day.sum() / directional_days * 100.0)
        if directional_days else None
    )
    weekly_up_share = (
        float(up_week.sum() / directional_weeks * 100.0)
        if directional_weeks else None
    )

    return {
        "status": weekly_status,
        "qualification_role": "diagnostic_only",
        "institutional_buying_confirmed": False,
        "weeks_analyzed": int(len(weekly) - 1),
        "up_weeks": int(up_week.sum()),
        "down_weeks": int(down_week.sum()),
        "average_up_week_volume": (
            round(average_up_week_volume, 2)
            if average_up_week_volume is not None else None
        ),
        "average_down_week_volume": (
            round(average_down_week_volume, 2)
            if average_down_week_volume is not None else None
        ),
        "up_to_down_average_volume_ratio": (
            round(weekly_volume_ratio, 3)
            if weekly_volume_ratio is not None else None
        ),
        "up_week_share_of_directional_volume_pct": (
            round(up_week_volume_total / directional_week_volume * 100.0, 2)
            if directional_week_volume > 0 else None
        ),
        "up_week_share_pct": (
            round(weekly_up_share, 2) if weekly_up_share is not None else None
        ),
        "average_weekly_volume_reference": round(average_week_volume, 2),
        "up_weeks_on_above_average_volume": int((up_week & high_volume_week).sum()),
        "down_weeks_on_above_average_volume": int((down_week & high_volume_week).sum()),
        "average_up_week_return_pct": (
            round(float(weekly_return_pct.loc[up_week].mean()), 3)
            if up_week.any() else None
        ),
        "average_down_week_return_pct": (
            round(float(weekly_return_pct.loc[down_week].mean()), 3)
            if down_week.any() else None
        ),
        "average_up_week_close_location_pct": (
            round(float(weekly_close_location.loc[up_week].mean()), 2)
            if up_week.any() else None
        ),
        "average_down_week_close_location_pct": (
            round(float(weekly_close_location.loc[down_week].mean()), 2)
            if down_week.any() else None
        ),
        "daily_evidence": {
            "status": (
                "UP_DAY_AVERAGE_VOLUME_HIGHER"
                if average_up_day_volume is not None
                and average_down_day_volume is not None
                and average_up_day_volume > average_down_day_volume
                else "DOWN_DAY_AVERAGE_VOLUME_HIGHER"
                if average_up_day_volume is not None
                and average_down_day_volume is not None
                and average_up_day_volume < average_down_day_volume
                else "INCOMPLETE_COMPARISON"
            ),
            "sessions_analyzed": int(max(len(daily) - 1, 0)),
            "up_days": int(up_day.sum()),
            "down_days": int(down_day.sum()),
            "up_day_share_pct": (
                round(daily_up_share, 2) if daily_up_share is not None else None
            ),
            "average_up_day_volume": (
                round(average_up_day_volume, 2)
                if average_up_day_volume is not None else None
            ),
            "average_down_day_volume": (
                round(average_down_day_volume, 2)
                if average_down_day_volume is not None else None
            ),
            "up_to_down_average_volume_ratio": (
                round(daily_volume_ratio, 3)
                if daily_volume_ratio is not None else None
            ),
            "up_days_on_above_prior_50_session_volume": int(high_volume_up_days.sum()),
            "down_days_on_above_prior_50_session_volume": int(high_volume_down_days.sum()),
            "largest_up_day_volume_multiple_of_prior_50_session_average": (
                round(largest_up_volume_multiple, 3)
                if largest_up_volume_multiple is not None else None
            ),
            "largest_up_day_return_on_above_average_volume_pct": (
                round(largest_up_day_return_on_above_average_volume, 3)
                if largest_up_day_return_on_above_average_volume is not None else None
            ),
            "demand_days_followed_by_heavier_down_volume_within_5_sessions": int(
                heavier_supply_follow_through
            ),
            "average_up_day_close_location_pct": (
                round(float(daily_close_location.loc[up_day].mean()), 2)
                if up_day.any() else None
            ),
            "average_down_day_close_location_pct": (
                round(float(daily_close_location.loc[down_day].mean()), 2)
                if down_day.any() else None
            ),
            "volume_reference": "PRIOR_50_COMPLETED_DAILY_SESSIONS",
        },
        "methodology_notes": [
            "Price spikes on unusually high volume, especially off correction lows and on the right side of a base, are evidence consistent with institutional demand.",
            "More frequent/larger up days and weeks on higher volume, contrasted with lower-volume pullbacks, are constructive demand/supply evidence.",
            "A demand day followed by heavier-volume down days is reported as a warning sign.",
            "The prior-50-session daily volume reference and five-session follow-through window are implementation choices, not numeric rules prescribed by the book.",
            "This diagnostic cannot identify who traded, prove institutional ownership, or confirm a buy signal.",
        ],
        "volume_reference_scope": "ALL_AVAILABLE_COMPLETED_WEEKS_EXCLUDING_FIRST_COMPARISON_BAR",
        "reason": (
            "Observable daily and weekly price/volume evidence only; "
            "institutional participation is inferred, not directly observed."
        ),
    }


def evaluate_stage1_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """Compatibility wrapper retained for the scanner's Stage 1 interface."""
    return find_prior_stage1_base(df)


__all__ = [
    "Stage1Config", "DEFAULT_CONFIG", "STAGE1_PROXY", "analyze_stage1",
    "find_prior_stage1_base", "analyze_institutional_accumulation",
    "evaluate_stage1_accumulation",
]
