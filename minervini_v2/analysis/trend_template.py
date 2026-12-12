"""Backward-compatible Trend Template API backed by the Stage 2 engine.

The Stage 2 quantitative module is the single source of truth. This adapter
preserves the names and result fields consumed by existing application code.
"""
from __future__ import annotations

from typing import Any
import pandas as pd

from .stage2 import DEFAULT_CONFIG, Stage2Config, analyze_stage2


def check_trend_template(
    df: pd.DataFrame,
    *,
    current_price: float | None = None,
    current_high: float | None = None,
    current_low: float | None = None,
    config: Stage2Config = DEFAULT_CONFIG,
) -> dict[str, Any]:
    result = analyze_stage2(
        df,
        config,
        current_price=current_price,
        current_high=current_high,
        current_low=current_low,
    )
    metrics = result.get("metrics") or {}
    score = result.get("score")
    return {
        **result,
        "total_criteria": 7,
        "score_text": result.get("score_text"),
        "criteria": result.get("criteria") or {},
        "price": metrics.get("price"),
        "moving_averages": {
            "ma50": metrics.get("ma50"),
            "ma150": metrics.get("ma150"),
            "ma200": metrics.get("ma200"),
            "ma200_slope_start": metrics.get("ma200_slope_start"),
            "ma200_slope_end": metrics.get("ma200_slope_end"),
            "ma200_slope_lookback_sessions": metrics.get("ma200_slope_lookback_sessions"),
        },
        "52_week": {
            "high": metrics.get("high_52w"),
            "low": metrics.get("low_52w"),
            "percent_above_low": metrics.get("percent_above_52w_low"),
            "percent_below_high": metrics.get("percent_below_52w_high"),
        },
        "candles_used": metrics.get("daily_bars"),
        "legacy_score_count": score,
    }


def is_trend_template_passed(df: pd.DataFrame) -> bool:
    return bool(check_trend_template(df).get("passed"))


__all__ = ["check_trend_template", "is_trend_template_passed"]
