import numpy as np
import pandas as pd
import pytest

import minervini_v2.analysis.stage2 as stage2_module
from minervini_v2.analysis.stage2 import (
    DEFAULT_CONFIG,
    Stage2Config,
    analyze_stage2,
    check_stage2,
)


def _frame(rows=300, trend=0.2):
    idx = pd.bdate_range("2024-01-02", periods=rows)
    close = pd.Series([80.0 + i * trend for i in range(rows)], index=idx)
    return pd.DataFrame({
        "open": close * 0.995,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": 1_000_000.0,
    }, index=idx)


def test_stage2_is_exactly_seven_mandatory_stage2_conditions():
    result = analyze_stage2(_frame())
    assert result["total_criteria"] == 7
    assert len(result["criteria"]) == 7
    assert result["score"] == sum(value is True for value in result["criteria"].values())
    assert result["passed"] is (result["score"] == 7)
    assert result["passed"] is True
    assert result["status"] == "STAGE2_CONFIRMED"
    assert result["core_conditions_count"] == 7
    forbidden = {"rs", "rs_rating", "relative_strength", "benchmark", "benchmark_data"}
    assert forbidden.isdisjoint(result)
    assert forbidden.isdisjoint(result["criteria"])
    assert forbidden.isdisjoint(result["metrics"])
    assert forbidden.isdisjoint(result["config"])


def test_stage2_fails_when_only_six_of_seven_conditions_pass(monkeypatch):
    monkeypatch.setattr(stage2_module, "_safe_pct_change", lambda *_args: 0.0)
    result = analyze_stage2(_frame())
    assert result["score"] == 6
    assert result["criteria"]["3_ma200_trending_up"] is False
    assert result["passed"] is False
    assert result["status"] == "STAGE2_NOT_CONFIRMED"


def test_flat_or_falling_ma200_fails_the_strict_slope_condition():
    flat = analyze_stage2(_frame(trend=0.0))
    assert flat["criteria"]["3_ma200_trending_up"] is False
    falling = _frame(trend=-0.05)
    result = analyze_stage2(falling)
    assert result["criteria"]["3_ma200_trending_up"] is False


def test_weekly_and_volume_evidence_never_change_the_seven_rule_gate():
    frame = _frame()
    enabled = analyze_stage2(frame)
    disabled = analyze_stage2(frame, Stage2Config(weekly_structure_enabled=False))
    assert enabled["passed"] is disabled["passed"]
    assert enabled["criteria"] == disabled["criteria"]
    assert disabled["score_details"]["weekly_structure"]["available"] is False


def test_missing_optional_volume_evidence_is_not_a_failed_core_condition():
    frame = _frame()
    frame["volume"] = 0.0
    result = analyze_stage2(frame)
    assert result["passed"] is True
    assert result["score_details"]["volume_evidence"]["available"] is False
    assert result["component_scores"]["volume_evidence"] is None
    assert result["normalized_over_available_components"] is True


def test_weekly_structure_is_supporting_evidence_not_a_gate():
    frame = _frame()
    config = Stage2Config(weekly_structure_enabled=True)
    result = analyze_stage2(frame, config)
    assert result["passed"] is True
    assert result["score_details"]["weekly_structure"]["available"] is True
    assert "not a confirmed swing-pivot sequence" in result["score_details"]["weekly_structure"]["reason"]


def test_stage2_insufficient_history_is_not_passed():
    result = analyze_stage2(_frame(rows=251))
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["passed"] is False
    assert result["score"] is None


def test_stage2_live_price_rechecks_price_conditions_without_changing_mas():
    frame = _frame()
    completed = analyze_stage2(frame)
    live_price = completed["metrics"]["ma50"] - 1.0
    live = analyze_stage2(
        frame, current_price=live_price,
        current_high=completed["metrics"]["ma50"],
        current_low=live_price,
    )
    assert live["metrics"]["ma50"] == completed["metrics"]["ma50"]
    assert live["criteria"]["5_price_above_ma50"] is False
    assert live["passed"] is False


def test_live_52_week_range_counts_current_session_once_and_uses_price_defaults():
    frame = _frame()
    oldest_in_live_window = len(frame) - DEFAULT_CONFIG.lookback_52w_days
    frame.iloc[oldest_in_live_window, frame.columns.get_loc("high")] = 1000.0
    frame.iloc[oldest_in_live_window, frame.columns.get_loc("low")] = 10.0

    historical = analyze_stage2(frame)
    live = analyze_stage2(frame, current_price=float(frame["close"].iloc[-1]))

    assert historical["metrics"]["high_52w"] == 1000.0
    assert historical["metrics"]["low_52w"] == 10.0
    assert live["metrics"]["high_52w"] < 1000.0
    assert live["metrics"]["low_52w"] > 10.0


def test_ohlc_validation_tolerance_is_separate_from_price_tolerance():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("high")] -= 1e-10
    config = Stage2Config(ohlc_validation_tolerance=1e-8, price_tolerance=1e-9)
    assert analyze_stage2(frame, config)["total_criteria"] == 7


def test_duplicate_normalized_columns_are_rejected():
    frame = _frame()
    frame["Close"] = frame["close"]
    with pytest.raises(ValueError, match="Duplicate normalized column"):
        analyze_stage2(frame)


@pytest.mark.parametrize("field,value", [
    ("minimum_ma200_slope_pct", np.nan),
    ("price_tolerance", np.inf),
    ("ohlc_validation_tolerance", -1.0),
    ("core_weight", np.inf),
])
def test_invalid_configuration_is_rejected(field, value):
    config = Stage2Config(**{field: value})
    with pytest.raises(ValueError):
        analyze_stage2(_frame(), config)


def test_check_stage2_returns_the_single_stage2_engine_result():
    frame = _frame()
    result = check_stage2(frame)
    assert result["passed"] is True
    assert result["criteria"] == analyze_stage2(frame)["criteria"]


def test_default_configuration_keeps_ma200_slope_strictly_positive():
    assert DEFAULT_CONFIG.minimum_ma200_slope_pct == 0.0


def test_live_stage2_uses_251_prior_bars_plus_current_session_for_252_day_window():
    frame = _frame(rows=251)
    live = analyze_stage2(
        frame,
        current_price=float(frame["close"].iloc[-1]),
        current_high=float(frame["high"].iloc[-1]),
        current_low=float(frame["low"].iloc[-1]),
    )
    historical = analyze_stage2(frame)

    assert live["status"] == "STAGE2_CONFIRMED"
    assert live["metrics"]["daily_bars"] == 251
    assert historical["status"] == "INSUFFICIENT_DATA"
