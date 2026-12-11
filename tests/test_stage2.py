from datetime import date
import pandas as pd
import minervini_v2.analysis.stage2 as stage2_module
from minervini_v2.analysis.stage2 import check_stage2
from minervini_v2.analysis.stage1 import analyze_institutional_accumulation


def _frame():
    idx = pd.date_range("2024-01-02", periods=300, freq="B")
    close = pd.Series([80.0 + i * 0.2 for i in range(len(idx))], index=idx)
    return pd.DataFrame({
        "open": close * .995, "high": close * 1.01, "low": close * .99,
        "close": close, "volume": 1_000_000.0,
    }, index=idx)


def _alternating_weekly_frame():
    idx = pd.date_range("2024-01-02", periods=300, freq="B")
    week_number = pd.Series(range(len(idx)), index=idx) // 5
    close = pd.Series(
        [80.0 + float(w) * 0.8 + (2.5 if int(w) % 2 else -2.5) for w in week_number],
        index=idx,
    )
    return pd.DataFrame({
        "open": close * .995, "high": close * 1.01, "low": close * .99,
        "close": close, "volume": 1_000_000.0,
    }, index=idx)


def test_stage2_returns_independent_pass_fail_and_four_transition_criteria(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    result = check_stage2(_frame(), {"available": True, "passed": False})
    assert result["passed"] is False
    assert result["qualification_role"] == "independent_stage_classification"
    assert set(result["transition_criteria"]) == {
        "price_above_ma150_and_ma200", "ma150_above_ma200",
        "ma200_rising", "higher_highs_and_higher_lows",
    }
    assert result["conditions"]["stage2_clear_uptrend_higher_highs_lows"] is True
    assert result["stage1_context_available"] is True


def test_stage2_insufficient_daily_or_weekly_history_is_not_passed(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    short = _frame().iloc[-100:]
    result = check_stage2(short)
    assert result["passed"] is None
    assert result["status"] == "INSUFFICIENT_DATA"


def test_stage2_volume_characteristics_compare_advancing_and_declining_weeks(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    frame = _alternating_weekly_frame()
    # Give advancing weeks materially more volume than declining weeks.
    weekly_direction = frame["close"].resample("W-FRI").last().diff()
    for week_end, change in weekly_direction.dropna().items():
        mask = (frame.index > week_end - pd.Timedelta(days=7)) & (frame.index <= week_end)
        frame.loc[mask, "volume"] = 2_000_000.0 if change > 0 else 500_000.0
    result = check_stage2(frame)
    assert result["metrics"]["average_up_week_volume"] > result["metrics"]["average_down_week_volume"]
    assert result["conditions"]["stage2_up_week_volume_exceeds_down_week_volume"] is True
    assert result["conditions"]["stage2_more_high_volume_up_weeks_than_down_weeks"] is True
    assert result["passed"] is True


def test_stage2_counts_high_volume_advancing_and_declining_weeks(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    frame = _alternating_weekly_frame()
    weekly_close = frame["close"].resample("W-FRI").last()
    for i, week_end in enumerate(weekly_close.index[1:], start=1):
        mask = (frame.index > week_end - pd.Timedelta(days=7)) & (frame.index <= week_end)
        frame.loc[mask, "volume"] = 3_000_000.0 if i % 2 else 500_000.0
    result = check_stage2(frame)
    evidence = result["metrics"]
    assert evidence["up_weeks_on_above_average_volume"] >= 0
    assert evidence["down_weeks_on_above_average_volume"] >= 0
    assert "stage2_more_high_volume_up_weeks_than_down_weeks" in result["conditions"]


def test_stage2_excludes_incomplete_current_week(monkeypatch):
    monkeypatch.setattr(stage2_module, "today_et", lambda: date(2025, 1, 8))
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: False)
    idx = pd.date_range("2024-02-01", "2025-01-08", freq="B")
    close = pd.Series(range(100, 100 + len(idx)), index=idx, dtype=float)
    frame = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 1_000_000.0,
    }, index=idx)
    result = check_stage2(frame)
    assert result["weekly_bars"] == len(close.resample("W-FRI").last().dropna()) - 1


def test_stage2_uses_completed_weekly_history_for_live_context(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    idx = pd.date_range("2022-01-07", periods=80, freq="W-FRI")
    close = [100.0 + i * .5 for i in range(len(idx))]
    history = pd.DataFrame({
        "open": close, "high": [x + 1 for x in close],
        "low": [x - 1 for x in close], "close": close,
        "volume": [1_000_000.0] * len(idx),
    }, index=idx)
    result = check_stage2(_frame(), weekly_history_df=history)
    assert result["weekly_bars"] == len(history)
    assert result["passed"] is False


def test_institutional_accumulation_reports_weekly_demand_supply_clues(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    idx = pd.date_range("2024-01-05", periods=8, freq="W-FRI")
    close = [100.0, 110.0, 105.0, 116.0, 110.0, 122.0, 115.0, 128.0]
    frame = pd.DataFrame({
        "open": [value * .99 for value in close],
        "high": [value * 1.02 for value in close],
        "low": [value * .98 for value in close],
        "close": close,
        "volume": [100.0, 220.0, 80.0, 240.0, 75.0, 250.0, 70.0, 260.0],
    }, index=idx)
    result = analyze_institutional_accumulation(frame)
    assert result["qualification_role"] == "diagnostic_only"
    assert result["up_weeks"] == 4
    assert result["down_weeks"] == 3
    assert result["up_to_down_average_volume_ratio"] > 1
    assert result["up_weeks_on_above_average_volume"] > result["down_weeks_on_above_average_volume"]
    assert result["average_up_week_return_pct"] is not None
    assert result["average_up_week_close_location_pct"] is not None
