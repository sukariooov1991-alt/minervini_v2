from datetime import date
import pandas as pd
import minervini_v2.analysis.stage2 as stage2_module
from minervini_v2.analysis.stage2 import check_stage2
from minervini_v2.analysis.stage1 import analyze_institutional_accumulation


def _frame():
    idx=pd.date_range("2024-01-02",periods=300,freq="B")
    close=pd.Series([80.0+i*0.2 for i in range(len(idx))],index=idx)
    return pd.DataFrame({"open":close*.995,"high":close*1.01,"low":close*.99,
                         "close":close,"volume":1_000_000.0},index=idx)


def test_stage2_is_transition_diagnostic_not_a_second_gate(monkeypatch):
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:True)
    r=check_stage2(_frame(),{"available":True})
    assert r["passed"] is None
    assert r["qualification_role"]=="diagnostic_only"
    assert r["qualification_source"]=="trend_template_7_of_7"
    assert "higher_highs" in r["conditions"] and "higher_lows" in r["conditions"]
    assert "up_week_volume_stronger_than_down_week_volume" in r["conditions"]


def test_stage2_counts_up_and_down_weeks_above_the_available_average(monkeypatch):
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:True)
    idx=pd.date_range("2024-01-05",periods=8,freq="W-FRI")
    close=[100.0,110.0,105.0,115.0,110.0,120.0,115.0,125.0]
    frame=pd.DataFrame({
        "open":close,
        "high":[value+1 for value in close],
        "low":[value-1 for value in close],
        "close":close,
        "volume":[100.0,200.0,100.0,200.0,100.0,200.0,100.0,200.0],
    },index=idx)
    r=check_stage2(frame)
    evidence=r["transition_evidence"]
    assert r["passed"] is None
    assert r["conditions"]["more_up_weeks_on_above_average_volume"] is True
    assert evidence["up_weeks_on_above_average_volume"] == 4
    assert evidence["down_weeks_on_above_average_volume"] == 0
    assert evidence["volume_reference_scope"] == "ALL_AVAILABLE_COMPLETED_WEEKS"
    assert "not a source-mandated fixed window" in r["volume_note"]


def test_stage2_reports_the_length_of_the_latest_higher_high_higher_low_sequence(monkeypatch):
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:True)
    r=check_stage2(_frame())
    evidence=r["transition_evidence"]
    assert evidence["consecutive_higher_high_and_low_weeks"] == r["weekly_bars"] - 1


def test_stage2_excludes_incomplete_current_week(monkeypatch):
    monkeypatch.setattr(stage2_module,"today_et",lambda:date(2025,1,8))
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:False)
    idx=pd.date_range("2024-02-01","2025-01-08",freq="B")
    close=pd.Series(range(100,100+len(idx)),index=idx,dtype=float)
    frame=pd.DataFrame({"open":close,"high":close+1,"low":close-1,
                        "close":close,"volume":1_000_000.0},index=idx)
    r=check_stage2(frame)
    assert r["weekly_bars"]==len(close.resample("W-FRI").last().dropna())-1


def test_stage2_uses_completed_weekly_history_for_live_context(monkeypatch):
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:True)
    idx=pd.date_range("2022-01-07",periods=80,freq="W-FRI")
    close=[100.0+i*.5 for i in range(len(idx))]
    hist=pd.DataFrame({"open":close,"high":[x+1 for x in close],
                       "low":[x-1 for x in close],"close":close,
                       "volume":[1_000_000.0]*len(idx)},index=idx)
    live=hist.copy()
    live.iloc[-1,live.columns.get_loc("close")]=500.0
    r=check_stage2(live,weekly_history_df=hist)
    assert r["weekly_bars"]==len(hist)
    assert r["passed"] is None


def test_institutional_accumulation_reports_multiple_weekly_demand_supply_clues(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    idx = pd.date_range("2024-01-05", periods=8, freq="W-FRI")
    close = [100.0, 110.0, 105.0, 116.0, 110.0, 122.0, 115.0, 128.0]
    frame = pd.DataFrame({
        "open": [value * 0.99 for value in close],
        "high": [value * 1.02 for value in close],
        "low": [value * 0.98 for value in close],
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
