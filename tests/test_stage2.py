from datetime import date
import pandas as pd
import minervini_v2.analysis.stage2 as stage2_module
from minervini_v2.analysis.stage2 import check_stage2


def _frame():
    idx=pd.date_range("2024-01-02",periods=300,freq="B")
    close=pd.Series([80.0+i*0.2 for i in range(len(idx))],index=idx)
    return pd.DataFrame({"open":close*.995,"high":close*1.01,"low":close*.99,
                         "close":close,"volume":1_000_000.0},index=idx)


def test_stage2_is_transition_diagnostic_not_a_second_gate(monkeypatch):
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:True)
    r=check_stage2(_frame(),{"passed":False,"resistance_ceiling":99999})
    assert r["passed"] is None
    assert r["qualification_role"]=="diagnostic_only"
    assert r["qualification_source"]=="trend_template_7_of_7"
    assert "higher_highs" in r["conditions"] and "higher_lows" in r["conditions"]
    assert "up_week_volume_stronger_than_down_week_volume" in r["conditions"]


def test_stage2_does_not_invent_a_high_volume_threshold(monkeypatch):
    monkeypatch.setattr(stage2_module,"current_trading_week_is_complete",lambda:True)
    r=check_stage2(_frame())
    assert r["passed"] is None
    assert r["transition_evidence"]["high_volume_week_count_comparison"].startswith("NOT_CALCULATED")
    assert "No numeric high-volume cutoff" in r["volume_note"]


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
