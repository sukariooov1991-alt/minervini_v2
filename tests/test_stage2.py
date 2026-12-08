from datetime import date

import pandas as pd

import minervini_v2.analysis.stage2 as stage2_module
from minervini_v2.analysis.stage2 import check_stage2


def _daily_frame(end_price: float) -> pd.DataFrame:
    close = pd.Series(
        [80.0 + (end_price - 80.0) * i / 298 for i in range(299)],
        index=pd.date_range("2024-01-02", periods=299, freq="B"),
    )
    volume = pd.Series(1_000_000.0, index=close.index)
    volume.iloc[-5:] = 2_200_000.0
    return pd.DataFrame({"close": close, "volume": volume})


def test_stage2_confirms_30_week_average_base_breakout_and_weekly_volume():
    frame = _daily_frame(160.0)
    result = check_stage2(
        frame,
        {"passed": True, "resistance_ceiling": 120.0},
    )

    assert result["passed"] is True
    assert result["conditions"] == {
        "price_above_30_week_ma": True,
        "30_week_ma_flat_or_rising": True,
        "price_above_stage1_base_resistance": True,
        "completed_weekly_breakout": True,
        "breakout_volume_expanding": True,
    }


def test_stage2_does_not_pass_without_breaking_base_resistance():
    frame = _daily_frame(125.0)
    result = check_stage2(
        frame,
        {"passed": True, "resistance_ceiling": 130.0},
    )

    assert result["passed"] is False
    assert result["conditions"]["price_above_30_week_ma"] is True
    assert result["conditions"]["30_week_ma_flat_or_rising"] is True
    assert result["conditions"]["price_above_stage1_base_resistance"] is False


def test_stage2_requires_a_confirmed_stage1_base():
    result = check_stage2(
        _daily_frame(160.0),
        {"passed": False, "resistance_ceiling": 120.0},
    )

    assert result["passed"] is False
    assert result["status"] == "STAGE1_BASE_UNAVAILABLE"


def test_stage2_excludes_the_incomplete_current_week_from_30_week_average(monkeypatch):
    # Wednesday in the final week: that week's weekly close must not enter MA30.
    monkeypatch.setattr(stage2_module, "today_et", lambda: date(2025, 1, 8))
    index = pd.date_range("2024-02-01", "2025-01-08", freq="B")
    close = pd.Series(range(100, 100 + len(index)), index=index, dtype=float)
    frame = pd.DataFrame({"close": close, "volume": 1_000_000.0}, index=index)
    result = check_stage2(frame, {"passed": True, "resistance_ceiling": 100.0})
    expected_weeks = int(close.resample("W-FRI").last().dropna().shape[0]) - 1
    assert result["weekly_bars"] == expected_weeks
    assert result["moving_averages"]["ma30_week"] < float(close.iloc[-1])

def test_live_price_does_not_replace_completed_weekly_close_in_stage2_ma(monkeypatch):
    monkeypatch.setattr(stage2_module, "current_trading_week_is_complete", lambda: True)
    dates = pd.date_range("2022-01-07", periods=220, freq="W-FRI")
    history = pd.DataFrame(
        {
            "close": [100.0 + i * 0.5 for i in range(len(dates))],
            "volume": [1_000_000.0] * len(dates),
        },
        index=dates,
    )
    live_frame = history.copy()
    live_frame.iloc[-1, live_frame.columns.get_loc("close")] = 500.0
    base = {"passed": True, "resistance_ceiling": 100.0}

    completed = check_stage2(history, base)
    live = check_stage2(live_frame, base, weekly_history_df=history)

    assert live["price"] == 500.0
    assert live["moving_averages"]["ma30_week"] == completed["moving_averages"]["ma30_week"]
    assert live["moving_averages"]["ma30_week_four_weeks_ago"] == completed["moving_averages"]["ma30_week_four_weeks_ago"]




def test_stage2_accepts_weinstein_multiweek_volume_build_up():
    frame = _daily_frame(160.0)
    weekly_dates = pd.date_range("2022-01-07", periods=40, freq="W-FRI")
    close = [100.0 + i * 1.5 for i in range(len(weekly_dates))]
    volume = [1_000_000.0] * len(weekly_dates)
    volume[-5:-1] = [2_100_000.0] * 4
    volume[-1] = 2_300_000.0
    weekly_history = pd.DataFrame(
        {"close": close, "volume": volume},
        index=weekly_dates,
    )
    result = check_stage2(
        frame,
        {"passed": True, "resistance_ceiling": 120.0},
        weekly_history_df=weekly_history,
    )
    assert result["conditions"]["completed_weekly_breakout"] is True
    assert result["breakout_volume"]["one_week_volume_spike"] is False
    assert result["breakout_volume"]["multiweek_volume_build_up"] is True
    assert result["conditions"]["breakout_volume_expanding"] is True
