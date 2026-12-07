from datetime import date

import pandas as pd

import minervini_v2.analysis.stage2 as stage2_module
from minervini_v2.analysis.stage2 import check_stage2


def _daily_frame(end_price: float) -> pd.DataFrame:
    close = pd.Series(
        [80.0 + (end_price - 80.0) * i / 299 for i in range(300)],
        index=pd.date_range("2024-01-02", periods=300, freq="B"),
    )
    return pd.DataFrame({"close": close})


def test_stage2_confirms_rising_30_week_average_and_base_breakout():
    frame = _daily_frame(160.0)
    result = check_stage2(
        frame,
        {"passed": True, "resistance_ceiling": 120.0},
    )

    assert result["passed"] is True
    assert result["conditions"] == {
        "price_above_30_week_ma": True,
        "30_week_ma_rising": True,
        "price_above_stage1_base_resistance": True,
    }


def test_stage2_does_not_pass_without_breaking_base_resistance():
    frame = _daily_frame(125.0)
    result = check_stage2(
        frame,
        {"passed": True, "resistance_ceiling": 130.0},
    )

    assert result["passed"] is False
    assert result["conditions"]["price_above_30_week_ma"] is True
    assert result["conditions"]["30_week_ma_rising"] is True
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
    frame = pd.DataFrame({"close": close})
    result = check_stage2(frame, {"passed": True, "resistance_ceiling": 100.0})
    expected_weeks = int(close.resample("W-FRI").last().dropna().shape[0]) - 1
    assert result["weekly_bars"] == expected_weeks
    assert result["moving_averages"]["ma30_week"] < float(close.iloc[-1])
