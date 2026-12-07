import pandas as pd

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
