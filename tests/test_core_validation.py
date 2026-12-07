from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from minervini_v2.analysis.stage1 import find_prior_stage1_base
from minervini_v2.analysis.trend_template import check_trend_template
from minervini_v2.analysis.trade_plan import generate_trade_plan
from minervini_v2.data.market_time import (
    early_closes_for_year,
    holidays_for_year,
    is_early_close,
    is_holiday,
    is_market_open,
    next_trading_day,
    previous_trading_day,
    regular_close_time,
    session_for_time,
)


def _ohlcv(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": close.to_numpy(),
            "high": (close * 1.01).to_numpy(),
            "low": (close * 0.99).to_numpy(),
            "close": close.to_numpy(),
            "volume": 1_000_000.0,
        },
        index=pd.date_range("2024-01-01", periods=len(close), freq="B"),
    )


def test_nyse_independence_day_observance_and_early_close_2021():
    # NYSE observed Independence Day on Monday 2021-07-05; Friday 2021-07-02
    # was a normal session, not an NYSE early close.
    assert is_holiday(date(2021, 7, 5))
    assert not is_early_close(date(2021, 7, 2))
    assert regular_close_time(date(2021, 7, 2)).hour == 16


def test_nyse_july_3_early_close_when_independence_day_is_tuesday():
    assert is_early_close(date(2023, 7, 3))
    assert regular_close_time(date(2023, 7, 3)).hour == 13


def test_thanksgiving_friday_early_close():
    thanksgiving_friday = date(2024, 11, 29)
    assert is_early_close(thanksgiving_friday)
    assert regular_close_time(thanksgiving_friday).hour == 13


def test_market_session_respects_early_close():
    et = ZoneInfo("America/New_York")
    assert session_for_time(datetime(2023, 7, 3, 12, 59, tzinfo=et)) == "REGULAR"
    assert session_for_time(datetime(2023, 7, 3, 13, 0, tzinfo=et)) == "AFTER_HOURS"
    assert not is_market_open(datetime(2023, 7, 3, 13, 0, tzinfo=et))


def test_market_session_closed_on_exchange_holiday():
    et = ZoneInfo("America/New_York")
    assert session_for_time(datetime(2021, 7, 5, 10, 0, tzinfo=et)) == "CLOSED"


def test_trading_day_navigation_skips_weekends_and_holidays():
    assert next_trading_day(date(2021, 7, 2)) == date(2021, 7, 6)
    assert previous_trading_day(date(2021, 7, 6)) == date(2021, 7, 2)


def test_trend_template_requires_252_bars():
    close = pd.Series(range(100, 351), dtype=float)
    result = check_trend_template(_ohlcv(close).iloc[:-1])
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["total_criteria"] == 7


def test_trend_template_returns_seven_independent_criteria():
    close = pd.Series([100.0 + i * 0.5 for i in range(300)])
    result = check_trend_template(_ohlcv(close))
    assert result["total_criteria"] == 7
    assert len(result["criteria"]) == 7
    assert result["score"] == sum(result["criteria"].values())
    assert result["passed"] is (result["score"] == 7)


def test_stage1_lookback_minimum_is_exact_and_prior_bar_is_used():
    # 264 bars are needed to form the 200-SMA and its 64-bar comparison;
    # another 252 bars are required for the full prior-base search.
    close = pd.Series([100.0] * 516)
    frame = _ohlcv(close)
    short = find_prior_stage1_base(frame.iloc[:-1])
    assert short["status"] == "INSUFFICIENT_DATA"

    result = find_prior_stage1_base(frame)
    assert result["passed"] is True
    assert result["status"] == "PRIOR_STAGE1_CONFIRMED"
    assert result["bars_ago"] == 1
    assert result["base_date"] == str(frame.index[-2])


def test_stage1_rejects_invalid_ohlc_relationship():
    frame = _ohlcv(pd.Series([100.0] * 516))
    frame.iloc[-1, frame.columns.get_loc("high")] = 98.0
    with pytest.raises(ValueError, match="High cannot be lower than Low|Invalid OHLC"):
        find_prior_stage1_base(frame)


def test_trade_plan_calculates_risk_and_targets_from_atr():
    close = pd.Series([100.0 + i * 0.1 for i in range(80)])
    frame = _ohlcv(close)
    plan = generate_trade_plan(
        frame,
        setup_type="VCP",
        vcp_pivot_price=108.0,
        vcp_stop_price=105.0,
    )
    assert plan["valid_plan"] is True
    entry = plan["entry"]["entry_price"]
    stop = plan["risk_management"]["stop_loss"]
    atr = plan["risk_management"]["atr"]
    assert plan["risk_management"]["risk_per_share"] == pytest.approx(entry - stop, abs=0.0001)
    assert plan["risk_management"]["risk_pct"] == pytest.approx((entry - stop) / entry * 100, abs=0.01)
    assert plan["targets"]["target_1"] == pytest.approx(entry + 1.5 * atr, abs=0.0001)
    assert plan["targets"]["target_2"] == pytest.approx(entry + 2.5 * atr, abs=0.0001)
    assert plan["targets"]["target_3"] == pytest.approx(entry + 4.0 * atr, abs=0.0002)


def test_trade_plan_rejects_missing_vcp_pivot_and_stop():
    close = pd.Series([100.0 + i * 0.1 for i in range(80)])
    plan = generate_trade_plan(_ohlcv(close), setup_type="VCP")
    assert plan["valid_plan"] is False
    assert "pivot" in plan["reason"].lower()


def test_trade_plan_enforces_maximum_risk():
    close = pd.Series([100.0 + i * 0.1 for i in range(80)])
    plan = generate_trade_plan(
        _ohlcv(close),
        setup_type="VCP",
        max_risk_pct=2.0,
        vcp_pivot_price=108.0,
        vcp_stop_price=100.0,
    )
    assert plan["valid_plan"] is False
    assert "exceeds" in plan["reason"].lower()
