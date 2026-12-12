from concurrent.futures import Future
import subprocess
import sys
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from minervini_v2.analysis.stage1 import (
    find_prior_stage1_base,
    evaluate_stage1_accumulation,
    analyze_institutional_accumulation,
)
from minervini_v2.analysis.stage2 import check_stage2
from minervini_v2.analysis.trade_plan import generate_trade_plan
from minervini_v2.analysis.entry_alerts import calculate_entry_alert
from minervini_v2.scanner import MinerviniScanner, _WaitingCandidateMonitor, _QuoteOnlyMonitor
import minervini_v2.scanner as scanner_module
from minervini_v2.analysis.vcp import analyze_vcp, vcp_path_passed
from minervini_v2.analysis.pullback import detect_pullback
from minervini_v2.analysis import pipeline
from types import SimpleNamespace
from minervini_v2.data.yahoo_provider import _yahoo_symbol, _flatten_yahoo_columns, fetch_yahoo
import minervini_v2.data.yahoo_provider as yahoo_provider_module
from minervini_v2.data.longbridge_provider import LongbridgeLiveProvider
import minervini_v2.data.longbridge_provider as longbridge_provider_module
from minervini_v2.server import _should_auto_monitor
from minervini_v2.data.market_time import (
    is_early_close,
    is_holiday,
    is_market_open,
    next_trading_day,
    previous_trading_day,
    regular_close_time,
    session_for_time,
    current_trading_week_is_complete,
    last_trading_day_of_week,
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


def test_stage2_requires_252_bars():
    close = pd.Series(range(100, 351), dtype=float)
    result = check_stage2(_ohlcv(close).iloc[:-1])
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["total_criteria"] == 7


def test_stage2_returns_seven_independent_criteria():
    close = pd.Series([100.0 + i * 0.5 for i in range(300)])
    result = check_stage2(_ohlcv(close))
    assert result["total_criteria"] == 7
    assert len(result["criteria"]) == 7
    assert result["score"] == sum(result["criteria"].values())
    assert result["passed"] is (result["score"] == 7)


def test_stage1_rejects_non_numeric_and_boolean_threshold_configuration():
    from minervini_v2.analysis.stage1 import Stage1Config, analyze_stage1

    with pytest.raises(ValueError, match="maximum_base_range_pct must be a finite number"):
        analyze_stage1(pd.DataFrame(), Stage1Config(maximum_base_range_pct="30"))
    with pytest.raises(ValueError, match="minimum_average_daily_dollar_volume must be a finite number"):
        analyze_stage1(pd.DataFrame(), Stage1Config(minimum_average_daily_dollar_volume=True))


def test_stage1_reports_operational_base_metrics_and_explicit_proxy_thresholds():
    result = find_prior_stage1_base(_ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)])))
    assert result["available"] is True
    assert result["qualification_role"] == "stage_classification"
    assert result["passed"] is False
    assert result["status"] == "STAGE1_NOT_CONFIRMED"
    assert result["proxy_thresholds"]["base_lookback_weeks"] == 26
    assert "base_range_pct" in result["metrics"]
    assert "ma200_daily" in result["moving_averages"]
    assert "ma40_weekly" in result["moving_averages"]


def test_stage1_insufficient_history_is_not_misclassified():
    result = find_prior_stage1_base(_ohlcv(pd.Series([100.0] * 180)))
    assert result["available"] is False
    assert result["passed"] is None
    assert result["status"] == "INSUFFICIENT_DATA"


def test_stage1_confirms_sideways_base_near_ma200_with_volume_contraction():
    idx = pd.date_range("2024-01-02", periods=600, freq="B")
    week = pd.Series(range(len(idx)), index=idx) // 5
    weekly_close = {}
    for w in range(120):
        if w < 81:
            value = 130.0
        elif w < 94:
            value = 130.0 - (w - 81) * 2.0
        else:
            value = 110.0
        weekly_close[w] = value
    close = pd.Series([weekly_close[int(w)] for w in week], index=idx)
    volume = pd.Series([
        2_000_000.0 if 81 <= int(w) < 94 else 1_000_000.0
        for w in week
    ], index=idx)
    frame = pd.DataFrame({
        "open": close, "high": close + 1.0, "low": close - 1.0,
        "close": close, "volume": volume,
    }, index=idx)
    result = find_prior_stage1_base(frame)
    assert result["passed"] is True, result
    assert result["status"] == "STAGE1_CONFIRMED"
    assert result["conditions"]["sideways_base"] is True
    assert result["conditions"]["price_oscillates_around_ma200"] is True
    assert result["conditions"]["volume_contracts"] is True


def test_stage1_classification_keeps_institutional_volume_analysis_separate():
    result = evaluate_stage1_accumulation(_ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)])))
    assert "passed" in result
    assert result["qualification_role"] == "stage_classification"
    assert "institutional_accumulation" not in result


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



def _vcp_contraction_fixture(breakout=False):
    import numpy as np

    anchors = [
        (0, 100.0),
        (10, 130.0),
        (20, 105.0),
        (30, 125.0),
        (40, 110.0),
        (50, 122.0),
        (60, 114.0),
        (68, 121.0),
        (79, 120.5),
        (80, 123.0 if breakout else 120.5),
    ]
    x = np.arange(81)
    close = np.interp(x, [item[0] for item in anchors], [item[1] for item in anchors])
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1_000_000.0,
        },
        index=pd.date_range("2024-01-01", periods=81, freq="B"),
    )
    frame.loc[frame.index[10:21], "volume"] = 1_000_000.0
    frame.loc[frame.index[30:41], "volume"] = 800_000.0
    frame.loc[frame.index[50:61], "volume"] = 600_000.0
    if breakout:
        frame.iloc[-1, frame.columns.get_loc("open")] = 122.0
        frame.iloc[-1, frame.columns.get_loc("high")] = 124.0
        frame.iloc[-1, frame.columns.get_loc("low")] = 121.5
        frame.iloc[-1, frame.columns.get_loc("close")] = 123.0
        frame.iloc[-1, frame.columns.get_loc("volume")] = 2_000_000.0
    else:
        frame.iloc[-1, frame.columns.get_loc("open")] = 120.0
        frame.iloc[-1, frame.columns.get_loc("high")] = 121.0
        frame.iloc[-1, frame.columns.get_loc("low")] = 120.0
        frame.iloc[-1, frame.columns.get_loc("close")] = 120.5
        frame.iloc[-1, frame.columns.get_loc("volume")] = 1_400_000.0
    return frame


def test_vcp_waits_for_breakout_outside_regular_session():
    result = analyze_vcp(_vcp_contraction_fixture(), allow_breakout=False)
    assert result["pattern_state"] == "VCP_WAITING_BREAKOUT"
    assert result["contraction_count"] == 3
    assert result["conditions"]["contract"] is True
    assert result["conditions"]["dry"] is True
    assert result["conditions"]["near"] is True
    assert result["conditions"]["above"] is True
    assert result["conditions"]["breakout"] is False
    assert vcp_path_passed(result) is False


def test_vcp_breakout_outside_regular_session_remains_waiting_not_forming():
    result = analyze_vcp(_vcp_contraction_fixture(breakout=True), allow_breakout=False)
    assert result["pattern_state"] == "VCP_WAITING_BREAKOUT"
    assert result["conditions"]["contract"] is True
    assert result["breakout"]["close_above_pivot"] is True
    assert result["breakout"]["evaluated"] is False
    assert result["breakout"]["confirmed"] is False
    assert "deferred until the regular US session" in result["reason"]
    assert vcp_path_passed(result) is False


def test_vcp_confirms_two_to_six_shrinking_contractions_on_volume_breakout():
    result = analyze_vcp(_vcp_contraction_fixture(breakout=True), allow_breakout=True)
    assert result["is_vcp"] is True
    assert result["pattern_state"] == "VCP_BREAKOUT"
    assert 2 <= result["contraction_count"] <= 6
    assert result["conditions"]["breakout"] is True
    assert vcp_path_passed(result) is True


def test_pullback_rejects_string_thresholds_and_non_boolean_session_flag():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(100)]))

    with pytest.raises(ValueError, match="finite numeric values"):
        detect_pullback(frame, proximity_pct="2")
    with pytest.raises(ValueError, match="allow_resume must be a boolean"):
        detect_pullback(frame, allow_resume="false")


def test_pullback_confirms_only_when_all_resume_conditions_pass():
    rows = 60
    frame = pd.DataFrame(
        {
            "open": [106.0] * rows,
            "high": [107.0] * rows,
            "low": [105.0] * rows,
            "close": [106.0] * rows,
            "volume": [1_000_000.0] * rows,
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="B"),
    )
    frame.iloc[55, frame.columns.get_loc("high")] = 112.0
    frame.iloc[56:59, frame.columns.get_loc("volume")] = 500_000.0
    frame.iloc[-1, frame.columns.get_loc("open")] = 109.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 113.0
    frame.iloc[-1, frame.columns.get_loc("low")] = 108.0
    frame.iloc[-1, frame.columns.get_loc("close")] = 112.5
    frame.iloc[-1, frame.columns.get_loc("volume")] = 1_500_000.0

    result = detect_pullback(frame)
    assert result.pullback_active is True
    assert result.resume_signal is True
    assert result.pullback_volume_contraction is True
    assert result.support_tested is True
    assert result.resume_volume_expansion is True


def test_pullback_can_remain_forming_without_intraday_resume_confirmation():
    rows = 60
    frame = pd.DataFrame(
        {
            "open": [106.0] * rows,
            "high": [107.0] * rows,
            "low": [105.0] * rows,
            "close": [106.0] * rows,
            "volume": [1_000_000.0] * rows,
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="B"),
    )
    frame.iloc[55, frame.columns.get_loc("high")] = 112.0
    frame.iloc[56:59, frame.columns.get_loc("volume")] = 500_000.0
    frame.iloc[-1, frame.columns.get_loc("open")] = 109.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 113.0
    frame.iloc[-1, frame.columns.get_loc("low")] = 108.0
    frame.iloc[-1, frame.columns.get_loc("close")] = 112.5
    frame.iloc[-1, frame.columns.get_loc("volume")] = 1_500_000.0

    result = detect_pullback(frame, allow_resume=False)
    assert result.pullback_active is True
    assert result.resume_signal is False


def test_pipeline_uses_one_seven_rule_gate_even_when_stage1_base_is_not_confirmed(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(516)]))
    monkeypatch.setattr(
        pipeline, "evaluate_stage1_accumulation",
        lambda _df: {"available": True, "passed": False, "status": "STAGE1_NOT_CONFIRMED"},
    )
    gate = {
        "passed": True, "status": "STAGE2_CONFIRMED", "score": 7,
        "total_criteria": 7, "criteria": {f"rule_{i}": True for i in range(7)},
        "metrics": {},
    }
    monkeypatch.setattr(pipeline, "check_stage2", lambda _df: dict(gate))
    monkeypatch.setattr(pipeline, "analyze_institutional_accumulation",
                        lambda _df: {"qualification_role": "diagnostic_only"})
    monkeypatch.setattr(pipeline, "analyze_vcp", lambda *_a, **_k: {"is_vcp": False})
    monkeypatch.setattr(
        pipeline, "detect_pullback",
        lambda *_a, **_k: SimpleNamespace(
            resume_signal=False, to_dict=lambda: {"resume_signal": False}
        ),
    )
    monkeypatch.setattr(pipeline, "check_market_regime", lambda *_a, **_k: {"market_favorable": True})
    result = pipeline.evaluate_stock("TEST", frame, frame)
    assert result["stage"] == "WAITING"
    assert result["stage1"]["passed"] is False
    assert result["stage2"]["passed"] is True
    assert result["stage2"]["passed"] is True
    assert result["stage2"]["criteria"] == result["stage2"]["criteria"]
    assert result["stage2"]["institutional_accumulation"]["qualification_role"] == "diagnostic_only"


def test_pipeline_preserves_insufficient_data_in_the_single_stage2_gate(monkeypatch):
    frame = _ohlcv(pd.Series([100.0] * 200))
    monkeypatch.setattr(pipeline, "evaluate_stage1_accumulation", lambda _df: {"available": True})
    monkeypatch.setattr(
        pipeline, "check_stage2",
        lambda _df: {"passed": False, "status": "INSUFFICIENT_DATA", "score": None, "criteria": {}},
    )
    result = pipeline.evaluate_stock("TEST", frame, frame)
    assert result["stage"] == "STAGE2_FAILED"
    assert result["stage2"]["status"] == "INSUFFICIENT_DATA"
    assert result["stage2"]["status"] == "INSUFFICIENT_DATA"


def test_stage1_diagnostic_exception_does_not_block_stage2(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(516)]))
    monkeypatch.setattr(
        pipeline, "evaluate_stage1_accumulation",
        lambda _df: (_ for _ in ()).throw(ValueError("Stage 1 diagnostic unavailable")),
    )
    monkeypatch.setattr(
        pipeline, "check_stage2",
        lambda _df: {"passed": True, "status": "STAGE2_CONFIRMED", "score": 7,
                     "total_criteria": 7, "criteria": {}},
    )
    monkeypatch.setattr(pipeline, "analyze_institutional_accumulation",
                        lambda _df: {"qualification_role": "diagnostic_only"})
    monkeypatch.setattr(pipeline, "analyze_vcp", lambda *_a, **_k: {"is_vcp": False})
    monkeypatch.setattr(
        pipeline, "detect_pullback",
        lambda *_a, **_k: SimpleNamespace(
            resume_signal=False, to_dict=lambda: {"resume_signal": False}
        ),
    )
    monkeypatch.setattr(pipeline, "check_market_regime", lambda *_a, **_k: {"market_favorable": True})
    result = pipeline.evaluate_stock("TEST", frame, frame)
    assert result["stage1"]["status"] == "DIAGNOSTIC_ERROR"
    assert result["stage2"]["passed"] is True
    assert result["stage"] == "WAITING"


def test_market_context_exception_is_warning_only_after_stage2_passes(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(516)]))
    monkeypatch.setattr(pipeline, "evaluate_stage1_accumulation", lambda _df: {"available": True})
    monkeypatch.setattr(
        pipeline, "check_stage2",
        lambda _df: {"passed": True, "status": "STAGE2_CONFIRMED", "score": 7,
                     "total_criteria": 7, "criteria": {}},
    )
    monkeypatch.setattr(pipeline, "analyze_institutional_accumulation",
                        lambda _df: {"qualification_role": "diagnostic_only"})
    monkeypatch.setattr(pipeline, "analyze_vcp", lambda *_a, **_k: {"is_vcp": False})
    monkeypatch.setattr(
        pipeline, "detect_pullback",
        lambda *_a, **_k: SimpleNamespace(
            resume_signal=False, to_dict=lambda: {"resume_signal": False}
        ),
    )
    monkeypatch.setattr(
        pipeline, "check_market_regime",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("Index unavailable")),
    )
    result = pipeline.evaluate_stock("TEST", frame, frame)
    assert result["stage2"]["passed"] is True
    assert result["market_warning"] is True
    assert result["market_filter"]["available"] is False
    assert result["stage"] == "WAITING"


def test_pipeline_keeps_qualified_stock_waiting_until_a_setup_path_passes(monkeypatch):
    frame = _ohlcv(pd.Series([100.0] * 516))
    monkeypatch.setattr(
        pipeline,
        "check_stage2",
        lambda _df, _stage1: {"passed": True, "status": "STAGE2_CONFIRMED", "conditions": {}},
    )
    monkeypatch.setattr(
        pipeline,
        "check_market_regime",
        lambda *args, **kwargs: {"market_favorable": True},
    )
    monkeypatch.setattr(
        pipeline,
        "analyze_vcp",
        lambda *args, **kwargs: {"is_vcp": False, "conditions": {}},
    )
    monkeypatch.setattr(
        pipeline,
        "detect_pullback",
        lambda *args, **kwargs: SimpleNamespace(
            resume_signal=False,
            to_dict=lambda: {"resume_signal": False},
        ),
    )

    result = pipeline.evaluate_stock(
        symbol="TEST",
        stock_df=frame,
        index_df=frame,
        stage1_override={"available": True},
        stage2_override={"passed": True, "score": 7, "total_criteria": 7},
        market_session="REGULAR",
    )
    assert result["stage"] == "WAITING"
    assert result["setup_candidates"] == []
    assert "بانتظار تأكيد أحد مساري VCP أو Pullback" in result["reason"]


def test_pullback_trade_plan_uses_previous_high_and_support_low():
    rows = 60
    frame = pd.DataFrame(
        {
            "open": [106.0] * rows,
            "high": [107.0] * rows,
            "low": [105.0] * rows,
            "close": [106.0] * rows,
            "volume": [1_000_000.0] * rows,
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="B"),
    )
    frame.iloc[-1, frame.columns.get_loc("open")] = 109.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 113.0
    frame.iloc[-1, frame.columns.get_loc("low")] = 108.0
    frame.iloc[-1, frame.columns.get_loc("close")] = 112.5
    plan = generate_trade_plan(frame, setup_type="PULLBACK")
    assert plan["valid_plan"] is True
    assert plan["entry"]["entry_price"] == pytest.approx(107.0)
    assert plan["risk_management"]["stop_loss"] == pytest.approx(102.9)



def test_yahoo_share_class_symbol_mapping_preserves_exchange_suffixes():
    assert _yahoo_symbol("BRK.B") == "BRK-B"
    assert _yahoo_symbol("BF.B.US") == "BF-B"
    assert _yahoo_symbol("7203.T") == "7203.T"
    assert _yahoo_symbol("^GSPC") == "^GSPC"
    with pytest.raises(ValueError):
        _yahoo_symbol("  ")


def test_yahoo_multilevel_columns_are_flattened_for_requested_symbol():
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["AAPL"]]
    )
    frame = pd.DataFrame([[10, 12, 9, 11, 1000]], columns=columns)
    flattened = _flatten_yahoo_columns(frame, "AAPL")
    assert list(flattened.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert float(flattened.iloc[0]["Close"]) == 11.0


def test_yahoo_rate_limit_retries_then_returns_data(monkeypatch):
    import yfinance as yf
    from yfinance.exceptions import YFRateLimitError

    calls = {"count": 0}
    expected = pd.DataFrame(
        {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5], "Volume": [1000]},
        index=pd.to_datetime(["2024-01-02"]),
    )

    class FakeTicker:
        def __init__(self, symbol):
            assert symbol == "AAPL"

        def history(self, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise YFRateLimitError("test rate limit")
            return expected

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr("minervini_v2.data.yahoo_provider._wait_for_yahoo_cooldown", lambda: None)
    monkeypatch.setattr("minervini_v2.data.yahoo_provider._extend_yahoo_cooldown", lambda _delay: None)
    result = fetch_yahoo("AAPL")
    assert calls["count"] == 2
    pd.testing.assert_frame_equal(result, expected)


def test_longbridge_quote_dispatch_updates_monitor_and_all_field_callbacks(monkeypatch):
    monkeypatch.setattr(
        longbridge_provider_module, "now_et",
        lambda: datetime(2024, 1, 2, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    provider = LongbridgeLiveProvider()
    updates = []
    alerts = []
    fields = {name: [] for name in ("price", "open", "high", "low", "volume")}

    class FakeMonitor:
        def update_live(self, **kwargs):
            updates.append(kwargs)
            return {"price": kwargs["price"]}

    provider.register_monitor("BRK.B", FakeMonitor())
    provider.on_alert = lambda symbol, alert: alerts.append((symbol, alert))
    provider.on_price = lambda symbol, payload: fields["price"].append((symbol, payload))
    provider.on_open = lambda symbol, payload: fields["open"].append((symbol, payload))
    provider.on_high = lambda symbol, payload: fields["high"].append((symbol, payload))
    provider.on_low = lambda symbol, payload: fields["low"].append((symbol, payload))
    provider.on_volume = lambda symbol, payload: fields["volume"].append((symbol, payload))

    timestamp = datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC"))
    alert = provider.dispatch_quote(
        "BRK.B.US",
        SimpleNamespace(
            timestamp=timestamp,
            sequence=1,
            last_done=100.5,
            open=99.0,
            high=101.0,
            low=98.0,
            volume=2500,
        ),
    )
    assert alert == {"price": 100.5}
    assert len(updates) == 1
    assert updates[0]["price"] == 100.5
    assert updates[0]["volume"] == 2500.0
    assert updates[0]["session"] == "REGULAR"
    assert all(len(values) == 1 for values in fields.values())
    assert alerts[0][0] == "BRK-B"


def test_longbridge_ignores_duplicate_sequence_and_out_of_order_timestamp(monkeypatch):
    monkeypatch.setattr(
        longbridge_provider_module, "now_et",
        lambda: datetime(2024, 1, 2, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    provider = LongbridgeLiveProvider()
    updates = []

    class FakeMonitor:
        def update_live(self, **kwargs):
            updates.append(kwargs)
            return len(updates)

    provider.register_monitor("AAPL", FakeMonitor())
    first = datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC"))
    provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(timestamp=first, sequence=10, last_done=100, volume=1000),
    )
    duplicate = provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=first.replace(second=1),
            sequence=10,
            last_done=101,
            volume=1100,
        ),
    )
    stale = provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=first.replace(hour=14, minute=59, second=59),
            sequence=11,
            last_done=99,
            volume=900,
        ),
    )
    assert duplicate is None
    assert stale is None
    assert len(updates) == 1


def test_longbridge_price_only_quote_does_not_claim_live_volume(monkeypatch):
    monkeypatch.setattr(
        longbridge_provider_module, "now_et",
        lambda: datetime(2024, 1, 2, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    provider = LongbridgeLiveProvider()
    updates = []

    class FakeMonitor:
        def update_live(self, **kwargs):
            updates.append(kwargs)
            return {"last_price": kwargs["price"]}

    provider.register_monitor("AAPL", FakeMonitor())
    provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC")),
            sequence=1,
            last_done=100.5,
        ),
    )
    assert len(updates) == 1
    assert updates[0]["price"] == 100.5
    assert updates[0]["volume_available"] is False


def test_invalid_longbridge_quote_does_not_advance_timestamp_watermark(monkeypatch):
    monkeypatch.setattr(
        longbridge_provider_module, "now_et",
        lambda: datetime(2024, 1, 2, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    provider = LongbridgeLiveProvider()
    updates = []

    class FakeMonitor:
        def update_live(self, **kwargs):
            updates.append(kwargs)
            return {"last_price": kwargs["price"]}

    provider.register_monitor("AAPL", FakeMonitor())
    invalid_time = datetime(2024, 1, 2, 15, 0, 5, tzinfo=ZoneInfo("UTC"))
    valid_time = datetime(2024, 1, 2, 15, 0, 4, tzinfo=ZoneInfo("UTC"))

    assert provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(timestamp=invalid_time, sequence=10, last_done=float("nan")),
    ) is None
    result = provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(timestamp=valid_time, sequence=11, last_done=100.0, volume=500),
    )

    assert result == {"last_price": 100.0}
    assert len(updates) == 1
    assert provider._latest_quote_timestamps["AAPL.US"] == valid_time


def test_longbridge_sparse_volume_push_is_forwarded_without_price(monkeypatch):
    monkeypatch.setattr(
        longbridge_provider_module, "now_et",
        lambda: datetime(2024, 1, 2, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    provider = LongbridgeLiveProvider()
    received = []
    provider.on_volume = lambda symbol, payload: received.append((symbol, payload))
    result = provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC")),
            sequence=1,
            volume=500,
        ),
    )
    assert result is None
    assert len(received) == 1
    assert received[0][0] == "AAPL"
    assert received[0][1]["volume"] == 500.0


def test_longbridge_subscription_respects_500_symbol_batch_cap(monkeypatch):
    provider = LongbridgeLiveProvider()

    class FakeContext:
        def __init__(self):
            self.batches = []

        def subscribe(self, symbols, sub_types):
            self.batches.append((list(symbols), list(sub_types)))

    context = FakeContext()

    def fake_ensure_context():
        provider._context = context
        provider._sub_type = "Quote"

    monkeypatch.setattr(provider, "_ensure_context", fake_ensure_context)
    symbols = [f"T{i:03d}" for i in range(501)]
    accepted = provider.subscribe_many(symbols)
    assert len(accepted) == 500
    assert len(context.batches) == 1
    assert len(context.batches[0][0]) == 500
    assert len(provider._subscribed_symbols) == 500


def test_entry_alert_requires_live_volume_for_volume_confirmation():
    rows = 60
    frame = pd.DataFrame(
        {
            "open": [100.0] * rows,
            "high": [101.0] * rows,
            "low": [99.0] * rows,
            "close": [100.0] * rows,
            "volume": [1_000_000.0] * rows,
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="B"),
    )
    frame.iloc[-1, frame.columns.get_loc("open")] = 105.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 111.0
    frame.iloc[-1, frame.columns.get_loc("low")] = 99.0
    frame.iloc[-1, frame.columns.get_loc("close")] = 110.0
    frame.iloc[-1, frame.columns.get_loc("volume")] = 2_000_000.0

    historical_only = calculate_entry_alert(
        frame, setup_type="PULLBACK", market_session="REGULAR", volume_is_live=False
    )
    live = calculate_entry_alert(
        frame, setup_type="PULLBACK", market_session="REGULAR", volume_is_live=True
    )
    assert historical_only.breakout_volume_ratio == pytest.approx(2.0)
    assert historical_only.volume_confirmed is False
    assert live.volume_confirmed is True


def test_candidate_monitor_remains_registered_after_setup_is_confirmed(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner.results["TEST"] = {
        "stage": "STAGE2_FAILED",
        "stage1": {"available": True},
        "stage2": None,
        "live_monitor_created": True,
        "live_monitor_subscribed": True,
    }
    scanner._stock_data["TEST"] = frame
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    scanner.live_monitors["TEST"] = monitor
    scanner.longbridge.register_monitor("TEST", monitor)

    class FakeEntryMonitor:
        def update_live(self, **kwargs):
            return SimpleNamespace(to_dict=lambda: {"last_price": kwargs["price"]})

    monkeypatch.setattr(
        scanner_module,
        "evaluate_stock",
        lambda **kwargs: {
            "stage": "READY_FOR_LIVE_MONITORING",
            "setup_path": "PULLBACK_PATH",
            "stage1": {"available": True},
            "stage2": {"passed": True, "score": 7, "total_criteria": 7},
            "vcp": {"is_vcp": False},
            "pullback": {"resume_signal": True},
            "setup_candidates": [],
        },
    )
    monkeypatch.setattr(scanner_module, "create_live_monitor", lambda **kwargs: FakeEntryMonitor())

    result = monitor.update_live(
        timestamp=datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC")),
        price=105.0,
        high=106.0,
        low=104.0,
        volume=2_000_000.0,
        open_price=100.0,
        session="REGULAR",
        volume_available=True,
    )

    assert result["stage"] == "READY_FOR_LIVE_MONITORING"
    assert result["latest_alert"]["last_price"] == 105.0
    assert scanner.longbridge.get_monitor("TEST") is monitor
    assert scanner.live_monitors["TEST"] is monitor
    assert monitor.stage2 is not None
    scanner.close()


def test_scanner_uses_explicit_result_and_live_alert_callbacks(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner.index_df = frame
    result_events = []
    alert_events = []
    scanner.on_result = lambda symbol, result: result_events.append((symbol, result["stage"]))
    scanner.on_live_alert = lambda symbol, alert: alert_events.append((symbol, alert))
    monkeypatch.setattr(
        scanner_module,
        "evaluate_stock",
        lambda **kwargs: {"symbol": "TEST", "stage": "STAGE2_FAILED", "stage1": {}, "stage2": None},
    )

    result = scanner._evaluate_loaded_symbol("TEST", frame)
    scanner._handle_live_alert("TEST", {"latest_alert": {"last_price": 123.0}})

    assert result["stage"] == "STAGE2_FAILED"
    assert result_events == [("TEST", "STAGE2_FAILED")]
    assert alert_events[0][0] == "TEST"
    assert scanner.results["TEST"]["latest_alert"]["last_price"] == 123.0
    scanner.close()


def test_candidate_monitor_schedules_official_daily_refresh_without_promoting_partial_bar(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner.results["TEST"] = {
        "stage": "STAGE2_FAILED",
        "stage1": {"available": True},
        "stage2": None,
        "live_monitor_created": True,
        "live_monitor_subscribed": True,
    }
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    next_date = frame.index[-1] + pd.offsets.BDay(1)
    monitor.current_session_date = frame.index[-1]
    monitor.current_session = "REGULAR"
    future = Future()
    scheduled = []
    scanner._schedule_daily_refresh = lambda symbol: (scheduled.append(symbol) or future)
    monkeypatch.setattr(
        scanner_module,
        "evaluate_stock",
        lambda **kwargs: {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": True},
            "stage2": None,
        },
    )

    monitor.update_live(
        timestamp=datetime(next_date.year, next_date.month, next_date.day, 15, 0, tzinfo=ZoneInfo("UTC")),
        price=105.0,
        high=106.0,
        low=104.0,
        volume=0.0,
        open_price=100.0,
        session="REGULAR",
        volume_available=False,
    )

    assert scheduled == ["TEST"]
    assert monitor.base_df.equals(frame)
    assert monitor.current_df.index.max() == next_date
    assert monitor.daily_refresh_future is future
    scanner.close()


@pytest.mark.parametrize(
    "result, expected",
    [
        (
            {
                "stage": "WAITING",
                "stage1": {"available": True},
                "stage2": {"passed": True, "score": 7, "total_criteria": 7},
            },
            True,
        ),
        (
            {
                "stage": "READY_FOR_LIVE_MONITORING",
                "stage1": {"available": True},
                "stage2": {"passed": True, "score": 7, "total_criteria": 7},
            },
            True,
        ),
        (
            {
                "stage": "STAGE2_FAILED",
                "stage1": {"available": True},
                "stage2": {"passed": False, "score": 0, "total_criteria": 7},
            },
            True,
        ),
        (
            {
                "stage": "STAGE2_FAILED",
                "stage1": {"available": True},
                "stage2": {"passed": False, "score": 0, "total_criteria": 7},
            },
            True,
        ),
        (
            {
                "stage": "STAGE2_FAILED",
                "stage1": {"available": True},
                "stage2": {"passed": False, "score": 6, "total_criteria": 7},
            },
            True,
        ),
        (
            {
                "stage": "WAITING",
                "stage1": {"available": True},
                "stage2": {"passed": True, "score": 6, "total_criteria": 7},
            },
            True,
        ),
        (
            {"stage": "DATA_ERROR"},
            True,
        ),
        (
            {"stage": "ANALYSIS_ERROR"},
            True,
        ),
    ],
)
def test_every_manual_search_result_starts_live_market_data_monitoring(result, expected):
    assert _should_auto_monitor(result) is expected


@pytest.mark.parametrize(
    "stage",
    ["STAGE2_FAILED"],
)
def test_unqualified_manual_search_still_creates_dashboard_card(stage):
    scanner = MinerviniScanner()
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": stage,
        "stage1": {"available": True},
        "stage2": {
            "passed": stage != "STAGE2_FAILED",
            "score": 6 if stage == "STAGE2_FAILED" else 7,
            "total_criteria": 7,
        },
    }
    card = scanner.build_card_for_symbol("TEST")
    assert card is not None
    assert card["diagnostic_only"] is True
    scanner.close()



def test_trading_week_is_incomplete_before_friday_close_and_complete_after():
    et = ZoneInfo("America/New_York")
    assert not current_trading_week_is_complete(datetime(2026, 12, 11, 15, 59, tzinfo=et))
    assert current_trading_week_is_complete(datetime(2026, 12, 11, 16, 0, tzinfo=et))


def test_trading_week_completes_after_thursday_close_when_friday_is_holiday():
    et = ZoneInfo("America/New_York")
    # Friday 2026-12-25 is Christmas; Thursday's close completes the week.
    assert current_trading_week_is_complete(datetime(2026, 12, 24, 16, 0, tzinfo=et))


def test_trading_week_remains_incomplete_when_a_future_session_remains():
    et = ZoneInfo("America/New_York")
    # Thursday after its close is not a complete week when Friday is open.
    assert not current_trading_week_is_complete(datetime(2026, 12, 10, 16, 0, tzinfo=et))


def test_stage2_optional_weekly_evidence_uses_completed_weekly_buckets():
    import minervini_v2.analysis.stage2 as stage2_module
    dates = pd.date_range("2020-01-03", periods=300, freq="W-FRI")
    close = [100.0 + i for i in range(len(dates))]
    frame = pd.DataFrame({
        "open": close, "high": [v + 1 for v in close],
        "low": [v - 1 for v in close], "close": close,
        "volume": [1_000_000.0] * len(dates),
    }, index=dates)
    weekly = stage2_module._weekly_bars(stage2_module._normalize_ohlcv(frame), drop_last_week=True)
    assert len(weekly) == len(frame) - 1



def test_quote_only_monitor_returns_live_fields_without_historical_candles():
    monitor = _QuoteOnlyMonitor("AAPL")
    result = monitor.update_live(
        timestamp=datetime(2026, 12, 7, 15, 0, tzinfo=ZoneInfo("UTC")),
        price=123.45,
        high=124.0,
        low=122.0,
        volume=250_000,
        open_price=122.5,
        volume_available=True,
    )
    assert result["latest_alert"]["last_price"] == 123.45
    assert result["latest_alert"]["last_volume"] == 250_000
    assert result["latest_alert"]["volume_is_live"] is True



def test_failed_historical_fetch_still_registers_quote_only_monitor(monkeypatch):
    scanner = MinerviniScanner()
    scanner.results["TEST"] = {"symbol": "TEST", "stage": "DATA_ERROR"}
    accepted = []
    monkeypatch.setattr(scanner.longbridge, "subscribe_many", lambda symbols: accepted.extend(symbols) or ["TEST"])
    assert scanner.start_live_monitoring("TEST") is True
    assert isinstance(scanner.live_monitors["TEST"], _QuoteOnlyMonitor)
    assert scanner.longbridge.get_monitor("TEST") is scanner.live_monitors["TEST"]
    scanner.close()


def test_manual_historical_scan_evaluates_completed_daily_candles(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner.index_df = frame
    observed = {}
    monkeypatch.setattr(scanner_module, "sync_symbol", lambda _symbol: frame)
    monkeypatch.setattr(scanner, "load_market_data", lambda: frame)
    monkeypatch.setattr(scanner_module, "evaluate_stock", lambda **kwargs: (
        observed.update(kwargs) or {"symbol": kwargs["symbol"], "stage": "STAGE2_FAILED"}
    ))
    scanner._stock_data["TEST"] = frame
    scanner._evaluate_loaded_symbol("TEST", frame)
    assert observed["market_session"] == "CLOSED"
    scanner.close()



@pytest.mark.parametrize(
    "market_session, expected_enabled",
    [("CLOSED", True), ("REGULAR", True), ("AFTER_HOURS", False), ("PRE_MARKET", False)],
)
def test_completed_daily_signal_gate_respects_data_session_type(
    monkeypatch, market_session, expected_enabled
):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(516)]))
    observed = {}
    monkeypatch.setattr(
        pipeline,
        "check_stage2",
        lambda _df, _stage1: {"passed": True, "status": "STAGE2_CONFIRMED"},
    )
    monkeypatch.setattr(
        pipeline,
        "analyze_vcp",
        lambda _df, allow_breakout: observed.update(vcp=allow_breakout) or {"is_vcp": False},
    )
    monkeypatch.setattr(
        pipeline,
        "detect_pullback",
        lambda _df, allow_resume: (
            observed.update(pullback=allow_resume)
            or SimpleNamespace(resume_signal=False, to_dict=lambda: {"resume_signal": False})
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "check_market_regime",
        lambda *_args, **_kwargs: {"market_favorable": True},
    )
    result = pipeline.evaluate_stock(
        "TEST",
        frame,
        frame,
        stage1_override={"available": True},
        stage2_override={"passed": True, "score": 7, "total_criteria": 7},
        market_session=market_session,
    )
    assert observed == {"vcp": expected_enabled, "pullback": expected_enabled}
    assert result["stage"] == "WAITING"


def test_stage1_volume_diagnostic_does_not_impose_a_fixed_window():
    result = analyze_institutional_accumulation(_ohlcv(pd.Series([100.0 + i * 0.1 for i in range(115)])))
    assert result["qualification_role"] == "diagnostic_only"
    assert result["status"] in {
        "UP_WEEKS_AVERAGE_VOLUME_HIGHER", "DOWN_WEEKS_AVERAGE_VOLUME_HIGHER",
        "AVERAGES_EQUAL", "INCOMPLETE_COMPARISON", "INSUFFICIENT_DATA",
    }


def test_package_import_does_not_eagerly_import_scanner():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, minervini_v2; assert 'minervini_v2.scanner' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

def test_weekly_volume_diagnostic_does_not_define_an_arbitrary_reference_window(monkeypatch):
    import minervini_v2.analysis.stage1 as stage1_module
    monkeypatch.setattr(stage1_module, "current_trading_week_is_complete", lambda: True)
    result = analyze_institutional_accumulation(_ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)])))
    assert result["qualification_role"] == "diagnostic_only"
    assert "reference_window_weeks" not in result
    assert "average_up_week_volume" in result
    assert "average_down_week_volume" in result


def test_stage2_uses_20_elapsed_sessions_for_ma200_slope():
    close = pd.Series([100.0 + i * 0.5 for i in range(300)])
    frame = _ohlcv(close)
    result = check_stage2(frame)
    expected_ma200 = close.rolling(200, min_periods=200).mean()

    assert result["metrics"]["ma200_slope_lookback_sessions"] == 20
    assert result["metrics"]["ma200_slope_start"] == round(float(expected_ma200.iloc[-21]), 4)
    assert result["metrics"]["ma200_slope_end"] == round(float(expected_ma200.iloc[-1]), 4)


def test_stage2_rechecks_live_price_against_completed_moving_averages():
    frame = _ohlcv(pd.Series([100.0 + i * 0.5 for i in range(300)]))
    completed = check_stage2(frame)
    ma50 = completed["metrics"]["ma50"]
    live_price = ma50 - 1.0

    live = check_stage2(
        frame,
        current_price=live_price,
        current_high=ma50,
        current_low=live_price,
    )

    assert completed["passed"] is True
    assert live["metrics"]["price"] == pytest.approx(live_price)
    assert live["metrics"]["ma50"] == completed["metrics"]["ma50"]
    assert live["criteria"]["5_price_above_ma50"] is False
    assert live["passed"] is False


def test_candidate_monitor_recalculates_trend_and_uses_completed_weekly_history(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner._stock_data["TEST"] = frame
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "STAGE2_FAILED",
        "stage1": {"available": True},
        "stage2": {"passed": True, "score": 7, "total_criteria": 7},
    }
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    captured = {}

    def fake_trend(_history, **kwargs):
        captured.update(kwargs)
        return {
            "passed": False,
            "score": 6,
            "total_criteria": 7,
            "score_text": "6/7",
            "criteria": {},
        }

    def fake_evaluate(**kwargs):
        captured["evaluate_kwargs"] = kwargs
        return {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": True},
            "stage2": kwargs["stage2_override"],
        }

    monkeypatch.setattr(scanner_module, "check_stage2", fake_trend)
    monkeypatch.setattr(scanner_module, "evaluate_stock", fake_evaluate)

    monitor.update_live(
        timestamp=datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC")),
        price=105.0,
        high=106.0,
        low=104.0,
        volume=2_000_000.0,
        open_price=100.0,
        session="REGULAR",
        volume_available=True,
    )

    assert captured["current_price"] == 105.0
    assert captured["current_high"] == 106.0
    assert captured["current_low"] == 100.0
    assert captured["evaluate_kwargs"]["stage2_override"]["score"] == 6
    assert captured["evaluate_kwargs"]["completed_history_df"].equals(frame)
    scanner.close()

def test_failed_repeat_yahoo_search_preserves_existing_history_backed_monitor(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner._stock_data["TEST"] = frame
    scanner.results["TEST"] = {"symbol": "TEST", "stage": "DATA_ERROR"}
    existing = _WaitingCandidateMonitor(scanner, "TEST", frame)
    scanner.live_monitors["TEST"] = existing
    scanner.longbridge.register_monitor("TEST", existing)
    monkeypatch.setattr(scanner.longbridge, "subscribe_many", lambda symbols: ["TEST"])

    assert scanner.start_live_monitoring("TEST", subscribe=True) is True
    assert scanner.live_monitors["TEST"] is existing
    assert scanner.longbridge.get_monitor("TEST") is existing
    scanner.close()

def test_card_distinguishes_subscription_acceptance_from_first_live_quote():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner._stock_data["TEST"] = frame
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "WAITING",
        "stage1": {"available": True},
        "stage2": {"passed": True, "score": 7, "score_text": "7/7", "criteria": {}},
        "live_monitor_created": True,
        "live_monitor_subscribed": True,
    }

    waiting = scanner.build_card_for_symbol("TEST")
    assert waiting["live_quote_received"] is False
    assert "بانتظار أول سعر" in waiting["status_label"]

    scanner.results["TEST"]["latest_alert"] = {
        "last_price": 105.0,
        "last_volume": 2_000_000.0,
        "volume_is_live": True,
    }
    received = scanner.build_card_for_symbol("TEST")
    assert received["live_quote_received"] is True
    assert received["status_label"] == "مراقبة لحظية"
    scanner.close()

def test_card_exposes_stale_historical_candle_warning_without_hiding_card():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    frame.attrs["data_stale"] = True
    frame.attrs["stale_sessions"] = 2
    frame.attrs["expected_latest_session"] = "2026-12-07"
    frame.attrs["latest_candle_session"] = "2026-12-03"
    scanner = MinerviniScanner()
    scanner._stock_data["TEST"] = frame
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "WAITING",
        "stage1": {"available": True},
        "stage2": {"passed": True, "score": 7, "score_text": "7/7", "criteria": {}},
        "data_quality": {
            "data_stale": True,
            "stale_sessions": 2,
            "expected_latest_session": "2026-12-07",
            "latest_candle_session": "2026-12-03",
            "history_bars": 300,
        },
    }

    card = scanner.build_card_for_symbol("TEST")

    assert card is not None
    assert card["data_stale"] is True
    assert card["data_stale_sessions"] == 2
    assert "متأخرة 2 جلسة" in card["data_freshness_message"]
    scanner.close()

def test_last_trading_day_of_week_accounts_for_christmas_holiday():
    assert last_trading_day_of_week(date(2026, 12, 11)) == date(2026, 12, 11)
    assert last_trading_day_of_week(date(2026, 12, 25)) == date(2026, 12, 24)


def test_stage1_weekly_context_does_not_promote_thursday_when_friday_is_missing(monkeypatch):
    import minervini_v2.analysis.stage1 as stage1_module
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    frame.index = pd.bdate_range(end="2026-12-10", periods=len(frame))
    monkeypatch.setattr(stage1_module, "today_et", lambda: date(2026, 12, 11))
    monkeypatch.setattr(stage1_module, "current_trading_week_is_complete", lambda: True)
    complete_flag = analyze_institutional_accumulation(frame)
    monkeypatch.setattr(stage1_module, "current_trading_week_is_complete", lambda: False)
    incomplete_flag = analyze_institutional_accumulation(frame)
    assert complete_flag["up_weeks"] == incomplete_flag["up_weeks"]
    assert complete_flag["down_weeks"] == incomplete_flag["down_weeks"]
    assert complete_flag["average_up_week_volume"] == incomplete_flag["average_up_week_volume"]


def test_stage2_excludes_latest_week_bucket_by_default_even_if_last_daily_bar_is_thursday():
    import minervini_v2.analysis.stage2 as stage2_module

    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    frame.index = pd.bdate_range(end="2026-12-10", periods=len(frame))
    raw_weekly_count = len(frame["close"].resample("W-FRI").last().dropna())
    weekly = stage2_module._weekly_bars(stage2_module._normalize_ohlcv(frame), drop_last_week=True)
    assert len(weekly) == raw_weekly_count - 1

def test_live_closed_session_quote_cannot_confirm_completed_daily_setup(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(516)]))
    observed = {}
    monkeypatch.setattr(
        pipeline,
        "check_stage2",
        lambda _df, _stage1: {"passed": True, "status": "STAGE2_CONFIRMED"},
    )
    monkeypatch.setattr(
        pipeline,
        "analyze_vcp",
        lambda _df, allow_breakout: observed.update(vcp=allow_breakout) or {"is_vcp": False},
    )
    monkeypatch.setattr(
        pipeline,
        "detect_pullback",
        lambda _df, allow_resume: (
            observed.update(pullback=allow_resume)
            or SimpleNamespace(resume_signal=False, to_dict=lambda: {"resume_signal": False})
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "check_market_regime",
        lambda *_args, **_kwargs: {"market_favorable": True},
    )

    pipeline.evaluate_stock(
        "TEST",
        frame,
        frame,
        stage1_override={"available": True},
        stage2_override={"passed": True, "score": 7, "total_criteria": 7},
        market_session="CLOSED",
        allow_completed_signal_confirmation=False,
    )

    assert observed == {"vcp": False, "pullback": False}

def test_confirmed_vcp_path_survives_after_hours_and_entry_model_keeps_updating(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    quote_date = frame.index[-1].date()
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner._stock_data["TEST"] = frame
    confirmed_vcp = {
        "is_vcp": True,
        "pattern_state": "BREAKOUT_CONFIRMED",
        "pivot": {"price": 160.0},
        "contractions": [{"low_price": 150.0}],
    }
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "READY_FOR_LIVE_MONITORING",
        "setup_path": "VCP_PATH",
        "stage1": {"available": True},
        "stage2": {"passed": True, "score": 7, "total_criteria": 7},
        "vcp": confirmed_vcp,
        "setup_candidates": [{"path": "VCP_PATH"}],
        "gemini_audit": {"status": "MATCH"},
        "live_monitor_created": True,
        "live_monitor_subscribed": True,
    }
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    created = {}

    monkeypatch.setattr(
        scanner_module,
        "check_stage2",
        lambda *_args, **_kwargs: {"passed": True, "score": 7, "total_criteria": 7},
    )
    monkeypatch.setattr(
        scanner_module,
        "evaluate_stock",
        lambda **_kwargs: {
            "stage": "WAITING",
            "stage1": {"available": True},
            "stage2": {"passed": True, "score": 7, "total_criteria": 7},
            "vcp": {"is_vcp": False, "pattern_state": "WAITING_FOR_BREAKOUT"},
            "pullback": {"pullback_active": False, "resume_signal": False},
            "setup_path": None,
            "setup_candidates": [],
        },
    )

    class _FakeEntryMonitor:
        def update_live(self, **kwargs):
            return SimpleNamespace(
                to_dict=lambda: {
                    "last_price": kwargs["price"],
                    "last_volume": kwargs["volume"],
                    "volume_is_live": True,
                }
            )

    def fake_create_live_monitor(**kwargs):
        created.update(kwargs)
        return _FakeEntryMonitor()

    monkeypatch.setattr(scanner_module, "create_live_monitor", fake_create_live_monitor)

    result = monitor.update_live(
        timestamp=datetime(
            quote_date.year, quote_date.month, quote_date.day, 22, 0,
            tzinfo=ZoneInfo("UTC"),
        ),
        price=159.5,
        high=160.0,
        low=159.0,
        volume=2_000_000.0,
        open_price=159.0,
        session="AFTER_HOURS",
        volume_available=True,
    )

    assert result["stage"] == "READY_FOR_LIVE_MONITORING"
    assert result["setup_path"] == "VCP_PATH"
    assert result["vcp"]["pattern_state"] == "BREAKOUT_CONFIRMED"
    assert result["gemini_audit"] == {"status": "MATCH"}
    assert result["latest_alert"]["last_price"] == 159.5
    assert created["setup_type"] == "VCP"
    scanner.close()

def test_waiting_candidate_does_not_discard_entry_monitor_at_session_transition(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    session_date = frame.index[-1].date() + pd.Timedelta(days=1)
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner._stock_data["TEST"] = frame
    confirmed_vcp = {
        "is_vcp": True,
        "pattern_state": "VCP_BREAKOUT",
        "pivot": {"price": 160.0},
        "contractions": [{"low_price": 150.0}],
    }
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "READY_FOR_LIVE_MONITORING",
        "setup_path": "VCP_PATH",
        "stage2": {"passed": True, "score": 7, "total_criteria": 7},
        "vcp": confirmed_vcp,
        "pullback": {"resume_signal": False},
    }
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    entry_kwargs = {
        "setup_type": "VCP",
        "vcp_pivot_price": 160.0,
        "vcp_stop_price": 150.0,
    }

    class _FakeEntryMonitor:
        def update_live(self, **kwargs):
            return SimpleNamespace(
                to_dict=lambda: {
                    "last_price": kwargs["price"],
                    "last_volume": kwargs["volume"],
                }
            )

    existing_entry_monitor = _FakeEntryMonitor()
    monitor.entry_monitor = existing_entry_monitor
    monitor.entry_monitor_kwargs = dict(entry_kwargs)
    created = []

    monkeypatch.setattr(
        scanner_module, "check_stage2",
        lambda *_a, **_k: {"passed": True, "score": 7, "total_criteria": 7},
    )

    def fake_evaluate_stock(**kwargs):
        if kwargs["market_session"] == "REGULAR":
            return {
                "stage": "READY_FOR_LIVE_MONITORING",
                "setup_path": "VCP_PATH",
                "setup_candidates": [],
                "vcp": confirmed_vcp,
                "pullback": {"resume_signal": False},
                "stage2": {"passed": True, "score": 7, "total_criteria": 7},
            }
        return {
            "stage": "WAITING",
            "setup_path": None,
            "setup_candidates": [],
            "vcp": {"is_vcp": False, "pattern_state": "VCP_WAITING_BREAKOUT"},
            "pullback": {"resume_signal": False},
            "stage2": {"passed": True, "score": 7, "total_criteria": 7},
        }

    monkeypatch.setattr(scanner_module, "evaluate_stock", fake_evaluate_stock)
    monkeypatch.setattr(
        scanner_module, "create_live_monitor",
        lambda **_kwargs: created.append(True) or _FakeEntryMonitor(),
    )

    regular_timestamp = datetime(
        session_date.year, session_date.month, session_date.day, 15, 0,
        tzinfo=ZoneInfo("America/New_York"),
    )
    monitor.update_live(
        timestamp=regular_timestamp, price=160.0, high=161.0, low=159.0,
        volume=1_000_000.0, open_price=159.0, session="REGULAR",
        volume_available=True,
    )
    after_hours_timestamp = datetime(
        session_date.year, session_date.month, session_date.day, 17, 0,
        tzinfo=ZoneInfo("America/New_York"),
    )
    result = monitor.update_live(
        timestamp=after_hours_timestamp, price=160.5, high=161.0, low=160.0,
        volume=100_000.0, open_price=160.0, session="AFTER_HOURS",
        volume_available=True,
    )

    assert result["stage"] == "READY_FOR_LIVE_MONITORING"
    assert monitor.entry_monitor is existing_entry_monitor
    assert created == []
    scanner.close()


def test_live_entry_monitor_preserves_regular_session_bar_into_after_hours():
    from minervini_v2.analysis.entry_alerts import LiveEntryAlertMonitor
    from minervini_v2.data.market_time import next_trading_day

    history = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    session_date = next_trading_day(history.index[-1].date())
    monitor = LiveEntryAlertMonitor(history, "TEST", setup_type="PULLBACK")

    regular_timestamp = datetime(
        session_date.year, session_date.month, session_date.day, 15, 0,
        tzinfo=ZoneInfo("America/New_York"),
    )
    monitor.update_live(
        timestamp=regular_timestamp,
        price=160.0, high=165.0, low=158.0, volume=1_000_000.0,
        open_price=159.0, session="REGULAR", volume_available=True,
    )

    after_hours_timestamp = datetime(
        session_date.year, session_date.month, session_date.day, 17, 0,
        tzinfo=ZoneInfo("America/New_York"),
    )
    monitor.update_live(
        timestamp=after_hours_timestamp,
        price=163.0, high=164.0, low=160.0, volume=100_000.0,
        open_price=162.0, session="AFTER_HOURS", volume_available=True,
    )

    bar = monitor.current_df.loc[pd.Timestamp(session_date)]
    assert bar["open"] == 159.0
    assert bar["high"] == 165.0
    assert bar["low"] == 158.0
    assert bar["close"] == 163.0
    assert bar["volume"] == 1_000_000.0


def test_yahoo_401_invalid_crumb_retries_and_recovers(monkeypatch):
    import yfinance as yf

    calls = []
    cooldowns = []

    class _FakeTicker:
        def __init__(self, symbol):
            calls.append({"symbol": symbol, "attempt": len(calls) + 1})

        def history(self, **_kwargs):
            if len(calls) < 3:
                raise RuntimeError("401 Invalid Crumb")
            return pd.DataFrame(
                {
                    "Open": [100.0],
                    "High": [102.0],
                    "Low": [99.0],
                    "Close": [101.0],
                    "Volume": [1_000_000.0],
                },
                index=pd.DatetimeIndex(["2026-12-04"]),
            )

    monkeypatch.setattr(yf, "Ticker", _FakeTicker)
    monkeypatch.setattr(yahoo_provider_module, "_wait_for_yahoo_cooldown", lambda: None)
    monkeypatch.setattr(
        yahoo_provider_module,
        "_extend_yahoo_cooldown",
        lambda seconds: cooldowns.append(seconds),
    )

    result = fetch_yahoo("BRK.B", period="1mo")

    assert len(calls) == 3
    assert all(call["symbol"] == "BRK-B" for call in calls)
    assert cooldowns == [30, 60]
    assert result.iloc[-1]["Close"] == 101.0

def test_off_hours_keeps_recalculating_entry_model_when_stage2_temporarily_fails(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    quote_date = frame.index[-1].date()
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner._stock_data["TEST"] = frame
    confirmed_vcp = {
        "is_vcp": True,
        "pattern_state": "BREAKOUT_CONFIRMED",
        "pivot": {"price": 160.0},
        "contractions": [{"low_price": 150.0}],
    }
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "READY_FOR_LIVE_MONITORING",
        "setup_path": "VCP_PATH",
        "stage1": {"available": True},
        "stage2": {"passed": True, "score": 7, "total_criteria": 7},
        "vcp": confirmed_vcp,
        "live_monitor_created": True,
        "live_monitor_subscribed": True,
    }
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    created = {}

    monkeypatch.setattr(
        scanner_module,
        "check_stage2",
        lambda *_args, **_kwargs: {"passed": False, "score": 6, "total_criteria": 7},
    )
    monkeypatch.setattr(
        scanner_module,
        "evaluate_stock",
        lambda **_kwargs: {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": True},
            "stage2": {"passed": False, "score": 6, "total_criteria": 7},
        },
    )

    class _FakeEntryMonitor:
        def update_live(self, **kwargs):
            return SimpleNamespace(
                to_dict=lambda: {
                    "last_price": kwargs["price"],
                    "stop_loss": 150.0,
                    "volume_is_live": True,
                }
            )

    def fake_create_live_monitor(**kwargs):
        created.update(kwargs)
        return _FakeEntryMonitor()

    monkeypatch.setattr(scanner_module, "create_live_monitor", fake_create_live_monitor)

    result = monitor.update_live(
        timestamp=datetime(
            quote_date.year, quote_date.month, quote_date.day, 22, 0,
            tzinfo=ZoneInfo("UTC"),
        ),
        price=159.0,
        high=160.0,
        low=158.0,
        volume=2_100_000.0,
        open_price=159.0,
        session="AFTER_HOURS",
        volume_available=True,
    )

    assert result["stage"] == "STAGE2_FAILED"
    assert result["retained_setup_path"] == "VCP_PATH"
    assert result["latest_alert"]["last_price"] == 159.0
    assert created["setup_type"] == "VCP"
    scanner.results["TEST"] = result
    card = scanner.build_card_for_symbol("TEST")
    assert card["vcp_ok"] is True
    assert card["confirmed"] is False
    scanner.close()

def test_live_monitor_pipeline_result_updates_card_qualification_without_losing_gemini_audit():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "WAITING",
        "setup_path": None,
        "gemini_audit": {"status": "MATCH"},
    }
    scanner.live_monitors["TEST"] = SimpleNamespace(current_df=frame)

    scanner._handle_live_alert(
        "TEST",
        {
            "symbol": "TEST",
            "stage": "READY_FOR_LIVE_MONITORING",
            "setup_path": "VCP_PATH",
            "stage2": {"passed": True, "score": 7},
            "vcp": {"is_vcp": True},
            "pullback": {"resume_signal": False},
            "latest_alert": {"last_price": 125.0, "last_volume": 1_500_000.0},
            "live_monitor_created": True,
            "live_monitor_subscribed": True,
        },
    )

    result = scanner.results["TEST"]
    assert result["stage"] == "READY_FOR_LIVE_MONITORING"
    assert result["setup_path"] == "VCP_PATH"
    assert result["stage2"]["score"] == 7
    assert result["latest_alert"]["last_price"] == 125.0
    assert result["gemini_audit"] == {"status": "MATCH"}

    scanner._handle_live_alert(
        "TEST",
        {"latest_alert": {"last_price": 125.5, "volume_is_live": True}},
    )
    assert scanner.results["TEST"]["stage"] == "READY_FOR_LIVE_MONITORING"
    assert scanner.results["TEST"]["latest_alert"]["last_price"] == 125.5
    scanner.close()

def test_card_uses_completed_daily_close_when_previous_session_quote_is_not_live():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner._stock_data["TEST"] = frame
    scanner.results["TEST"] = {
        "symbol": "TEST",
        "stage": "WAITING",
        "stage1": {"available": True},
        "stage2": {"passed": True, "score": 7, "total_criteria": 7},
        "latest_alert": {
            "last_price": 999.0,
            "last_volume": 9_999_999.0,
            "price_is_live": False,
            "volume_is_live": False,
        },
    }

    card = scanner.build_card_for_symbol("TEST")

    assert card["price_is_live"] is False
    assert card["volume_is_live"] is False
    assert card["price"] == float(frame["close"].iloc[-1])
    assert card["volume"] == float(frame["volume"].iloc[-1])
    assert card["live_quote_received"] is False
    scanner.close()



def test_longbridge_rejects_first_tick_from_previous_session_after_restart(monkeypatch):
    monkeypatch.setattr(
        longbridge_provider_module, "now_et",
        lambda: datetime(2024, 1, 3, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    provider = LongbridgeLiveProvider()
    updates = []

    class FakeMonitor:
        def update_live(self, **kwargs):
            updates.append(kwargs)
            return {"last_price": kwargs["price"]}

    provider.register_monitor("AAPL", FakeMonitor())
    result = provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC")),
            last_done=100.5,
            volume=2500,
        ),
    )

    assert result is None
    assert updates == []
    assert "AAPL.US" not in provider._latest_fields


@pytest.mark.parametrize(
    "path, expected_setup",
    [
        ("VCP_PATH", "VCP"),
        ("PULLBACK_PATH", "PULLBACK"),
    ],
)
def test_either_vcp_or_pullback_can_confirm_without_market_regime_gate(
    monkeypatch, path, expected_setup
):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(516)]))
    monkeypatch.setattr(
        pipeline,
        "check_stage2",
        lambda *_args, **_kwargs: {"passed": True, "status": "STAGE2_CONFIRMED"},
    )
    monkeypatch.setattr(
        pipeline,
        "analyze_vcp",
        lambda *_args, **_kwargs: {
            "is_vcp": path == "VCP_PATH",
            "pattern_state": "VCP_BREAKOUT" if path == "VCP_PATH" else "NO_VCP_DETECTED",
            "pivot": {"price": 110.0},
            "contractions": [{"low_price": 105.0}],
            "conditions": {},
        },
    )
    monkeypatch.setattr(
        pipeline,
        "detect_pullback",
        lambda *_args, **_kwargs: SimpleNamespace(
            resume_signal=path == "PULLBACK_PATH",
            to_dict=lambda: {
                "pullback_active": path == "PULLBACK_PATH",
                "resume_signal": path == "PULLBACK_PATH",
            },
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "calculate_entry_alert",
        lambda **_kwargs: SimpleNamespace(
            to_dict=lambda: {"valid_plan": True},
            valid_plan=True,
            volume_confirmed=False,
            reward_risk=2.0,
            stop_distance_pct=3.0,
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "check_market_regime",
        lambda *_args, **_kwargs: {"market_favorable": False, "regime": "BEARISH"},
    )

    result = pipeline.evaluate_stock(
        symbol="TEST",
        stock_df=frame,
        index_df=frame,
        stage1_override={"available": True},
        stage2_override={"passed": True, "score": 7, "total_criteria": 7},
        market_session="REGULAR",
    )

    assert result["stage"] == "READY_FOR_LIVE_MONITORING"
    assert result["setup_path"] == path
    assert result["preview_setup_type"] == expected_setup
    assert result["market_warning"] is True


def test_longbridge_resets_cached_quote_fields_when_session_changes_same_day(monkeypatch):
    current_time = [
        datetime(2024, 1, 2, 10, 0, tzinfo=ZoneInfo("America/New_York"))
    ]
    monkeypatch.setattr(
        longbridge_provider_module, "now_et", lambda: current_time[0]
    )
    provider = LongbridgeLiveProvider()
    updates = []

    class FakeMonitor:
        def update_live(self, **kwargs):
            updates.append(kwargs)
            return {
                "last_price": kwargs["price"],
                "last_volume": kwargs["volume"],
                "volume_is_live": kwargs["volume_available"],
            }

    provider.register_monitor("AAPL", FakeMonitor())
    regular_quote_time = datetime(2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC"))
    provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=regular_quote_time,
            sequence=10,
            last_done=100.0,
            open=99.0,
            high=101.0,
            low=98.0,
            volume=2_000_000.0,
        ),
    )

    current_time[0] = datetime(
        2024, 1, 2, 16, 6, tzinfo=ZoneInfo("America/New_York")
    )
    after_hours_quote = provider.dispatch_quote(
        "AAPL.US",
        SimpleNamespace(
            timestamp=datetime(2024, 1, 2, 21, 5, tzinfo=ZoneInfo("UTC")),
            sequence=1,
            last_done=100.5,
        ),
    )

    assert after_hours_quote["volume_is_live"] is False
    assert updates[-1]["volume_available"] is False
    assert updates[-1]["volume"] == 0.0
    assert provider._sessions["AAPL.US"] == "AFTER_HOURS"

def test_longbridge_close_clears_all_session_scoped_state():
    provider = LongbridgeLiveProvider()

    class FakeContext:
        def close(self):
            return None

    provider._context = FakeContext()
    provider._subscribed_symbols.add("AAPL.US")
    provider._latest_fields["AAPL.US"] = {"last_done": 100.0}
    provider._session_dates["AAPL.US"] = date(2024, 1, 2)
    provider._sessions["AAPL.US"] = "REGULAR"
    provider._latest_quote_timestamps["AAPL.US"] = datetime(
        2024, 1, 2, 15, 0, tzinfo=ZoneInfo("UTC")
    )
    provider._latest_quote_sequences["AAPL.US"] = 10
    provider._first_quote_logged.add("AAPL.US")
    provider._monitors["AAPL.US"] = object()
    provider._symbol_aliases["AAPL.US"] = "AAPL"

    provider.close()

    assert provider._context is None
    assert provider._subscribed_symbols == set()
    assert provider._latest_fields == {}
    assert provider._session_dates == {}
    assert provider._sessions == {}
    assert provider._latest_quote_timestamps == {}
    assert provider._latest_quote_sequences == {}
    assert provider._first_quote_logged == set()
    assert provider._monitors == {}
    assert provider._symbol_aliases == {}

def test_vcp_swing_confirmation_rejects_non_unique_highs_and_lows():
    from minervini_v2.analysis.vcp import _confirmed_swings

    tied = pd.DataFrame({
        "high": [1.0, 4.0, 5.0, 5.0, 2.0],
        "low": [9.0, 6.0, 5.0, 5.0, 8.0],
    })
    swing_highs, swing_lows = _confirmed_swings(tied, left=2, right=2)
    assert swing_highs == []
    assert swing_lows == []

    unique = pd.DataFrame({
        "high": [1.0, 4.0, 6.0, 4.0, 2.0],
        "low": [9.0, 6.0, 3.0, 6.0, 8.0],
    })
    swing_highs, swing_lows = _confirmed_swings(unique, left=2, right=2)
    assert swing_highs == [2]
    assert swing_lows == [2]

def test_market_session_ends_after_hours_at_5pm_on_early_close_days():
    et = ZoneInfo("America/New_York")
    early_close_day = date(2024, 11, 29)
    assert session_for_time(datetime(2024, 11, 29, 16, 59, tzinfo=et)) == "AFTER_HOURS"
    assert session_for_time(datetime(2024, 11, 29, 17, 0, tzinfo=et)) == "CLOSED"
    assert session_for_time(datetime(2024, 11, 29, 19, 0, tzinfo=et)) == "CLOSED"
    assert is_early_close(early_close_day)

def test_confirmed_setup_path_remains_monitored_after_extended_hours_price_dip():
    from minervini_v2.scanner import _restore_confirmed_setup_for_monitoring

    confirmed = {
        "setup_path": "VCP_PATH",
        "vcp": {"is_vcp": True, "pattern_state": "VCP_BREAKOUT"},
        "pullback": None,
        "setup_candidates": [{"path": "VCP_PATH", "plan_valid": True}],
        "entry_preview": {"status": "In_Buy_Zone"},
    }
    result = {
        "stage": "STAGE2_FAILED",
        "reason": "Live price moved below SMA50.",
        "stage2": {"passed": False},
    }

    assert _restore_confirmed_setup_for_monitoring(
        result, confirmed, "AFTER_HOURS"
    ) is True
    assert result["stage"] == "STAGE2_FAILED"
    assert result["setup_path"] == "VCP_PATH"
    assert result["retained_setup_path"] == "VCP_PATH"
    assert result["retained_setup_reason"]
    assert result["vcp"]["pattern_state"] == "VCP_BREAKOUT"
    assert result["reason"] == "Live price moved below SMA50."

    regular_result = {"stage": "STAGE2_FAILED", "reason": "dip"}
    assert _restore_confirmed_setup_for_monitoring(
        regular_result, confirmed, "REGULAR"
    ) is False
    assert "setup_path" not in regular_result


def test_distribution_day_lookback_must_be_positive_integer():
    from minervini_v2.analysis.market_filter import count_distribution_days

    with pytest.raises(ValueError, match="positive integer"):
        count_distribution_days(None, lookback=0)
    with pytest.raises(ValueError, match="positive integer"):
        count_distribution_days(None, lookback=True)

def test_market_distribution_days_are_unknown_when_history_is_insufficient():
    from minervini_v2.analysis.market_filter import (
        check_market_regime,
        count_distribution_days,
    )

    close = pd.Series(range(100, 125), index=pd.bdate_range("2026-01-01", periods=25))
    short = pd.DataFrame({"close": close, "volume": 1_000_000.0}, index=close.index)

    assert count_distribution_days(short, lookback=25) is None
    status = check_market_regime(short)
    assert status["regime"] == "UNKNOWN"
    assert status["distribution_days"] is None


def test_market_filter_preserves_unknown_schema_for_non_finite_index_data():
    from minervini_v2.analysis.market_filter import check_market_regime

    close = pd.Series(range(100, 360), index=pd.bdate_range("2025-01-01", periods=260))
    index_data = pd.DataFrame({
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close.astype(float),
        "volume": 1_000_000.0,
    })
    index_data.iloc[-1, index_data.columns.get_loc("close")] = np.inf

    status = check_market_regime(index_data)

    assert status["regime"] == "UNKNOWN"
    assert status["distribution_days"] is None
    assert status["follow_through_day_today"] is False
    assert "reasons" in status


def test_market_filter_treats_non_numeric_breadth_as_unavailable():
    from minervini_v2.analysis.market_filter import check_market_regime

    close = pd.Series(range(100, 360), index=pd.date_range("2024-01-01", periods=260, freq="B"))
    index_data = pd.DataFrame({
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": 1_000_000,
    })
    result = check_market_regime(index_data, breadth_pct="not-a-number")
    assert result["breadth_available"] is False
    assert result["breadth_pct"] is None

def test_stale_market_index_snapshot_forces_warning_without_gating_scanner():
    close = pd.Series(range(100, 360), index=pd.date_range("2024-01-01", periods=260, freq="B"))
    index_data = pd.DataFrame({
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": 1_000_000,
    })
    index_data.attrs["data_stale"] = True
    index_data.attrs["stale_sessions"] = 1

    scanner = MinerviniScanner()
    try:
        scanner.index_df = index_data
        scanner._saved_cards["AAPL"] = {"market_filter": {"regime": "OLD"}}
        scanner.results["MSFT"] = {"market_filter": {"regime": "OLD"}}
        status = scanner.refresh_market_filter()
        assert status["data_stale"] is True
        assert status["stale_sessions"] == 1
        assert status["market_favorable"] is False
        assert any("stale" in reason for reason in status["reasons"])
        assert scanner._saved_cards["AAPL"]["market_filter"] == status
        assert scanner.results["MSFT"]["market_filter"] == status
    finally:
        scanner.close()


def test_stage1_rejects_non_finite_ohlcv_values():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(600)]))
    frame.iloc[-1, frame.columns.get_loc("close")] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        find_prior_stage1_base(frame)


def test_optional_stage_diagnostics_cannot_hide_stage2_on_unexpected_errors(monkeypatch):
    import minervini_v2.analysis.pipeline as pipeline

    frame = _ohlcv(pd.Series([100.0 + i * 0.2 for i in range(300)]))
    monkeypatch.setattr(
        pipeline, "evaluate_stage1_accumulation",
        lambda _df: {"available": True, "passed": None},
    )
    monkeypatch.setattr(
        pipeline, "check_stage2",
        lambda _df: {
            "passed": True, "status": "STAGE2_CONFIRMED", "score": 7,
            "total_criteria": 7, "criteria": {}, "reason": "passed",
        },
    )
    monkeypatch.setattr(
        pipeline, "analyze_institutional_accumulation",
        lambda _df: (_ for _ in ()).throw(RuntimeError("volume diagnostic crashed")),
    )
    monkeypatch.setattr(
        pipeline, "analyze_vcp",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("VCP diagnostic crashed")),
    )
    monkeypatch.setattr(
        pipeline, "detect_pullback",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("Pullback diagnostic crashed")),
    )

    result = pipeline.evaluate_stock(
        "TEST", frame, frame, market_session="CLOSED",
        allow_completed_signal_confirmation=True,
    )

    assert result["stage"] == "WAITING"
    assert result["stage2"]["passed"] is True
    assert result["institutional_accumulation"]["status"] == "DIAGNOSTIC_ERROR"
    assert result["vcp"]["pattern_state"] == "DIAGNOSTIC_ERROR"
    assert result["pullback"]["diagnostic_error"] == "Pullback diagnostic crashed"


def test_market_filter_diagnostic_exception_does_not_block_scanner(monkeypatch):
    import minervini_v2.analysis.market_filter as market_filter

    scanner = MinerviniScanner()
    try:
        scanner.index_df = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
        monkeypatch.setattr(
            market_filter, "check_market_regime",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("index calculation failed")),
        )
        status = scanner.refresh_market_filter()
        assert status["market_favorable"] is False
        assert status["warning_only"] is True
        assert status["data_error"] == "index calculation failed"
        assert any("stock qualification continues" in reason for reason in status["reasons"])
    finally:
        scanner.close()


def test_pipeline_runs_all_independent_diagnostics_when_stage2_fails(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    calls = {"vcp": 0, "pullback": 0, "market": 0}
    monkeypatch.setattr(
        pipeline, "evaluate_stage1_accumulation",
        lambda _df: {"available": True, "passed": False, "status": "STAGE1_NOT_QUALIFIED"},
    )
    monkeypatch.setattr(
        pipeline, "check_stage2",
        lambda _df: {
            "passed": False, "status": "STAGE2_NOT_CONFIRMED",
            "score": 5, "total_criteria": 7, "criteria": {},
        },
    )
    monkeypatch.setattr(
        pipeline, "analyze_institutional_accumulation",
        lambda _df: {"qualification_role": "diagnostic_only"},
    )

    def fake_vcp(*_args, **_kwargs):
        calls["vcp"] += 1
        return {"is_vcp": False, "pattern_state": "VCP_FORMING"}

    def fake_pullback(*_args, **_kwargs):
        calls["pullback"] += 1
        return SimpleNamespace(
            resume_signal=False,
            to_dict=lambda: {"pullback_active": True, "resume_signal": False},
        )

    def fake_market(*_args, **_kwargs):
        calls["market"] += 1
        return {"market_favorable": False, "regime": "BEARISH"}

    monkeypatch.setattr(pipeline, "analyze_vcp", fake_vcp)
    monkeypatch.setattr(pipeline, "detect_pullback", fake_pullback)
    monkeypatch.setattr(pipeline, "check_market_regime", fake_market)

    result = pipeline.evaluate_stock("TEST", frame, frame)

    assert result["stage"] == "STAGE2_FAILED"
    assert result["stage2"]["passed"] is False
    assert result["vcp"]["pattern_state"] == "VCP_FORMING"
    assert result["pullback"]["pullback_active"] is True
    assert result["market_filter"]["regime"] == "BEARISH"
    assert result["setup_candidates"] == []
    assert calls == {"vcp": 1, "pullback": 1, "market": 1}


def test_card_marks_insufficient_stage2_history_as_evaluated():
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(100)]))
    scanner = MinerviniScanner()
    try:
        scanner._stock_data["TEST"] = frame
        scanner.results["TEST"] = {
            "symbol": "TEST",
            "stage": "STAGE2_FAILED",
            "stage1": {"available": False, "passed": None},
            "stage2": {
                "passed": False,
                "status": "INSUFFICIENT_DATA",
                "score": None,
                "total_criteria": 7,
                "criteria": {},
            },
            "vcp": {"is_vcp": False, "pattern_state": "INSUFFICIENT_DATA_OR_INVALID"},
            "pullback": {"pullback_active": False, "resume_signal": False},
            "market_filter": {"regime": "UNKNOWN"},
        }
        card = scanner.build_card_for_symbol("TEST")
        assert card["stage2_evaluated"] is True
        assert card["stage2_label"] == "بيانات غير كافية لتصنيف Stage 2"
    finally:
        scanner.close()


def test_vcp_above_pivot_without_volume_confirmation_stays_waiting():
    frame = _vcp_contraction_fixture(breakout=True)
    frame.iloc[-1, frame.columns.get_loc("volume")] = 1.0
    result = analyze_vcp(frame, allow_breakout=True)
    assert result["breakout"]["close_above_pivot"] is True
    assert result["breakout"]["volume_expanding_vs_reference"] is False
    assert result["breakout"]["confirmed"] is False
    assert result["pattern_state"] == "VCP_WAITING_BREAKOUT"
    assert "volume confirmation is still missing" in result["reason"]
    assert vcp_path_passed(result) is False


def test_live_stage2_excludes_same_day_completed_candle_from_prior_window(monkeypatch):
    frame = _ohlcv(pd.Series([100.0 + i * 0.1 for i in range(300)]))
    scanner = MinerviniScanner()
    scanner.index_df = frame
    scanner.results["TEST"] = {
        "stage": "STAGE2_FAILED",
        "stage1": {"available": True},
        "stage2": {"passed": False, "score": 6, "total_criteria": 7},
    }
    scanner._stock_data["TEST"] = frame
    monitor = _WaitingCandidateMonitor(scanner, "TEST", frame)
    captured = []

    monkeypatch.setattr(
        scanner_module,
        "check_stage2",
        lambda data, **kwargs: captured.append(data.copy()) or {
            "passed": False, "score": 6, "total_criteria": 7,
        },
    )
    monkeypatch.setattr(
        scanner_module,
        "evaluate_stock",
        lambda **kwargs: {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": True},
            "stage2": {"passed": False, "score": 6, "total_criteria": 7},
            "vcp": {"is_vcp": False},
            "pullback": {"resume_signal": False},
        },
    )

    last_session = frame.index[-1].date()
    timestamp = datetime(
        last_session.year, last_session.month, last_session.day,
        16, 30, tzinfo=ZoneInfo("America/New_York"),
    )
    monitor.update_live(
        timestamp=timestamp,
        price=130.0,
        high=131.0,
        low=129.0,
        volume=1_000_000.0,
        open_price=129.5,
        session="AFTER_HOURS",
        volume_available=True,
    )

    assert len(captured) == 1
    assert captured[0].index[-1].date() == frame.index[-2].date()
    assert len(captured[0]) == len(frame) - 1
    scanner.close()
