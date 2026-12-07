from datetime import timedelta

import pandas as pd

from minervini_v2.data import candle_store


def _cached_frame(rows=600):
    index = pd.bdate_range("2024-01-02", periods=rows)
    close = [100.0 + i * 0.1 for i in range(rows)]
    return pd.DataFrame(
        {
            "open": close,
            "high": [value + 1.0 for value in close],
            "low": [value - 1.0 for value in close],
            "close": close,
            "volume": [1_000_000.0] * rows,
        },
        index=index,
    )


def test_current_candle_cache_is_marked_fresh(monkeypatch, tmp_path):
    frame = _cached_frame()
    expected = frame.index[-1].date()
    monkeypatch.setattr(candle_store, "_ensure_cache_version", lambda _path: None)
    monkeypatch.setattr(candle_store, "_load_raw", lambda _symbol, _path: frame)
    monkeypatch.setattr(candle_store, "_latest_completed_session", lambda: expected)
    monkeypatch.setattr(
        candle_store,
        "fetch_ohlcv",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache hit must not fetch")),
    )

    result = candle_store.sync_symbol("TEST", store_dir=str(tmp_path))

    assert len(result) == candle_store.WINDOW_SIZE
    assert result.attrs["data_stale"] is False
    assert result.attrs["stale_sessions"] == 0
    assert result.attrs["expected_latest_session"] == str(expected)


def test_stale_cache_fallback_exposes_age_to_scanner(monkeypatch, tmp_path):
    frame = _cached_frame()
    expected = frame.index[-1].date() + timedelta(days=1)
    monkeypatch.setattr(candle_store, "_ensure_cache_version", lambda _path: None)
    monkeypatch.setattr(candle_store, "_load_raw", lambda _symbol, _path: frame)
    monkeypatch.setattr(candle_store, "_latest_completed_session", lambda: expected)
    monkeypatch.setattr(
        candle_store,
        "_sessions_between",
        lambda start, end: 1 if start < end else 0,
    )
    monkeypatch.setattr(
        candle_store,
        "fetch_ohlcv",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Yahoo unavailable")),
    )

    result = candle_store.sync_symbol("TEST", store_dir=str(tmp_path))

    assert len(result) == candle_store.WINDOW_SIZE
    assert result.attrs["data_stale"] is True
    assert result.attrs["stale_sessions"] == 1
    assert result.attrs["expected_latest_session"] == str(expected)



def test_undersized_current_cache_is_a_same_session_cache_hit(monkeypatch, tmp_path):
    frame = _cached_frame(rows=200)
    expected = frame.index[-1].date()
    monkeypatch.setattr(candle_store, "_ensure_cache_version", lambda _path: None)
    monkeypatch.setattr(candle_store, "_load_raw", lambda _symbol, _path: frame)
    monkeypatch.setattr(candle_store, "_latest_completed_session", lambda: expected)
    monkeypatch.setattr(
        candle_store,
        "fetch_ohlcv",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("a current undersized cache must not fetch again")
        ),
    )

    result = candle_store.sync_symbol("NEWIPO", store_dir=str(tmp_path))

    assert len(result) == 200
    assert result.index[-1].date() == expected
    assert result.attrs["data_stale"] is False


def test_undersized_stale_cache_uses_incremental_yahoo_refresh(monkeypatch, tmp_path):
    frame = _cached_frame(rows=200)
    expected = frame.index[-1].date() + timedelta(days=1)
    fresh = pd.DataFrame(
        {
            "open": [121.0],
            "high": [123.0],
            "low": [120.0],
            "close": [122.0],
            "volume": [1_200_000.0],
        },
        index=pd.DatetimeIndex([expected]),
    )
    requested = {}
    monkeypatch.setattr(candle_store, "_ensure_cache_version", lambda _path: None)
    monkeypatch.setattr(candle_store, "_load_raw", lambda _symbol, _path: frame)
    monkeypatch.setattr(candle_store, "_latest_completed_session", lambda: expected)
    monkeypatch.setattr(candle_store, "_sessions_between", lambda start, end: 1 if start < end else 0)

    def fake_fetch(_symbol, period, **_kwargs):
        requested["period"] = period
        return fresh

    monkeypatch.setattr(candle_store, "fetch_ohlcv", fake_fetch)

    result = candle_store.sync_symbol("NEWIPO", store_dir=str(tmp_path))

    assert requested["period"] == "1mo"
    assert len(result) == 201
    assert result.index[-1].date() == expected
    assert result.attrs["stale_sessions"] == 0
