import pandas as pd
import pytest
import yfinance as yf

import minervini_v2.data.yahoo_provider as yahoo_provider


def _history_frame():
    return pd.DataFrame(
        {
            "Open": [100.0],
            "High": [102.0],
            "Low": [99.0],
            "Close": [101.0],
            "Volume": [1_000_000],
        },
        index=pd.DatetimeIndex(["2026-12-10"]),
    )


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("BRK.B", "BRK-B"),
        ("BRK.B.US", "BRK-B"),
        ("BF.B", "BF-B"),
        ("AAPL.US", "AAPL"),
        ("VOD.L", "VOD.L"),
        ("SHOP.TO", "SHOP.TO"),
        ("^GSPC", "^GSPC"),
    ],
)
def test_yahoo_symbol_normalization(symbol, expected):
    assert yahoo_provider._yahoo_symbol(symbol) == expected


def test_flatten_yahoo_multiindex_columns_for_requested_symbol():
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["BRK-B"]]
    )
    frame = pd.DataFrame(
        [[100.0, 102.0, 99.0, 101.0, 1_000_000]],
        columns=columns,
        index=pd.DatetimeIndex(["2026-12-10"]),
    )

    result = yahoo_provider._flatten_yahoo_columns(frame, "BRK.B.US")

    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert result.iloc[0]["Close"] == 101.0


def test_yahoo_401_crumb_error_retries_with_shared_cooldown(monkeypatch):
    calls = []
    delays = []

    class FakeTicker:
        def __init__(self, symbol):
            calls.append(symbol)
            self.attempt = len(calls)

        def history(self, **_kwargs):
            if self.attempt < 3:
                raise RuntimeError("401 Invalid Crumb")
            return _history_frame()

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr(yahoo_provider, "_wait_for_yahoo_cooldown", lambda: None)
    monkeypatch.setattr(yahoo_provider, "_extend_yahoo_cooldown", delays.append)

    result = yahoo_provider.fetch_yahoo("BRK.B.US")

    assert len(result) == 1
    assert calls == ["BRK-B", "BRK-B", "BRK-B"]
    assert delays == [30, 60]


def test_yahoo_rate_limit_uses_exponential_shared_cooldown(monkeypatch):
    calls = []
    delays = []

    class FakeTicker:
        def __init__(self, symbol):
            calls.append(symbol)

        def history(self, **_kwargs):
            raise RuntimeError("Too Many Requests: rate limited")

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr(yahoo_provider, "_wait_for_yahoo_cooldown", lambda: None)
    monkeypatch.setattr(yahoo_provider, "_extend_yahoo_cooldown", delays.append)

    with pytest.raises(ValueError, match="after 4 attempts"):
        yahoo_provider.fetch_yahoo("AAPL")

    assert len(calls) == 4
    assert delays == [30, 60, 120]
