from io import BytesIO
from types import SimpleNamespace

from minervini_v2.server import (
    MAX_REQUEST_BODY_BYTES,
    ScannerAppState,
    _origin_is_allowed,
    _read_json_payload,
)


def _handler(body: bytes, content_length: str | None = None):
    sent = []
    headers = {"Content-Length": content_length or str(len(body))}
    return SimpleNamespace(
        headers=headers,
        rfile=BytesIO(body),
        _send_json=lambda payload, status=200: sent.append((payload, status)),
        sent=sent,
    )


def test_read_json_payload_accepts_small_object():
    handler = _handler(b'{"symbol":"AAPL"}')

    assert _read_json_payload(handler) == {"symbol": "AAPL"}
    assert handler.sent == []


def test_read_json_payload_rejects_oversized_body():
    handler = _handler(b"x" * (MAX_REQUEST_BODY_BYTES + 1))

    assert _read_json_payload(handler) is None
    assert handler.sent[0][1] == 413


def test_read_json_payload_rejects_invalid_json_and_non_object():
    invalid = _handler(b"{")
    assert _read_json_payload(invalid) is None
    assert invalid.sent[0][1] == 400

    non_object = _handler(b"[]")
    assert _read_json_payload(non_object) is None
    assert non_object.sent[0][1] == 400

def test_session_transition_marks_previous_longbridge_tick_non_live():
    import threading

    refreshed = []
    broadcasts = []

    class _FakeScanner:
        results = {
            "AAPL": {
                "latest_alert": {
                    "last_price": 250.0,
                    "last_volume": 2_000_000.0,
                    "price_is_live": True,
                    "volume_is_live": True,
                }
            }
        }

    class _FakeHub:
        def broadcast(self, message):
            broadcasts.append(message)

    state = object.__new__(ScannerAppState)
    state._lock = threading.RLock()
    state._last_session = "REGULAR"
    state._latest_live_quotes = {"AAPL": {"price": 250.0, "volume": 2_000_000.0}}
    state.scanner = _FakeScanner()
    state.ws_hub = _FakeHub()
    state.current_session = lambda: "AFTER_HOURS"
    state._publish_symbol_update = lambda symbol: refreshed.append(symbol)

    state._publish_session_if_changed()

    latest = state.scanner.results["AAPL"]["latest_alert"]
    assert latest["price_is_live"] is False
    assert latest["volume_is_live"] is False
    assert state._latest_live_quotes == {}
    assert refreshed == ["AAPL"]
    assert broadcasts == [{"type": "market_session", "session": "AFTER_HOURS"}]

def test_origin_guard_allows_same_origin_and_rejects_cross_origin():
    same_origin = _handler(b"{}")
    same_origin.headers.update({"Origin": "https://example.com", "Host": "example.com"})
    assert _origin_is_allowed(same_origin) is True

    cross_origin = _handler(b"{}")
    cross_origin.headers.update({"Origin": "https://attacker.example", "Host": "example.com"})
    assert _origin_is_allowed(cross_origin) is False

    malformed = _handler(b"{}")
    malformed.headers.update({"Origin": "not a valid origin", "Host": "example.com"})
    assert _origin_is_allowed(malformed) is False

def test_session_transition_retries_if_scanner_results_change_during_snapshot():
    import threading

    class _FlakyResults(dict):
        fail_once = True

        def items(self):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("dictionary changed size during iteration")
            return super().items()

    refreshed = []
    broadcasts = []

    class _FakeScanner:
        results = _FlakyResults({
            "AAPL": {
                "latest_alert": {
                    "last_price": 250.0,
                    "last_volume": 2_000_000.0,
                    "price_is_live": True,
                    "volume_is_live": True,
                }
            }
        })

    class _FakeHub:
        def broadcast(self, message):
            broadcasts.append(message)

    state = object.__new__(ScannerAppState)
    state._lock = threading.RLock()
    state._last_session = "REGULAR"
    state._latest_live_quotes = {"AAPL": {"price": 250.0}}
    state.scanner = _FakeScanner()
    state.ws_hub = _FakeHub()
    state.current_session = lambda: "AFTER_HOURS"
    state._publish_symbol_update = lambda symbol: refreshed.append(symbol)

    try:
        state._publish_session_if_changed()
    except RuntimeError:
        pass
    else:
        raise AssertionError("the first unstable result snapshot must be retried")

    assert state._last_session == "REGULAR"
    assert state._latest_live_quotes == {"AAPL": {"price": 250.0}}
    assert broadcasts == []

    state._publish_session_if_changed()

    assert state._last_session == "AFTER_HOURS"
    assert state.scanner.results["AAPL"]["latest_alert"]["price_is_live"] is False
    assert state.scanner.results["AAPL"]["latest_alert"]["volume_is_live"] is False
    assert state._latest_live_quotes == {}
    assert refreshed == ["AAPL"]
    assert broadcasts == [{"type": "market_session", "session": "AFTER_HOURS"}]

def test_stale_symbol_service_result_is_ignored_after_reanalysis(monkeypatch):
    import threading

    import minervini_v2.server as server_module

    published = []

    class _FakeFrame:
        def copy(self):
            return self

    class _FakeScanner:
        _card_order = ["AAPL"]
        results = {"AAPL": {"stage": "WAITING"}}
        _stock_data = {"AAPL": _FakeFrame()}

    state = object.__new__(ScannerAppState)
    state._lock = threading.RLock()
    state._symbol_service_generation = {"AAPL": 1}
    state.scanner = _FakeScanner()
    state._publish_symbol_update = lambda symbol: published.append(symbol)

    monkeypatch.setattr(server_module, "gemini_is_configured", lambda: True)
    monkeypatch.setattr(server_module, "telegram_is_configured", lambda: False)

    def _complete_old_audit(_symbol, _frame, _result):
        # A second manual analysis begins while the first Gemini request waits.
        state._symbol_service_generation["AAPL"] = 2
        return {"status": "MATCH", "summary": "Old analysis"}

    monkeypatch.setattr(server_module, "audit_symbol", _complete_old_audit)

    state._run_symbol_services("AAPL", generation=1)

    assert "gemini_audit" not in state.scanner.results["AAPL"]
    assert published == []




def test_global_market_refresh_republishes_every_visible_card():
    state = object.__new__(ScannerAppState)
    state.scanner = SimpleNamespace(
        _card_order=["AAPL", "MSFT", "AAPL"],
        _saved_cards={"NVDA": {}},
        results={"TSLA": {}},
    )
    published = []
    state._publish_symbol_update = lambda symbol: published.append(symbol)

    state._publish_all_symbol_updates()

    assert published == ["AAPL", "MSFT", "NVDA", "TSLA"]
