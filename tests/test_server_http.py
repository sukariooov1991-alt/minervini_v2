from io import BytesIO
from types import SimpleNamespace

from minervini_v2.server import MAX_REQUEST_BODY_BYTES, _read_json_payload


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
