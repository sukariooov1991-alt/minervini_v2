import threading
import time
import unittest

from minervini_v2.server import WebSocketHub


class SlowSocket:
    def __init__(self):
        self.send_started = threading.Event()
        self.release_send = threading.Event()
        self.closed = False
        self.sent_frames = []

    def sendall(self, payload):
        self.sent_frames.append(payload)
        self.send_started.set()
        self.release_send.wait(timeout=2)
        if self.closed:
            raise OSError("socket closed")

    def shutdown(self, how):
        self.closed = True
        self.release_send.set()

    def close(self):
        self.closed = True
        self.release_send.set()


class WebSocketHubTests(unittest.TestCase):
    def test_broadcast_does_not_wait_for_slow_socket_send(self):
        hub = WebSocketHub()
        conn = SlowSocket()
        hub.register(conn)
        try:
            hub.broadcast({"type": "first"})
            self.assertTrue(conn.send_started.wait(timeout=1))

            started = time.perf_counter()
            hub.broadcast({"type": "second"})
            elapsed = time.perf_counter() - started

            self.assertLess(elapsed, 0.1)
        finally:
            conn.release_send.set()
            hub.close_all()

    def test_initial_snapshot_and_live_quotes_are_queued_before_broadcasts(self):
        hub = WebSocketHub()
        conn = SlowSocket()
        snapshot = WebSocketHub._encode_text_frame('{"type":"snapshot"}')
        quote = WebSocketHub._encode_text_frame('{"type":"live_quote","price":12.5}')
        hub.register(conn, initial_frames=[snapshot, quote])
        try:
            # The writer consumes the first frame asynchronously. Hold its
            # sendall call so the test can verify the in-flight snapshot and
            # inspect the remaining FIFO queue without racing the writer.
            self.assertTrue(conn.send_started.wait(timeout=1))
            self.assertEqual(conn.sent_frames[0], snapshot)

            with hub._lock:
                outbox = hub._outboxes[conn]
            update = WebSocketHub._encode_text_frame('{"type": "card_update"}')
            hub.broadcast({"type": "card_update"})

            self.assertEqual(outbox.get_nowait(), quote)
            self.assertEqual(outbox.get_nowait(), update)
        finally:
            conn.release_send.set()
            hub.close_all()


if __name__ == "__main__":
    unittest.main()
