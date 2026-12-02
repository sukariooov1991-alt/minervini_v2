import threading
import time
import unittest

from minervini_v2.server import WebSocketHub


class SlowSocket:
    def __init__(self):
        self.send_started = threading.Event()
        self.release_send = threading.Event()
        self.closed = False

    def sendall(self, payload):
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


if __name__ == "__main__":
    unittest.main()
