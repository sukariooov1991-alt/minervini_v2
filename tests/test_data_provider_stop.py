import unittest
from concurrent.futures import Future
from unittest.mock import patch

from minervini_v2.data.data_provider import fetch_many


class _FakePool:
    instance = None

    def __init__(self, max_workers):
        self.futures = []
        self.shutdown_args = None
        _FakePool.instance = self

    def submit(self, fn, symbol):
        future = Future()
        self.futures.append(future)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.shutdown_args = (wait, cancel_futures)


class FetchManyStopTests(unittest.TestCase):
    def test_stop_does_not_wait_for_in_flight_downloads(self):
        with patch("minervini_v2.data.data_provider.ThreadPoolExecutor", _FakePool):
            result = fetch_many(
                ["AAA", "BBB"],
                stop_callback=lambda: True,
            )

        self.assertEqual(result, {})
        self.assertEqual(_FakePool.instance.shutdown_args, (False, True))
        self.assertTrue(all(future.cancelled() for future in _FakePool.instance.futures))


if __name__ == "__main__":
    unittest.main()
