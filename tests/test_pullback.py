import unittest

import pandas as pd

from minervini_v2.analysis.pullback import detect_pullback, filter_pullbacks


def make_pullback_frame(current_volume=1500.0):
    index = pd.date_range("2026-01-01", periods=60, freq="B")
    frame = pd.DataFrame(
        {
            "open": [99.8] * 60,
            "high": [100.5] * 60,
            "low": [99.5] * 60,
            "close": [100.0] * 60,
            "volume": [1000.0] * 60,
        },
        index=index,
    )
    frame.iloc[-10, frame.columns.get_loc("high")] = 110.0
    frame.iloc[-4:-1, frame.columns.get_loc("volume")] = 700.0
    frame.iloc[-1, frame.columns.get_loc("open")] = 100.0
    frame.iloc[-1, frame.columns.get_loc("high")] = 101.2
    frame.iloc[-1, frame.columns.get_loc("low")] = 98.5
    frame.iloc[-1, frame.columns.get_loc("close")] = 101.0
    frame.iloc[-1, frame.columns.get_loc("volume")] = current_volume
    return frame


class PullbackReferenceTests(unittest.TestCase):
    def test_all_five_reference_conditions_pass(self):
        result = detect_pullback(make_pullback_frame())
        self.assertTrue(result.pullback_active)
        self.assertTrue(result.resume_signal)
        self.assertTrue(result.pullback_volume_contraction)
        self.assertTrue(result.resume_volume_expansion)
        self.assertFalse(hasattr(result, "reclaimed_ma"))
        self.assertNotIn("atr_contracted", result.to_dict())
        self.assertNotIn("support_zone_low", result.to_dict())
        self.assertIn(result.reference_ma, {"EMA_21", "SMA_50"})
        self.assertEqual(filter_pullbacks({"TEST": make_pullback_frame()}), ["TEST"])

    def test_resume_fails_without_1_4x_volume(self):
        result = detect_pullback(make_pullback_frame(current_volume=1300.0))
        self.assertTrue(result.pullback_active)
        self.assertFalse(result.resume_signal)
        self.assertFalse(result.resume_volume_expansion)
        self.assertEqual(filter_pullbacks({"TEST": make_pullback_frame(1300.0)}), [])

    def test_extended_session_does_not_confirm_pullback_resume(self):
        result = detect_pullback(
            make_pullback_frame(),
            allow_resume=False,
        )
        self.assertTrue(result.pullback_active)
        self.assertFalse(result.resume_signal)
        self.assertIn("deferred until the regular US session", result.resume_reason)

    def test_invalid_custom_lookback_windows_are_rejected(self):
        frame = make_pullback_frame()
        with self.assertRaises(ValueError):
            detect_pullback(frame, pullback_lookback=100)
        with self.assertRaises(ValueError):
            detect_pullback(frame, volume_lookback=100)
        with self.assertRaises(ValueError):
            detect_pullback(frame, pullback_volume_window=60, volume_lookback=50)
        with self.assertRaises(ValueError):
            detect_pullback(frame, resume_volume_threshold=0)

    def test_insufficient_history_is_rejected(self):
        with self.assertRaises(ValueError):
            detect_pullback(make_pullback_frame().tail(50))


if __name__ == "__main__":
    unittest.main()
