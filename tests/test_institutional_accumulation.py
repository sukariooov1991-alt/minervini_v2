import unittest

import pandas as pd

from minervini_v2.analysis.institutional_accumulation import (
    analyze_institutional_accumulation,
)


class InstitutionalAccumulationTests(unittest.TestCase):
    def test_up_volume_dominance_is_reported_as_diagnostic(self):
        index = pd.date_range("2025-01-01", periods=160, freq="B")
        frame = pd.DataFrame(
            {
                "Close": [100.0 + i for i in range(160)],
                "Volume": [1000.0 + i * 20 for i in range(160)],
            },
            index=index,
        )

        result = analyze_institutional_accumulation(frame)

        self.assertEqual(result["status"], "FAVORABLE")
        self.assertGreater(
            result["daily"]["up_volume_days"],
            result["daily"]["down_volume_days"],
        )
        self.assertEqual(result["qualification_role"], "diagnostic_only")

    def test_insufficient_history_is_reported_cleanly(self):
        index = pd.date_range("2025-01-01", periods=20, freq="B")
        frame = pd.DataFrame(
            {"close": [100.0] * 20, "volume": [1000.0] * 20},
            index=index,
        )

        result = analyze_institutional_accumulation(frame)

        self.assertEqual(result["status"], "INSUFFICIENT_DATA")
        self.assertEqual(result["qualification_role"], "diagnostic_only")


if __name__ == "__main__":
    unittest.main()
