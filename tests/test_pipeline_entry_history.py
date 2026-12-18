import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from minervini_v2.analysis.pipeline import _setup_entry_candidates


class PipelineEntryHistoryTests(unittest.TestCase):
    def test_live_entry_preview_uses_completed_history_for_indicators(self):
        dates = pd.bdate_range("2026-01-02", periods=60)
        completed = pd.DataFrame(
            {
                "open": [50.0] * 60,
                "high": [51.0] * 60,
                "low": [49.0] * 60,
                "close": [50.0] * 60,
                "volume": [100_000.0] * 60,
            },
            index=dates,
        )
        live = completed.copy()
        live.loc[live.index[-1], "close"] = 55.0
        alert = SimpleNamespace(
            to_dict=lambda: {"valid_plan": True},
            valid_plan=True,
            volume_confirmed=True,
            reward_risk=2.0,
            stop_distance_pct=3.0,
        )
        vcp = {
            "is_vcp": True,
            "contractions": [{"low_price": 48.0}],
            "pivot": {"price": 52.0},
        }
        with patch(
            "minervini_v2.analysis.pipeline.calculate_entry_alert",
            return_value=alert,
        ) as mocked:
            candidates = _setup_entry_candidates(
                "TEST",
                live,
                vcp,
                {"resume_signal": False},
                indicator_df=completed,
            )

        self.assertEqual(len(candidates), 1)
        self.assertIs(mocked.call_args.kwargs["df"], live)
        self.assertIs(mocked.call_args.kwargs["indicator_df"], completed)


if __name__ == "__main__":
    unittest.main()
