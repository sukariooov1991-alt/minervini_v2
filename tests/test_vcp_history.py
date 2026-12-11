import numpy as np
import pandas as pd

import minervini_v2.analysis.vcp as vcp_module


def test_vcp_uses_history_for_up_to_sixty_weeks(monkeypatch):
    close = np.linspace(50.0, 100.0, 350)
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1_000_000.0,
        },
        index=pd.bdate_range("2024-01-02", periods=len(close)),
    )
    observed = {}

    def capture_swings(prior, left=2, right=2):
        observed["bars"] = len(prior)
        return [], []

    monkeypatch.setattr(vcp_module, "_confirmed_swings", capture_swings)
    result = vcp_module.analyze_vcp(frame)

    assert observed["bars"] == 300
    assert result["pattern_state"] == "NO_VCP_DETECTED"
