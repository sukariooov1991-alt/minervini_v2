from __future__ import annotations

from typing import Any
import pandas as pd

from ._core import _normalise_daily, _weekly_bars
from .stage1 import detect_weinstein_stage1
from .stage2 import detect_weinstein_stage2
from .stage3 import detect_weinstein_stage3
from .stage4 import detect_weinstein_stage4


def analyze_weinstein_stages(daily_data: pd.DataFrame, *,
                             market_session: str | None = None) -> dict[str, Any]:
    """Evaluate all four Weinstein stages independently from completed weekly bars.

    This is a diagnostic filter group only. Its output must not affect whether a
    stock is analyzed, displayed as a card, qualified by Minervini or monitored.
    """
    daily = _normalise_daily(daily_data)
    weekly = _weekly_bars(daily, market_session)
    detectors = {
        "STAGE_1": lambda: detect_weinstein_stage1(weekly),
        "STAGE_2": lambda: detect_weinstein_stage2(weekly),
        "STAGE_3": lambda: detect_weinstein_stage3(weekly),
        "STAGE_4": lambda: detect_weinstein_stage4(weekly),
    }
    reports: dict[str, dict[str, Any]] = {}
    for name, detector in detectors.items():
        try:
            reports[name] = detector()
        except Exception as exc:
            reports[name] = {
                "stage": name, "available": False, "is_stage": False,
                "score": None, "threshold": None, "conditions": {},
                "metrics": {}, "reason": str(exc), "error": str(exc),
            }
    available = any(report.get("available") for report in reports.values())
    candidates = [name for name, report in reports.items() if report.get("is_stage")]
    if len(candidates) == 1:
        label, confirmed = candidates[0], True
    elif not available:
        label, confirmed = "UNAVAILABLE", False
    else:
        label, confirmed = "TRANSITION_OR_UNCONFIRMED", False
    return {
        "stage": label,
        "label": {
            "STAGE_1": "Stage 1 — التجميع",
            "STAGE_2": "Stage 2 — الاتجاه الصاعد",
            "STAGE_3": "Stage 3 — التوزيع",
            "STAGE_4": "Stage 4 — الاتجاه الهابط",
            "TRANSITION_OR_UNCONFIRMED": "مرحلة انتقالية / غير مؤكدة",
            "UNAVAILABLE": "بيانات أسبوعية غير كافية",
        }.get(label, label),
        "available": available,
        "is_confirmed": confirmed,
        "confirmed_candidate_count": len(candidates),
        "completed_weekly_bars": int(len(weekly)),
        "as_of_week": weekly.index[-1].date().isoformat() if len(weekly) else None,
        "stage_results": reports,
        "scores_are_probabilities": False,
        "qualification_role": "qualification_gate",
        "reason": (
            "Weinstein Stage 2 is confirmed; the stock may advance to Minervini Trend Template."
            if label == "STAGE_2" and confirmed else
            f"Weinstein {label.replace('_', ' ')} is confirmed; it does not satisfy the Stage 2 entry gate."
            if confirmed else
            "No single Weinstein stage was confirmed; all four detector results remain available for review."
        ),
    }
