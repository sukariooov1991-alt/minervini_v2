from __future__ import annotations

from typing import Any
import pandas as pd

from ._core import _normalise_daily, _weekly_bars, _validate_threshold
from .stage1 import detect_weinstein_stage1
from .stage2 import detect_weinstein_stage2
from .stage3 import detect_weinstein_stage3
from .stage4 import detect_weinstein_stage4


def analyze_weinstein_stages(
    daily_data: pd.DataFrame,
    *,
    market_session: str | None = None,
    minimum_score: float | None = None,
) -> dict[str, Any]:
    """Classify Weinstein's four stages from completed weekly bars.

    A unique Weinstein Stage 2 is the first qualification gate before the
    separate Minervini Trend Template. Other stage reports remain visible
    diagnostics and never remove a stock card.
    """
    threshold_kwargs = {}
    if minimum_score is not None:
        threshold_kwargs["threshold"] = _validate_threshold(minimum_score)
    daily = _normalise_daily(daily_data)
    weekly = _weekly_bars(daily, market_session)
    detectors = {
        "STAGE_1": lambda: detect_weinstein_stage1(weekly, **threshold_kwargs),
        "STAGE_2": lambda: detect_weinstein_stage2(weekly, **threshold_kwargs),
        "STAGE_3": lambda: detect_weinstein_stage3(weekly, **threshold_kwargs),
        "STAGE_4": lambda: detect_weinstein_stage4(weekly, **threshold_kwargs),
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
    scored = [
        (
            name,
            float(report["score"]),
            float(report["score"]) / float(report["threshold"])
            if report.get("threshold") not in (None, 0) else None,
        )
        for name, report in reports.items()
        if report.get("available")
        and report.get("score") is not None
        and report.get("threshold") is not None
    ]
    ranked = sorted(
        (item for item in scored if item[2] is not None),
        key=lambda item: item[2],
        reverse=True,
    )
    top_name = ranked[0][0] if ranked else None
    top_score = ranked[0][1] if ranked else None
    top_fit_ratio = round(ranked[0][2], 4) if ranked else None
    runner_score = ranked[1][1] if len(ranked) > 1 else None
    score_margin = (
        round(top_score - runner_score, 2)
        if top_score is not None and runner_score is not None else None
    )
    fit_ratio_margin = (
        round(ranked[0][2] - ranked[1][2], 4)
        if len(ranked) > 1 else None
    )

    if len(candidates) == 1:
        label, confirmed = candidates[0], True
        classification_status = "CONFIRMED"
    elif not available:
        label, confirmed = "UNAVAILABLE", False
        classification_status = "UNAVAILABLE"
    elif top_name is not None:
        # Always report the closest of the four stages when usable weekly
        # evidence exists. This is a provisional diagnosis, never a gate pass.
        label, confirmed = top_name, False
        classification_status = "PROVISIONAL"
    else:
        label, confirmed = "UNAVAILABLE", False
        classification_status = "UNAVAILABLE"
    return {
        "stage": label,
        "label": {
            "STAGE_1": "Stage 1 — التجميع",
            "STAGE_2": "Stage 2 — الاتجاه الصاعد",
            "STAGE_3": "Stage 3 — التوزيع",
            "STAGE_4": "Stage 4 — الاتجاه الهابط",
            "UNAVAILABLE": "بيانات أسبوعية غير كافية",
        }.get(label, label),
        "available": available,
        "is_confirmed": confirmed,
        "classification_status": classification_status,
        "confirmed_candidate_count": len(candidates),
        "top_scoring_detector": top_name,
        "top_detector_score": top_score,
        "runner_up_score": runner_score,
        "score_margin_diagnostic_only": score_margin,
        "top_stage_fit_ratio_diagnostic_only": top_fit_ratio,
        "fit_ratio_margin_diagnostic_only": fit_ratio_margin,
        "minimum_score_override": threshold_kwargs.get("threshold"),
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
            (
                f"Weinstein {label.replace('_', ' ')} is the closest provisional classification; "
                "review its conditions before treating it as confirmed."
            )
            if classification_status == "PROVISIONAL" else
            "Weekly data is insufficient to classify the stock; all four detector results remain available."
        ),
    }
