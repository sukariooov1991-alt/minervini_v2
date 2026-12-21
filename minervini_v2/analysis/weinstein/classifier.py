from __future__ import annotations

from typing import Any
import pandas as pd

from ._core import _normalise_daily, _weekly_bars, _validate_threshold
from .stage1 import detect_weinstein_stage1
from .stage2 import detect_weinstein_stage2
from .stage3 import detect_weinstein_stage3
from .stage4 import detect_weinstein_stage4


STAGE_LABELS = {
    "STAGE_1": "Stage 1 — بناء القاعدة",
    "STAGE_2": "Stage 2 — الاتجاه الصاعد",
    "STAGE_3": "Stage 3 — منطقة القمة والتوزيع",
    "STAGE_4": "Stage 4 — الاتجاه الهابط",
    "UNAVAILABLE": "بيانات أسبوعية غير كافية",
}


def analyze_weinstein_stages(
    daily_data: pd.DataFrame,
    *,
    market_session: str | None = None,
    benchmark_data: pd.DataFrame | None = None,
    minimum_score: float | None = None,
) -> dict[str, Any]:
    """Diagnose all four Weinstein stages from completed weekly bars.

    A single confirmed Stage 2 is the only route to Minervini Trend Template.
    A provisional or conflicting stage is diagnostic only and cannot open
    that gate. The detector scores are heuristics, never probabilities.
    """
    threshold_kwargs = {}
    if minimum_score is not None:
        threshold_kwargs["threshold"] = _validate_threshold(minimum_score)

    daily = _normalise_daily(daily_data)
    weekly = _weekly_bars(daily, market_session)
    market_rs_value = None
    benchmark_error = None
    if benchmark_data is not None:
        try:
            benchmark_daily = _normalise_daily(benchmark_data)
            benchmark_weekly = _weekly_bars(benchmark_daily, market_session)
            aligned = pd.concat(
                [
                    weekly["Close"].rename("stock"),
                    benchmark_weekly["Close"].rename("benchmark"),
                ],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) >= 52:
                relative_ratio = aligned["stock"] / aligned["benchmark"]
                relative_average = relative_ratio.rolling(52, min_periods=52).mean()
                mansfield = ((relative_ratio / relative_average) - 1.0) * 100.0
                valid_mansfield = mansfield.dropna()
                if not valid_mansfield.empty:
                    market_rs_value = float(valid_mansfield.iloc[-1])
        except Exception as exc:
            # Relative strength is supporting context only; a benchmark
            # formatting/data issue must never block the four stage reports.
            benchmark_error = str(exc)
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
                "stage": name,
                "available": False,
                "is_stage": False,
                "score": None,
                "threshold": None,
                "conditions": {},
                "metrics": {},
                "reason": str(exc),
                "error": str(exc),
            }

    available = any(report.get("available") for report in reports.values())
    candidates = [
        name for name, report in reports.items()
        if report.get("available") and report.get("is_stage") is True
    ]
    scored = [
        (
            name,
            float(report["score"]),
            float(report["score"]) / float(report["threshold"]),
        )
        for name, report in reports.items()
        if report.get("available")
        and report.get("score") is not None
        and report.get("threshold") not in (None, 0)
    ]
    ranked = sorted(scored, key=lambda item: item[2], reverse=True)
    top_name = ranked[0][0] if ranked else None
    top_score = ranked[0][1] if ranked else None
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
        label = candidates[0]
        stage2_report = reports.get("STAGE_2") or {}
        stage2_slope = (stage2_report.get("metrics") or {}).get("ma30_slope_13w_pct")
        stage2_transition_ambiguous = (
            label == "STAGE_2"
            and any(
                not (reports.get(stage_name) or {}).get("available")
                for stage_name in ("STAGE_1", "STAGE_3")
            )
            and stage2_slope is not None
            and 0 < float(stage2_slope) <= 3.5
        )
        if stage2_transition_ambiguous:
            # Stage 1 and Stage 3 both use a flat 30-week average. If either
            # detector lacks enough history and the Stage 2 average is still
            # inside that flat zone, a rising-but-flat average is not enough
            # evidence to open the Trend Template gate.
            confirmed = False
            classification_status = "PROVISIONAL"
            diagnosis_reason = (
                "Stage 2 fits the available data, but the 30-week average "
                "slope remains inside the Stage 1/Stage 3 flat zone while "
                "one of those stage detectors is unavailable. More weekly "
                "history is required before opening the Stage 2 gate."
            )
        else:
            confirmed = True
            classification_status = "CONFIRMED"
            diagnosis_reason = f"{label.replace('_', ' ')} is the unique confirmed stage."
    elif len(candidates) > 1:
        # Do not arbitrarily choose between multiple fully qualifying stages.
        # Keep a provisional best-fit label for display, but explicitly surface
        # the conflict and prohibit qualification-gate advancement.
        label = top_name or "UNAVAILABLE"
        confirmed = False
        classification_status = "CONFLICTED"
        diagnosis_reason = (
            "More than one stage detector qualified. The displayed stage is "
            "provisional only; review the conflicting stage evidence."
        )
    elif not available or top_name is None:
        label = "UNAVAILABLE"
        confirmed = False
        classification_status = "UNAVAILABLE"
        diagnosis_reason = (
            "Weekly data is insufficient or invalid for a defensible stage diagnosis."
        )
    else:
        # Best-fit stage is a diagnostic hint, not an assertion that the stock
        # has entered that stage. It never qualifies the stock for Stage 2.
        label = top_name
        confirmed = False
        classification_status = "PROVISIONAL"
        diagnosis_reason = (
            f"{label.replace('_', ' ')} is the closest configured diagnostic fit, "
            "but its required structure is not fully confirmed."
        )

    stage2_metrics = reports.get("STAGE_2", {}).get("metrics")
    if isinstance(stage2_metrics, dict):
        stage2_metrics.update({
            "market_rs_mansfield_pct": (
                round(market_rs_value, 4) if market_rs_value is not None else None
            ),
            "market_rs_positive": (
                market_rs_value > 0 if market_rs_value is not None else None
            ),
            "market_rs_available": market_rs_value is not None,
        })

    return {
        "stage": label,
        "label": STAGE_LABELS.get(label, label),
        "available": available,
        "is_confirmed": confirmed,
        "classification_status": classification_status,
        "confirmed_candidate_count": len(candidates),
        "top_scoring_detector": top_name,
        "top_detector_score": top_score,
        "top_stage_fit_ratio_diagnostic_only": (
            round(ranked[0][2], 4) if ranked else None
        ),
        "runner_up_score": runner_score,
        "score_margin_diagnostic_only": score_margin,
        "fit_ratio_margin_diagnostic_only": fit_ratio_margin,
        "minimum_score_override": threshold_kwargs.get("threshold"),
        "completed_weekly_bars": int(len(weekly)),
        "as_of_week": weekly.index[-1].date().isoformat() if len(weekly) else None,
        "market_relative_strength": {
            "available": market_rs_value is not None,
            "mansfield_pct": (
                round(market_rs_value, 4) if market_rs_value is not None else None
            ),
            "positive": market_rs_value > 0 if market_rs_value is not None else None,
            "qualification_role": "diagnostic_only",
            "benchmark_error": benchmark_error,
        },
        "stage_results": reports,
        "scores_are_probabilities": False,
        "thresholds_are_source_rules": False,
        "qualification_role": "qualification_gate",
        "stage2_gate_passed": label == "STAGE_2" and confirmed,
        "reason": (
            "Weinstein Stage 2 is uniquely confirmed; the stock may advance "
            "to Minervini Trend Template."
            if label == "STAGE_2" and confirmed else diagnosis_reason
        ),
    }
