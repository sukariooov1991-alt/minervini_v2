"""Minervini quarterly reported-EPS qualification; no revenue gate."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _eps_yoy_growth(current: float, prior_year: float) -> float | None:
    """Calculate EPS improvement without misreading a negative comparison base."""
    if prior_year > 0:
        return (current / prior_year - 1.0) * 100.0
    if prior_year < 0 and current > 0:
        return (current - prior_year) / abs(prior_year) * 100.0
    # A zero base has no meaningful percentage growth; a still-negative
    # current EPS is not a profitable turnaround for this screening gate.
    return None



def evaluate_eps_growth(
    quarterly_data: pd.DataFrame,
    *,
    min_eps_yoy_growth_pct: float = 20.0,
    as_of_date: str | pd.Timestamp | None = None,
    max_report_age_days: int = 150,
) -> dict[str, Any]:
    """Evaluate the reported quarterly EPS growth gate without requiring revenue data."""
    if not isinstance(quarterly_data, pd.DataFrame):
        raise TypeError("quarterly_data must be a pandas DataFrame")
    required = {"period", "eps", "reported_at"}
    if not required.issubset(quarterly_data.columns):
        raise ValueError(f"quarterly EPS data must contain columns: {sorted(required)}")
    if isinstance(max_report_age_days, bool) or not isinstance(max_report_age_days, int) or max_report_age_days < 1:
        raise ValueError("max_report_age_days must be a positive integer")
    if isinstance(min_eps_yoy_growth_pct, bool) or not np.isfinite(float(min_eps_yoy_growth_pct)) or float(min_eps_yoy_growth_pct) < 0:
        raise ValueError("min_eps_yoy_growth_pct must be a finite non-negative number")
    if len(quarterly_data) < 5:
        raise ValueError("at least 5 quarterly EPS observations are required")

    q = quarterly_data.loc[:, ["period", "eps", "reported_at"]].copy()
    for column in ("period", "reported_at"):
        q[column] = pd.to_datetime(q[column], errors="coerce", utc=True).dt.tz_convert(None)
    q["eps"] = pd.to_numeric(q["eps"], errors="coerce")
    if q[["period", "eps"]].isna().any().any():
        raise ValueError("quarterly EPS periods or values are missing")
    if not np.isfinite(q["eps"].to_numpy(dtype=float)).all():
        raise ValueError("quarterly EPS data contains non-finite values")
    q = q.sort_values("period").reset_index(drop=True)
    if q["period"].duplicated().any():
        raise ValueError("quarterly EPS periods must be unique")
    gaps = q["period"].diff().dropna().dt.days
    if not gaps.between(70, 110).all():
        raise ValueError("quarterly EPS observations must be 70-110 days apart")
    yoy_days = (q["period"].iloc[-1] - q["period"].iloc[-5]).days
    if not 330 <= yoy_days <= 400:
        raise ValueError("latest and year-ago fiscal EPS quarters are not comparable")

    reference = pd.Timestamp(as_of_date) if as_of_date is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    if reference.tzinfo is not None:
        reference = reference.tz_convert(None)
    reference = reference.normalize()
    reports = q["reported_at"].dt.normalize()
    invalid = reports.notna() & (
        (reports < q["period"].dt.normalize()) | (reports > reference)
    )
    if invalid.any():
        raise ValueError("reported_at contains an invalid or future report date")
    latest_report = reports.iloc[-1]
    if pd.isna(latest_report):
        raise ValueError("actual latest EPS release date is unavailable; report freshness cannot be verified")
    age = int((reference - latest_report).days)
    if age < 0 or age > max_report_age_days:
        raise ValueError(f"latest quarterly EPS report is stale or future-dated: {age} days")

    eps_base = float(q["eps"].iloc[-5])
    eps_now = float(q["eps"].iloc[-1])
    growth = _eps_yoy_growth(eps_now, eps_base)
    turnaround = eps_base < 0 and eps_now > 0
    required_growth = max(float(min_eps_yoy_growth_pct), 100.0) if turnaround else float(min_eps_yoy_growth_pct)
    passed = growth is not None and eps_now > 0 and growth >= required_growth
    conditions = {"quarterly_eps_yoy_growth_meets_threshold": bool(passed)}
    return {
        "stage": "MINERVINI_EPS_GROWTH",
        "available": True,
        "passed": bool(passed),
        "status": "PASSED" if passed else "FAILED",
        "score": 100.0 if passed else 0.0,
        "total_criteria": 1,
        "conditions": conditions,
        "metrics": {
            "latest_quarter": q["period"].iloc[-1].date().isoformat(),
            "latest_report_date": latest_report.date().isoformat(),
            "latest_report_age_days": age,
            "eps_yoy_growth_pct": growth,
            "eps_growth_required_pct": required_growth,
            "eps_growth_is_turnaround": turnaround,
            "min_eps_yoy_growth_pct": float(min_eps_yoy_growth_pct),
        },
        "reason": "Quarterly EPS growth passed." if passed else "Quarterly EPS growth did not meet the configured screening threshold.",
        "qualification_role": "qualification_gate",
    }


