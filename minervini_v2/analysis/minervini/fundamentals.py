"""Fundamental growth and earnings-quality checks based on Mark Minervini's framework.

Numeric cutoffs in this module are explicit scanner heuristics, not thresholds
claimed as universal rules by Minervini. Sales growth, EPS growth, annual
earnings and margin/quality evidence are kept distinct in the result.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _growth(current: float, prior: float) -> float | None:
    if prior > 0:
        return (current / prior - 1.0) * 100.0
    if prior < 0 and current > 0:
        return (current - prior) / abs(prior) * 100.0
    return None


def _acceleration(values: list[float | None]) -> bool | None:
    """True when three consecutive YoY growth observations accelerate."""
    valid = [value for value in values if value is not None and np.isfinite(value)]
    if len(valid) < 3:
        return None
    return valid[-1] > valid[-2] > valid[-3]


def _increasing(values: list[float | None]) -> bool | None:
    valid = [value for value in values if value is not None and np.isfinite(value)]
    if len(valid) < 3:
        return None
    return valid[-1] > valid[-2] > valid[-3]


def _finite(value: Any) -> bool:
    try:
        return value is not None and np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def evaluate_eps_growth(
    quarterly_data: pd.DataFrame,
    *,
    min_eps_yoy_growth_pct: float = 20.0,
    min_revenue_yoy_growth_pct: float = 0.0,
    as_of_date: str | pd.Timestamp | None = None,
    max_report_age_days: int = 150,
) -> dict[str, Any]:
    """Evaluate quarterly EPS supported by sales, annual earnings and quality context."""
    if not isinstance(quarterly_data, pd.DataFrame):
        raise TypeError("quarterly_data must be a pandas DataFrame")
    required = {"period", "eps", "revenue", "reported_at"}
    if not required.issubset(quarterly_data.columns):
        raise ValueError(f"quarterly fundamentals must contain columns: {sorted(required)}")
    for name, value in (
        ("max_report_age_days", max_report_age_days),
        ("min_eps_yoy_growth_pct", min_eps_yoy_growth_pct),
        ("min_revenue_yoy_growth_pct", min_revenue_yoy_growth_pct),
    ):
        if isinstance(value, bool) or not _finite(value) or float(value) < (1 if name == "max_report_age_days" else 0):
            raise ValueError(f"{name} must be a finite non-negative value")
    if int(max_report_age_days) != max_report_age_days:
        raise ValueError("max_report_age_days must be an integer")

    q = quarterly_data.copy()
    for column in ("period", "reported_at"):
        q[column] = pd.to_datetime(q[column], errors="coerce", utc=True).dt.tz_convert(None)
    for column in ("eps", "revenue", "net_income", "gross_profit", "operating_income"):
        if column in q:
            q[column] = pd.to_numeric(q[column], errors="coerce")
    q = q.dropna(subset=["period", "eps", "revenue"]).sort_values("period").reset_index(drop=True)
    if len(q) < 5:
        raise ValueError("at least 5 quarterly EPS and revenue observations are required for YoY comparison")
    if q["period"].duplicated().any():
        raise ValueError("quarterly fiscal periods must be unique")
    if not q["eps"].map(_finite).all() or not q["revenue"].map(_finite).all():
        raise ValueError("quarterly EPS or revenue contains non-finite values")
    gaps = q["period"].diff().dropna().dt.days
    if not gaps.between(70, 110).all():
        raise ValueError("quarterly observations must be 70-110 days apart")
    if not 330 <= (q["period"].iloc[-1] - q["period"].iloc[-5]).days <= 400:
        raise ValueError("latest and year-ago fiscal quarters are not comparable")

    reference = pd.Timestamp(as_of_date) if as_of_date is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    if reference.tzinfo is not None:
        reference = reference.tz_convert(None)
    reference = reference.normalize()
    reports = q["reported_at"].dt.normalize()
    invalid = reports.notna() & ((reports < q["period"].dt.normalize()) | (reports > reference))
    if invalid.any():
        raise ValueError("reported_at contains an invalid or future report date")
    latest_report = reports.iloc[-1]
    if pd.isna(latest_report):
        raise ValueError("actual latest EPS release date is unavailable; report freshness cannot be verified")
    age = int((reference - latest_report).days)
    if age < 0 or age > int(max_report_age_days):
        raise ValueError(f"latest quarterly fundamentals report is stale or future-dated: {age} days")

    eps_yoy = [
        _growth(float(q["eps"].iloc[i]), float(q["eps"].iloc[i - 4]))
        for i in range(4, len(q))
    ]
    sales_yoy = [
        _growth(float(q["revenue"].iloc[i]), float(q["revenue"].iloc[i - 4]))
        for i in range(4, len(q))
    ]
    eps_growth = eps_yoy[-1]
    sales_growth = sales_yoy[-1]
    eps_accelerating = _acceleration(eps_yoy)
    sales_accelerating = _acceleration(sales_yoy)

    # Use Yahoo's separately reported annual statements. Yahoo commonly
    # exposes fewer quarterly periods than the one-to-two-year comparison
    # window described in the source, so do not fabricate TTM annual data.
    annual_data = quarterly_data.attrs.get("annual_data")
    if not isinstance(annual_data, pd.DataFrame):
        raise ValueError("Yahoo annual EPS and revenue statements are unavailable")
    annual = annual_data.copy()
    if not {"period", "eps", "revenue"}.issubset(annual.columns):
        raise ValueError("annual fundamentals must contain period, EPS and revenue")
    annual["period"] = pd.to_datetime(annual["period"], errors="coerce", utc=True).dt.tz_convert(None)
    annual["eps"] = pd.to_numeric(annual["eps"], errors="coerce")
    annual["revenue"] = pd.to_numeric(annual["revenue"], errors="coerce")
    annual = annual.dropna(subset=["period", "eps", "revenue"]).sort_values("period").reset_index(drop=True)
    if len(annual) < 2:
        raise ValueError("at least 2 annual EPS and revenue observations are required")
    if annual["period"].duplicated().any():
        raise ValueError("annual fiscal periods must be unique")
    if annual["period"].iloc[-1] > reference or (reference - annual["period"].iloc[-1]).days > 550:
        raise ValueError("latest reported annual statement is future-dated or stale")
    annual_eps_growth = _growth(float(annual["eps"].iloc[-1]), float(annual["eps"].iloc[-2]))
    annual_revenue_growth = _growth(float(annual["revenue"].iloc[-1]), float(annual["revenue"].iloc[-2]))

    margins: dict[str, float | None] = {}
    margin_expansion: dict[str, bool | None] = {}
    for source, label in (("gross_profit", "gross_margin"), ("operating_income", "operating_margin"), ("net_income", "net_margin")):
        if source not in q or q[source].notna().sum() < 5:
            margins[label] = None
            margin_expansion[label] = None
            continue
        if not _finite(q[source].iloc[-1]) or not _finite(q[source].iloc[-5]):
            margins[label] = None
            margin_expansion[label] = None
            continue
        current_margin = float(q[source].iloc[-1] / q["revenue"].iloc[-1] * 100.0)
        prior_margin = float(q[source].iloc[-5] / q["revenue"].iloc[-5] * 100.0)
        margins[label] = current_margin
        margin_expansion[label] = current_margin > prior_margin

    # Cash conversion is supporting evidence, never a substitute for reported EPS/sales.
    cash_flow_quality = None
    if "operating_cash_flow" in q and "net_income" in q:
        cash = q["operating_cash_flow"].iloc[-4:]
        net = q["net_income"].iloc[-4:]
        if cash.notna().all() and net.notna().all():
            cash_flow_quality = float(cash.sum()) >= float(net.sum())

    eps_positive = float(q["eps"].iloc[-1]) > 0
    sales_supported = sales_growth is not None and sales_growth > 0 and sales_growth >= float(min_revenue_yoy_growth_pct)
    annual_eps_positive = annual_eps_growth is not None and annual_eps_growth > 0
    passed = (
        eps_growth is not None
        and eps_growth >= float(min_eps_yoy_growth_pct)
        and eps_positive
        and sales_supported
        and annual_eps_positive
    )
    margin_acceleration: dict[str, bool | None] = {}
    for source, label in (("gross_profit", "gross_margin"), ("operating_income", "operating_margin"), ("net_income", "net_margin")):
        if source not in q:
            margin_acceleration[label] = None
            continue
        margin_yoy = []
        for index in range(4, len(q)):
            current_revenue = float(q["revenue"].iloc[index])
            prior_revenue = float(q["revenue"].iloc[index - 4])
            current_profit = q[source].iloc[index]
            prior_profit = q[source].iloc[index - 4]
            if not _finite(current_profit) or not _finite(prior_profit) or current_revenue == 0 or prior_revenue == 0:
                margin_yoy.append(None)
            else:
                current_margin = float(current_profit) / current_revenue * 100.0
                prior_margin = float(prior_profit) / prior_revenue * 100.0
                margin_yoy.append(current_margin - prior_margin)
        margin_acceleration[label] = _increasing(margin_yoy)

    code_33 = (
        True if eps_accelerating is True and sales_accelerating is True
        and any(value is True for value in margin_acceleration.values()) else
        False if eps_accelerating is not None and sales_accelerating is not None
        and any(value is not None for value in margin_acceleration.values()) else None
    )
    conditions = {
        "quarterly_eps_yoy_growth_meets_threshold": bool(eps_growth is not None and eps_growth >= float(min_eps_yoy_growth_pct) and eps_positive),
        "quarterly_revenue_yoy_growth_supports_eps": bool(sales_supported),
        "annual_eps_growth_positive": bool(annual_eps_positive),
        "annual_revenue_growth_positive": bool(annual_revenue_growth is not None and annual_revenue_growth > 0),
        "eps_growth_accelerating": eps_accelerating,
        "revenue_growth_accelerating": sales_accelerating,
        "gross_margin_expanding": margin_expansion["gross_margin"],
        "operating_margin_expanding": margin_expansion["operating_margin"],
        "net_margin_expanding": margin_expansion["net_margin"],
        "cash_flow_supports_net_income": cash_flow_quality,
        "gross_margin_accelerating": margin_acceleration["gross_margin"],
        "operating_margin_accelerating": margin_acceleration["operating_margin"],
        "net_margin_accelerating": margin_acceleration["net_margin"],
        "code_33_three_quarter_acceleration": code_33,
    }
    required_count = 3
    required_passed = sum(conditions[key] is True for key in ("quarterly_eps_yoy_growth_meets_threshold", "quarterly_revenue_yoy_growth_supports_eps", "annual_eps_growth_positive"))
    return {
        "stage": "MINERVINI_FUNDAMENTALS",
        "available": True,
        "passed": bool(passed),
        "status": "PASSED" if passed else "FAILED",
        "score": round(required_passed / required_count * 100.0, 1),
        "total_criteria": required_count,
        "conditions": conditions,
        "metrics": {
            "latest_quarter": q["period"].iloc[-1].date().isoformat(),
            "latest_report_date": latest_report.date().isoformat(),
            "latest_report_age_days": age,
            "eps_yoy_growth_pct": eps_growth,
            "revenue_yoy_growth_pct": sales_growth,
            "annual_eps_growth_pct": annual_eps_growth,
            "annual_revenue_growth_pct": annual_revenue_growth,
            "eps_growth_accelerating": eps_accelerating,
            "revenue_growth_accelerating": sales_accelerating,
            **margins,
            "cash_flow_supports_net_income": cash_flow_quality,
        },
        "reason": (
            "Quarterly EPS growth is supported by revenue growth and positive annual EPS growth."
            if passed else
            "Fundamental qualification requires strong quarterly EPS growth supported by revenue growth and positive annual EPS growth."
        ),
        "qualification_role": "qualification_gate",
        "supporting_role": "acceleration_margin_and_earnings_quality_diagnostics",
        "heuristics": {
            "minimum_quarterly_eps_yoy_growth_pct": float(min_eps_yoy_growth_pct),
            "minimum_quarterly_revenue_yoy_growth_pct": float(min_revenue_yoy_growth_pct),
            "note": "Project screening settings; Minervini describes the growth characteristics but does not prescribe these universal numeric cutoffs.",
        },
    }
