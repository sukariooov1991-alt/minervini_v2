"""SEPA quarterly growth gate with supporting reported-financial diagnostics.

Only the latest-quarter EPS and revenue growth checks affect qualification.
TTM/three-year growth, margins and earnings surprises are diagnostic metrics.
Thresholds are configurable screening defaults, not universal numeric rules.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def evaluate_fundamentals(
    quarterly_data: pd.DataFrame,
    *,
    min_eps_yoy_growth_pct: float = 20.0,
    min_sales_yoy_growth_pct: float = 20.0,
    require_acceleration: bool = False,
    as_of_date: str | pd.Timestamp | None = None,
    max_report_age_days: int = 150,
) -> dict[str, Any]:
    if not isinstance(quarterly_data, pd.DataFrame):
        raise TypeError("quarterly_data must be a pandas DataFrame")
    required = {"period", "eps", "revenue"}
    if not required.issubset(quarterly_data.columns):
        raise ValueError(f"quarterly_data must contain columns: {sorted(required)}")
    if isinstance(max_report_age_days, bool) or not isinstance(max_report_age_days, int) or max_report_age_days < 1:
        raise ValueError("max_report_age_days must be a positive integer")
    for name, value in (("min_eps_yoy_growth_pct", min_eps_yoy_growth_pct),
                        ("min_sales_yoy_growth_pct", min_sales_yoy_growth_pct)):
        if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if not isinstance(require_acceleration, (bool, np.bool_)):
        raise ValueError("require_acceleration must be bool")
    needed = 6 if require_acceleration else 5
    if len(quarterly_data) < needed:
        raise ValueError(f"at least {needed} quarterly observations are required")

    optional_columns = [
        name for name in ("gross_profit", "operating_income", "net_income")
        if name in quarterly_data.columns
    ]
    columns = ["period", "eps", "revenue"] + optional_columns + (
        ["reported_at"] if "reported_at" in quarterly_data else []
    )
    q = quarterly_data.loc[:, columns].copy()
    q["period"] = pd.to_datetime(q["period"], errors="coerce", utc=True).dt.tz_convert(None)
    if "reported_at" in q:
        q["reported_at"] = pd.to_datetime(q["reported_at"], errors="coerce", utc=True).dt.tz_convert(None)
    for column in ("eps", "revenue", *optional_columns):
        q[column] = pd.to_numeric(q[column], errors="coerce")
    if q[["period", "eps", "revenue"]].isna().any().any():
        raise ValueError("quarterly fundamentals contain missing values")
    if not np.isfinite(q[["eps", "revenue"]].to_numpy(dtype=float)).all():
        raise ValueError("quarterly fundamentals contain non-finite values")
    q = q.sort_values("period").reset_index(drop=True)
    if q["period"].duplicated().any() or (q["revenue"] <= 0).any():
        raise ValueError("quarterly periods must be unique and revenue positive")
    gaps = q["period"].diff().dropna().dt.days
    if not gaps.between(70, 110).all():
        raise ValueError("quarterly observations must be 70-110 days apart")
    yoy_days = (q["period"].iloc[-1] - q["period"].iloc[-5]).days
    if not 330 <= yoy_days <= 400:
        raise ValueError("latest and year-ago fiscal quarters are not comparable")

    reference = pd.Timestamp(as_of_date) if as_of_date is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    if reference.tzinfo is not None:
        reference = reference.tz_convert(None)
    reference = reference.normalize()
    latest_period = q["period"].iloc[-1].normalize()
    if "reported_at" in q:
        reports = q["reported_at"].dt.normalize()
        invalid = reports.notna() & (
            (reports < q["period"].dt.normalize()) | (reports > reference)
        )
        if invalid.any():
            raise ValueError("reported_at contains an invalid report date")
        latest_report = reports.iloc[-1]
        if pd.isna(latest_report):
            raise ValueError("actual latest earnings release date is unavailable; report freshness cannot be verified")
    else:
        # A fiscal period end is not proof that results were publicly reported.
        raise ValueError("actual earnings release date is unavailable; report freshness cannot be verified")
    age = int((reference - latest_report).days)
    if age < 0 or age > max_report_age_days:
        raise ValueError(f"latest quarterly report is stale or future-dated: {age} days")
    eps_base, sales_base = float(q["eps"].iloc[-5]), float(q["revenue"].iloc[-5])
    eps_now, sales_now = float(q["eps"].iloc[-1]), float(q["revenue"].iloc[-1])
    eps_growth = (eps_now / eps_base - 1) * 100 if eps_base > 0 else None
    sales_growth = (sales_now / sales_base - 1) * 100
    eps_accel = sales_accel = None
    if len(q) >= 6:
        prior_eps_base, prior_sales_base = float(q["eps"].iloc[-6]), float(q["revenue"].iloc[-6])
        prior_eps = float(q["eps"].iloc[-2])
        prior_sales = float(q["revenue"].iloc[-2])
        if prior_eps_base > 0:
            eps_accel = eps_growth - (prior_eps / prior_eps_base - 1) * 100 if eps_growth is not None else None
        sales_accel = sales_growth - (prior_sales / prior_sales_base - 1) * 100
    def margin_pct(column: str, row_index: int) -> float | None:
        if column not in q.columns:
            return None
        value = q[column].iloc[row_index]
        revenue_value = q["revenue"].iloc[row_index]
        if pd.isna(value) or pd.isna(revenue_value) or revenue_value <= 0:
            return None
        return float(value / revenue_value * 100.0)

    gross_margin = margin_pct("gross_profit", -1)
    operating_margin = margin_pct("operating_income", -1)
    net_margin = margin_pct("net_income", -1)
    margin_yoy_changes = {}
    for label, column in (
        ("gross_margin_yoy_change_pp", "gross_profit"),
        ("operating_margin_yoy_change_pp", "operating_income"),
        ("net_margin_yoy_change_pp", "net_income"),
    ):
        current_margin = margin_pct(column, -1)
        prior_margin = margin_pct(column, -5)
        margin_yoy_changes[label] = (
            current_margin - prior_margin
            if current_margin is not None and prior_margin is not None else None
        )

    ttm_eps_growth = ttm_sales_growth = None
    three_year_eps_cagr = three_year_sales_cagr = None
    if len(q) >= 16:
        first_ttm_eps = float(q["eps"].iloc[-16:-12].sum())
        last_ttm_eps = float(q["eps"].iloc[-4:].sum())
        first_ttm_sales = float(q["revenue"].iloc[-16:-12].sum())
        last_ttm_sales = float(q["revenue"].iloc[-4:].sum())
        if first_ttm_eps > 0 and last_ttm_eps > 0:
            three_year_eps_cagr = ((last_ttm_eps / first_ttm_eps) ** (1.0 / 3.0) - 1.0) * 100.0
        if first_ttm_sales > 0 and last_ttm_sales > 0:
            three_year_sales_cagr = ((last_ttm_sales / first_ttm_sales) ** (1.0 / 3.0) - 1.0) * 100.0
    if len(q) >= 8:
        prior_ttm_eps = float(q["eps"].iloc[-8:-4].sum())
        current_ttm_eps = float(q["eps"].iloc[-4:].sum())
        prior_ttm_sales = float(q["revenue"].iloc[-8:-4].sum())
        current_ttm_sales = float(q["revenue"].iloc[-4:].sum())
        if prior_ttm_eps > 0:
            ttm_eps_growth = (current_ttm_eps / prior_ttm_eps - 1.0) * 100.0
        if prior_ttm_sales > 0:
            ttm_sales_growth = (current_ttm_sales / prior_ttm_sales - 1.0) * 100.0

    surprises = quarterly_data.attrs.get("earnings_surprises")
    positive_surprises = average_surprise = surprise_count = None
    if isinstance(surprises, pd.DataFrame) and {"reported_at", "surprise_pct"}.issubset(surprises.columns):
        recent_surprises = surprises.copy()
        recent_surprises["reported_at"] = pd.to_datetime(
            recent_surprises["reported_at"], errors="coerce", utc=True
        ).dt.tz_convert(None)
        recent_surprises["surprise_pct"] = pd.to_numeric(
            recent_surprises["surprise_pct"], errors="coerce"
        )
        recent_surprises = recent_surprises.dropna(
            subset=["reported_at", "surprise_pct"]
        )
        recent_surprises = recent_surprises[
            recent_surprises["reported_at"] <= reference
        ].sort_values("reported_at").tail(4)
        if not recent_surprises.empty:
            surprise_count = int(len(recent_surprises))
            positive_surprises = int((recent_surprises["surprise_pct"] > 0).sum())
            average_surprise = float(recent_surprises["surprise_pct"].mean())

    conditions = {
        "quarterly_eps_yoy_growth_meets_threshold": eps_growth is not None and eps_growth >= float(min_eps_yoy_growth_pct),
        "quarterly_sales_yoy_growth_meets_threshold": sales_growth >= float(min_sales_yoy_growth_pct),
    }
    if require_acceleration:
        conditions["eps_growth_accelerating"] = eps_accel is not None and eps_accel > 0
        conditions["sales_growth_accelerating"] = sales_accel is not None and sales_accel > 0
    return {
        "stage": "MINERVINI_FUNDAMENTALS",
        "available": True,
        "passed": all(conditions.values()),
        "status": "PASSED" if all(conditions.values()) else "FAILED",
        "score": round(100 * sum(conditions.values()) / len(conditions), 2),
        "total_criteria": len(conditions),
        "conditions": conditions,
        "metrics": {
            "latest_quarter": latest_period.date().isoformat(),
            "latest_report_date": latest_report.date().isoformat(),
            "latest_report_age_days": age,
            "eps_yoy_growth_pct": eps_growth,
            "sales_yoy_growth_pct": sales_growth,
            "eps_growth_acceleration_pp": eps_accel,
            "sales_growth_acceleration_pp": sales_accel,
            "ttm_eps_yoy_growth_pct": ttm_eps_growth,
            "ttm_sales_yoy_growth_pct": ttm_sales_growth,
            "three_year_eps_cagr_pct": three_year_eps_cagr,
            "three_year_sales_cagr_pct": three_year_sales_cagr,
            "gross_margin_pct": gross_margin,
            "operating_margin_pct": operating_margin,
            "net_margin_pct": net_margin,
            **margin_yoy_changes,
            "positive_eps_surprises_last_4q": positive_surprises,
            "eps_surprises_available_last_4q": surprise_count,
            "average_eps_surprise_pct_last_4q": average_surprise,
            "min_eps_yoy_growth_pct": float(min_eps_yoy_growth_pct),
            "min_sales_yoy_growth_pct": float(min_sales_yoy_growth_pct),
            "require_acceleration": bool(require_acceleration),
        },
        "reason": "Quarterly EPS and revenue growth passed." if all(conditions.values()) else "Quarterly EPS/revenue growth did not meet the configured screening thresholds.",
        "qualification_role": "qualification_gate",
    }
