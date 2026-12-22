"""Reported quarterly EPS growth qualification and optional financial diagnostics.

The dedicated Minervini strategy gate uses evaluate_eps_growth (EPS only).
evaluate_fundamentals remains available for legacy research that requires both
EPS and revenue growth. Thresholds are screening defaults, not universal rules.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _two_quarter_yoy_growth_series(frame: pd.DataFrame, column: str) -> list[float]:
    """Return rolling two-quarter YoY growth observations where the base is positive."""
    values: list[float] = []
    for end_index in range(5, len(frame)):
        base = float(frame[column].iloc[end_index - 5:end_index - 3].sum())
        current = float(frame[column].iloc[end_index - 1:end_index + 1].sum())
        if base > 0:
            values.append((current / base - 1.0) * 100.0)
    return values


def _series_trend_pp(values: list[float], observations: int) -> float | None:
    if len(values) < observations:
        return None
    window = values[-observations:]
    return float((window[-1] - window[0]) / (observations - 1))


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


def evaluate_fundamentals(
    quarterly_data: pd.DataFrame,
    *,
    min_eps_yoy_growth_pct: float = 20.0,
    min_sales_yoy_growth_pct: float = 20.0,
    require_acceleration: bool = False,
    as_of_date: str | pd.Timestamp | None = None,
    max_report_age_days: int = 150,
    require_sales_growth: bool = True,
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
    if not isinstance(require_sales_growth, (bool, np.bool_)):
        raise ValueError("require_sales_growth must be bool")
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
    eps_growth = _eps_yoy_growth(eps_now, eps_base)
    eps_growth_is_turnaround = eps_base < 0 and eps_now > 0
    eps_growth_required = (
        max(float(min_eps_yoy_growth_pct), 100.0)
        if eps_growth_is_turnaround else float(min_eps_yoy_growth_pct)
    )
    sales_growth = (sales_now / sales_base - 1) * 100
    eps_accel = sales_accel = None
    if len(q) >= 6:
        prior_eps_base, prior_sales_base = float(q["eps"].iloc[-6]), float(q["revenue"].iloc[-6])
        prior_eps = float(q["eps"].iloc[-2])
        prior_sales = float(q["revenue"].iloc[-2])
        prior_eps_growth = _eps_yoy_growth(prior_eps, prior_eps_base)
        if eps_growth is not None and prior_eps_growth is not None:
            eps_accel = eps_growth - prior_eps_growth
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

    annual_eps_growth = annual_sales_growth = annual_eps_cagr_3y = None
    annual_data = quarterly_data.attrs.get("annual_fundamentals")
    if isinstance(annual_data, pd.DataFrame) and {"period", "eps", "revenue"}.issubset(annual_data.columns):
        annual = annual_data.loc[:, ["period", "eps", "revenue"]].copy()
        annual["period"] = pd.to_datetime(annual["period"], errors="coerce", utc=True).dt.tz_convert(None)
        for column in ("eps", "revenue"):
            annual[column] = pd.to_numeric(annual[column], errors="coerce")
        annual = annual.dropna()
        annual = annual[annual["period"] <= reference]
        annual = annual.sort_values("period").reset_index(drop=True)
        if (
            len(annual) >= 2
            and not annual["period"].duplicated().any()
            and (annual["revenue"] > 0).all()
            and np.isfinite(annual[["eps", "revenue"]].to_numpy(dtype=float)).all()
        ):
            annual_eps_growth = _eps_yoy_growth(
                float(annual["eps"].iloc[-1]), float(annual["eps"].iloc[-2])
            )
            previous_annual_sales = float(annual["revenue"].iloc[-2])
            annual_sales_growth = (
                (float(annual["revenue"].iloc[-1]) / previous_annual_sales - 1.0) * 100.0
            )
            if len(annual) >= 4:
                first_annual_eps = float(annual["eps"].iloc[-4])
                last_annual_eps = float(annual["eps"].iloc[-1])
                if first_annual_eps > 0 and last_annual_eps > 0:
                    annual_eps_cagr_3y = (
                        (last_annual_eps / first_annual_eps) ** (1.0 / 3.0) - 1.0
                    ) * 100.0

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

    eps_quarterly_growths: list[float | None] = []
    sales_quarterly_growths: list[float | None] = []
    for end_index in range(max(4, len(q) - 3), len(q)):
        eps_base_value = float(q["eps"].iloc[end_index - 4])
        sales_base_value = float(q["revenue"].iloc[end_index - 4])
        eps_quarterly_growths.append(
            (float(q["eps"].iloc[end_index]) / eps_base_value - 1.0) * 100.0
            if eps_base_value > 0 else None
        )
        sales_quarterly_growths.append(
            (float(q["revenue"].iloc[end_index]) / sales_base_value - 1.0) * 100.0
            if sales_base_value > 0 else None
        )

    eps_two_q_growths = _two_quarter_yoy_growth_series(q, "eps")
    sales_two_q_growths = _two_quarter_yoy_growth_series(q, "revenue")
    eps_two_q_growth = eps_two_q_growths[-1] if eps_two_q_growths else None
    sales_two_q_growth = sales_two_q_growths[-1] if sales_two_q_growths else None
    eps_two_q_acceleration = (
        eps_two_q_growths[-1] - eps_two_q_growths[-2]
        if len(eps_two_q_growths) >= 2 else None
    )
    sales_two_q_acceleration = (
        sales_two_q_growths[-1] - sales_two_q_growths[-2]
        if len(sales_two_q_growths) >= 2 else None
    )

    analyst_tables = quarterly_data.attrs.get("analyst_estimates") or {}

    def analyst_value(table_name: str, row_name: str, column_name: str) -> float | None:
        table = analyst_tables.get(table_name)
        if not isinstance(table, pd.DataFrame) or table.empty:
            return None
        row_key = next((idx for idx in table.index if str(idx).casefold() == row_name.casefold()), None)
        column_key = next((col for col in table.columns if str(col).casefold() == column_name.casefold()), None)
        if row_key is None or column_key is None:
            return None
        value = pd.to_numeric(pd.Series([table.loc[row_key, column_key]]), errors="coerce").iloc[0]
        return float(value) if pd.notna(value) and np.isfinite(float(value)) else None

    eps_revisions_up_30d = sum(
        value or 0.0 for value in (
            analyst_value("get_eps_revisions", "0q", "upLast30days"),
            analyst_value("get_eps_revisions", "+1q", "upLast30days"),
        )
    )
    eps_revisions_down_30d = sum(
        value or 0.0 for value in (
            analyst_value("get_eps_revisions", "0q", "downLast30days"),
            analyst_value("get_eps_revisions", "+1q", "downLast30days"),
        )
    )
    eps_revision_total_30d = eps_revisions_up_30d + eps_revisions_down_30d
    eps_revision_balance_pct = (
        (eps_revisions_up_30d - eps_revisions_down_30d) / eps_revision_total_30d * 100.0
        if eps_revision_total_30d > 0 else None
    )

    def estimate_revision_pct(row_name: str) -> float | None:
        current = analyst_value("get_eps_trend", row_name, "current")
        prior = analyst_value("get_eps_trend", row_name, "30daysAgo")
        if current is None or prior is None or prior <= 0:
            return None
        return (current / prior - 1.0) * 100.0

    eps_estimate_revision_30d_0q = estimate_revision_pct("0q")
    eps_estimate_revision_30d_1q = estimate_revision_pct("+1q")
    # Yahoo returns forecast growth ratios as decimals (e.g. 0.25 = 25%).
    eps_estimate_growth_0q = (
        analyst_value("get_earnings_estimate", "0q", "growth") * 100.0
        if analyst_value("get_earnings_estimate", "0q", "growth") is not None else None
    )
    revenue_estimate_growth_0q = (
        analyst_value("get_revenue_estimate", "0q", "growth") * 100.0
        if analyst_value("get_revenue_estimate", "0q", "growth") is not None else None
    )
    analyst_eps_growth_0q = (
        analyst_value("get_growth_estimates", "0q", "stock") * 100.0
        if analyst_value("get_growth_estimates", "0q", "stock") is not None else None
    )
    industry_eps_growth_0q = (
        analyst_value("get_growth_estimates", "0q", "industry") * 100.0
        if analyst_value("get_growth_estimates", "0q", "industry") is not None else None
    )
    sector_eps_growth_0q = (
        analyst_value("get_growth_estimates", "0q", "sector") * 100.0
        if analyst_value("get_growth_estimates", "0q", "sector") is not None else None
    )
    index_eps_growth_0q = (
        analyst_value("get_growth_estimates", "0q", "index") * 100.0
        if analyst_value("get_growth_estimates", "0q", "index") is not None else None
    )
    eps_analyst_count_0q = analyst_value("get_earnings_estimate", "0q", "numberOfAnalysts")
    revenue_analyst_count_0q = analyst_value("get_revenue_estimate", "0q", "numberOfAnalysts")

    conditions = {
        "quarterly_eps_yoy_growth_meets_threshold": (
            eps_growth is not None
            and eps_now > 0
            and eps_growth >= eps_growth_required
        ),
    }
    if require_sales_growth:
        conditions["quarterly_sales_yoy_growth_meets_threshold"] = sales_growth >= float(min_sales_yoy_growth_pct)
    if require_acceleration:
        conditions["eps_growth_accelerating"] = eps_accel is not None and eps_accel > 0
        if require_sales_growth:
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
            "annual_eps_yoy_growth_pct": annual_eps_growth,
            "annual_sales_yoy_growth_pct": annual_sales_growth,
            "annual_eps_cagr_3y_pct": annual_eps_cagr_3y,
            "annual_fundamentals_available": annual_eps_growth is not None or annual_sales_growth is not None,
            "eps_growth_is_turnaround": eps_growth_is_turnaround,
            "eps_growth_required_pct": eps_growth_required,
            "sales_yoy_growth_pct": sales_growth,
            "eps_growth_acceleration_pp": eps_accel,
            "sales_growth_acceleration_pp": sales_accel,
            "eps_yoy_growth_last_3q_pct": eps_quarterly_growths[-3:],
            "sales_yoy_growth_last_3q_pct": sales_quarterly_growths[-3:],
            "eps_2q_yoy_growth_pct": eps_two_q_growth,
            "sales_2q_yoy_growth_pct": sales_two_q_growth,
            "eps_2q_growth_acceleration_pp": eps_two_q_acceleration,
            "sales_2q_growth_acceleration_pp": sales_two_q_acceleration,
            "eps_2q_growth_trend_4obs_pp": _series_trend_pp(eps_two_q_growths, 4),
            "eps_2q_growth_trend_6obs_pp": _series_trend_pp(eps_two_q_growths, 6),
            "eps_2q_growth_trend_8obs_pp": _series_trend_pp(eps_two_q_growths, 8),
            "sales_2q_growth_trend_4obs_pp": _series_trend_pp(sales_two_q_growths, 4),
            "sales_2q_growth_trend_6obs_pp": _series_trend_pp(sales_two_q_growths, 6),
            "sales_2q_growth_trend_8obs_pp": _series_trend_pp(sales_two_q_growths, 8),
            "eps_revisions_up_last_30d": eps_revisions_up_30d,
            "eps_revisions_down_last_30d": eps_revisions_down_30d,
            "eps_revision_balance_last_30d_pct": eps_revision_balance_pct,
            "eps_estimate_revision_30d_0q_pct": eps_estimate_revision_30d_0q,
            "eps_estimate_revision_30d_1q_pct": eps_estimate_revision_30d_1q,
            "eps_estimate_growth_0q_pct": eps_estimate_growth_0q,
            "revenue_estimate_growth_0q_pct": revenue_estimate_growth_0q,
            "analyst_eps_growth_estimate_0q_pct": analyst_eps_growth_0q,
            "industry_eps_growth_estimate_0q_pct": industry_eps_growth_0q,
            "sector_eps_growth_estimate_0q_pct": sector_eps_growth_0q,
            "index_eps_growth_estimate_0q_pct": index_eps_growth_0q,
            "eps_analyst_count_0q": eps_analyst_count_0q,
            "revenue_analyst_count_0q": revenue_analyst_count_0q,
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
            "require_sales_growth": bool(require_sales_growth),
        },
        "reason": "Quarterly EPS growth passed." if not require_sales_growth and all(conditions.values()) else "Quarterly EPS and revenue growth passed." if all(conditions.values()) else "Quarterly earnings growth did not meet the configured screening thresholds.",
        "qualification_role": "qualification_gate",
    }
