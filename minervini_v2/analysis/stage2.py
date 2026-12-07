"""Stage 2 advancing-phase gate built only from existing Trend Template rules.

The gate reuses the first three already-implemented Trend Template criteria.
It introduces no additional indicator, threshold, or eighth Trend Template
criterion. The full seven-rule Trend Template remains a separate next step.
"""
from __future__ import annotations

from typing import Any
import pandas as pd


def check_stage2(df: pd.DataFrame) -> dict[str, Any]:
    """Confirm the advancing structure using existing Trend Template rules 1-3."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    data = df.copy()
    rename = {
        source: target
        for source, target in {
            "close": "Close",
            "high": "High",
            "low": "Low",
        }.items()
        if source in data.columns and target not in data.columns
    }
    if rename:
        data = data.rename(columns=rename)

    missing = {"Close", "High", "Low"}.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("DataFrame is empty")

    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    for column in ("Close", "High", "Low"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["Close", "High", "Low"])

    # SMA200 plus 22 valid SMA observations are needed for the existing
    # one-month rising-average criterion.
    if len(data) < 221:
        return {
            "status": "INSUFFICIENT_DATA",
            "passed": False,
            "score": None,
            "total_criteria": 3,
            "score_text": None,
            "criteria": {},
            "reason": f"بيانات المرحلة الثانية غير كافية؛ يلزم 221 شمعة يومية على الأقل، والمتاح {len(data)}.",
        }

    if (data[["Close", "High", "Low"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (
        (data["High"] < data["Low"])
        | (data["Close"] > data["High"])
        | (data["Close"] < data["Low"])
    ).any():
        raise ValueError("Invalid OHLC relationship")

    close = data["Close"]
    sma150 = close.rolling(150, min_periods=150).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    ma200_month = sma200.tail(22)
    if len(ma200_month) != 22 or ma200_month.isna().any():
        raise ValueError("Insufficient valid SMA200 history for Stage 2 evaluation")

    price = float(close.iloc[-1])
    current_sma150 = float(sma150.iloc[-1])
    current_sma200 = float(sma200.iloc[-1])
    criteria = {
        "price_above_ma150_and_ma200": (
            price > current_sma150 and price > current_sma200
        ),
        "ma150_above_ma200": current_sma150 > current_sma200,
        "ma200_trending_up_for_at_least_one_month": (
            float(ma200_month.iloc[-1]) > float(ma200_month.iloc[0])
        ),
    }
    score = sum(bool(value) for value in criteria.values())
    passed = score == 3
    return {
        "status": "PASSED" if passed else "NOT_PASSED",
        "passed": passed,
        "score": score,
        "total_criteria": 3,
        "score_text": f"{score}/3",
        "criteria": criteria,
        "price": round(price, 4),
        "moving_averages": {
            "ma150": round(current_sma150, 4),
            "ma200": round(current_sma200, 4),
            "ma200_one_month_start": round(float(ma200_month.iloc[0]), 4),
            "ma200_one_month_end": round(float(ma200_month.iloc[-1]), 4),
        },
        "reason": (
            "تأكدت مرحلة الصعود وفق الشروط الثلاثة الأولى الموجودة في Trend Template."
            if passed else "لم تتأكد مرحلة الصعود بعد وفق الشروط الموجودة."
        ),
    }


__all__ = ["check_stage2"]
