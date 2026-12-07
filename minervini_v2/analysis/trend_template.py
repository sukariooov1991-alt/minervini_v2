"""
Mark Minervini - Trend Template
"""

from typing import Any, Dict
import math
import numpy as np
import pandas as pd


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    rename_map = {
        source: target
        for source, target in {
            "close": "Close",
            "high": "High",
            "low": "Low",
        }.items()
        if source in out.columns and target not in out.columns
    }

    if rename_map:
        out = out.rename(columns=rename_map)

    return out


def check_trend_template(
    df: pd.DataFrame,
    *,
    current_price: float | None = None,
    current_high: float | None = None,
    current_low: float | None = None,
) -> Dict[str, Any]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    data = _normalize_columns(df)

    required = {"Close", "High", "Low"}
    missing = required.difference(data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if data.empty:
        raise ValueError("DataFrame is empty")

    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]

    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=["Close", "High", "Low"])
    if not np.isfinite(data[["Close", "High", "Low"]].to_numpy(dtype=float)).all():
        raise ValueError("OHLC prices must be finite")

    if len(data) < 252:
        return {
            "status": "INSUFFICIENT_DATA",
            "passed": False,
            "score": None,
            "total_criteria": 7,
            "score_text": None,
            "message": (
                f"At least 252 daily candles required; received {len(data)}."
            ),
            "criteria": {},
        }

    if (data[["Close", "High", "Low"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")

    if (data["High"] < data["Low"]).any():
        raise ValueError("High cannot be lower than Low")

    invalid_close = (
        (data["Close"] > data["High"])
        | (data["Close"] < data["Low"])
    )

    if invalid_close.any():
        raise ValueError("Close must be between High and Low")

    close = data["Close"]

    ma50 = close.rolling(50, min_periods=50).mean()
    ma150 = close.rolling(150, min_periods=150).mean()
    ma200 = close.rolling(200, min_periods=200).mean()

    price = float(close.iloc[-1]) if current_price is None else float(current_price)
    live_high = price if current_high is None else float(current_high)
    live_low = price if current_low is None else float(current_low)
    if (
        not all(math.isfinite(value) and value > 0 for value in (price, live_high, live_low))
        or live_high < price
        or live_low > price
        or live_high < live_low
    ):
        raise ValueError("Live Trend Template price/high/low values are invalid")

    current_ma50 = float(ma50.iloc[-1])
    current_ma150 = float(ma150.iloc[-1])
    current_ma200 = float(ma200.iloc[-1])

    # Twenty-two elapsed trading sessions span 23 observations: today's SMA200 and the value 22 sessions earlier.
    ma200_month = ma200.tail(23)

    if len(ma200_month) != 23 or ma200_month.isna().any():
        raise ValueError(
            "Insufficient valid MA200 history for trend evaluation"
        )

    ma200_values = ma200_month.to_numpy(dtype=float)
    ma200_month_start = float(ma200_values[0])
    ma200_month_end = float(ma200_values[-1])

    ma200_rising_month = ma200_month_end > ma200_month_start

    last_252 = data.tail(252)
    low_52w = min(float(last_252["Low"].min()), live_low)
    high_52w = max(float(last_252["High"].max()), live_high)

    criteria = {
        "1_price_above_ma150_and_ma200": (
            price > current_ma150
            and price > current_ma200
        ),
        "2_ma150_above_ma200": (
            current_ma150 > current_ma200
        ),
        "3_ma200_trending_up_for_at_least_one_month": (
            ma200_rising_month
        ),
        "4_ma50_above_ma150_and_ma200": (
            current_ma50 > current_ma150
            and current_ma50 > current_ma200
        ),
        "5_price_above_ma50": (
            price > current_ma50
        ),
        "6_price_at_least_30_percent_above_52w_low": (
            price >= low_52w * 1.30
        ),
        "7_price_within_25_percent_of_52w_high": (
            price >= high_52w * 0.75
        ),
    }

    score = sum(bool(value) for value in criteria.values())
    passed = score == 7

    return {
        "status": "PASSED" if passed else "NOT_PASSED",
        "passed": passed,
        "score": score,
        "total_criteria": 7,
        "score_text": f"{score}/7",
        "criteria": criteria,
        "price": round(price, 4),
        "moving_averages": {
            "ma50": round(current_ma50, 4),
            "ma150": round(current_ma150, 4),
            "ma200": round(current_ma200, 4),
            "ma200_one_month_start": round(ma200_month_start, 4),
            "ma200_one_month_end": round(ma200_month_end, 4),
            "ma200_one_month_observations": len(ma200_month),
            "ma200_rising_one_month": ma200_rising_month,
        },
        "52_week": {
            "high": round(high_52w, 4),
            "low": round(low_52w, 4),
            "percent_above_low": round((price / low_52w - 1) * 100, 2),
            "percent_below_high": round((1 - price / high_52w) * 100, 2),
        },
        "candles_used": len(data),
    }


def is_trend_template_passed(df: pd.DataFrame) -> bool:
    return check_trend_template(df)["passed"]
