"""
Project-configured trade-plan calculations for the VCP and Pullback paths.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


_REQUIRED = ("open", "high", "low", "close", "volume")


def _prepare_trade_data(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    aliases = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in df.columns
    }
    missing = [column for column in _REQUIRED if column not in aliases]
    if missing:
        raise ValueError(f"OHLCV data is missing columns: {missing}")

    data = df[[aliases[column] for column in _REQUIRED]].copy()
    data.columns = list(_REQUIRED)
    if isinstance(data.index, pd.DatetimeIndex):
        data = data.sort_index()
        data = data[~data.index.duplicated(keep="last")]
    for column in _REQUIRED:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=list(_REQUIRED))

    if len(data) < 50:
        raise ValueError("At least 50 OHLCV bars are required")
    if not all(
        math.isfinite(float(value))
        for value in data[list(_REQUIRED)].to_numpy().ravel()
    ):
        raise ValueError("OHLCV data contains non-finite values")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (data["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (
        (data["high"] < data[["open", "close", "low"]].max(axis=1))
        | (data["low"] > data[["open", "close", "high"]].min(axis=1))
    ).any():
        raise ValueError("Invalid OHLC relationship")
    return data


def generate_trade_plan(
    df: pd.DataFrame,
    setup_type: str = "VCP",
    max_risk_pct: float = 7.0,
    buy_zone_pct: float = 5.0,
    atr_period: int = 14,
    vcp_pivot_price: float | None = None,
    vcp_stop_price: float | None = None,
    pullback_entry_price: float | None = None,
    pullback_stop_loss: float | None = None,
) -> dict[str, Any]:
    """Generate the project's configured trade plan for a VCP or Pullback setup."""
    invalid = {"valid_plan": False, "status": "Invalid_Plan"}
    try:
        max_risk_pct = float(max_risk_pct)
        buy_zone_pct = float(buy_zone_pct)
    except (TypeError, ValueError):
        return {**invalid, "reason": "Risk and buy-zone limits must be numeric"}
    if not math.isfinite(max_risk_pct) or max_risk_pct <= 0:
        return {**invalid, "reason": "max_risk_pct must be positive"}
    if not math.isfinite(buy_zone_pct) or buy_zone_pct <= 0:
        return {**invalid, "reason": "buy_zone_pct must be positive"}
    if isinstance(atr_period, bool) or not isinstance(atr_period, int) or atr_period <= 0:
        return {**invalid, "reason": "atr_period must be a positive integer"}

    try:
        data = _prepare_trade_data(df)
    except (TypeError, ValueError) as exc:
        return {**invalid, "reason": str(exc)}

    normalized_setup = str(setup_type).strip().upper()
    current = data.iloc[-1]
    previous = data.iloc[-2]

    if normalized_setup == "VCP":
        if (vcp_pivot_price is None) != (vcp_stop_price is None):
            return {
                **invalid,
                "reason": "VCP pivot and final-contraction stop must be supplied together",
            }
        if vcp_pivot_price is not None:
            try:
                entry_price = float(vcp_pivot_price)
                final_contraction_low = float(vcp_stop_price)
            except (TypeError, ValueError):
                return {**invalid, "reason": "VCP pivot and stop must be numeric"}
            if (
                not math.isfinite(entry_price)
                or not math.isfinite(final_contraction_low)
                or entry_price <= 0
                or final_contraction_low <= 0
            ):
                return {**invalid, "reason": "VCP pivot and stop must be positive finite prices"}
            stop_loss = final_contraction_low * 0.98
        else:
            return {
                **invalid,
                "reason": "A detected VCP pivot and final-contraction low are required; a fixed ten-bar high is not a VCP pivot.",
            }
    elif normalized_setup == "PULLBACK":
        if (pullback_entry_price is None) != (pullback_stop_loss is None):
            return {
                **invalid,
                "reason": "Pullback entry and stop levels must be supplied together",
            }
        if pullback_entry_price is not None:
            try:
                entry_price = float(pullback_entry_price)
                stop_loss = float(pullback_stop_loss)
            except (TypeError, ValueError):
                return {**invalid, "reason": "Pullback entry and stop must be numeric"}
            if (
                not math.isfinite(entry_price)
                or not math.isfinite(stop_loss)
                or entry_price <= 0
                or stop_loss <= 0
            ):
                return {**invalid, "reason": "Pullback entry and stop must be positive finite prices"}
        else:
            entry_price = float(previous["high"])
            stop_loss = min(float(current["low"]), float(previous["low"])) * 0.98
    else:
        return {**invalid, "reason": "setup_type must be VCP or PULLBACK"}

    if not math.isfinite(entry_price) or entry_price <= 0:
        return {**invalid, "reason": "Entry price is invalid"}
    if not math.isfinite(stop_loss) or stop_loss <= 0:
        return {**invalid, "reason": "Stop loss is invalid"}

    risk_per_share = entry_price - stop_loss
    if risk_per_share <= 0:
        return {**invalid, "reason": "Risk per share must be positive"}

    risk_pct = risk_per_share / entry_price * 100.0
    close = data["close"]
    sma50 = close.rolling(50, min_periods=50).mean()
    trailing_stop_sma50 = float(sma50.iloc[-1])

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Wilder ATR is seeded with the SMA of the first N true-range values,
    # then updated recursively. EWM(min_periods=N) alone does not seed this
    # way: it hides early values but still starts recursion from the first TR.
    atr = pd.Series(float("nan"), index=true_range.index, dtype="float64")
    if len(true_range) >= atr_period:
        seed_index = atr_period - 1
        atr.iloc[seed_index] = float(true_range.iloc[:atr_period].mean())
        for index in range(atr_period, len(true_range)):
            atr.iloc[index] = (
                atr.iloc[index - 1] * (atr_period - 1)
                + float(true_range.iloc[index])
            ) / atr_period
    atr_value = float(atr.iloc[-1])

    if not math.isfinite(atr_value) or atr_value <= 0:
        return {**invalid, "reason": "ATR is unavailable or invalid"}
    if not math.isfinite(trailing_stop_sma50) or trailing_stop_sma50 <= 0:
        return {**invalid, "reason": "SMA50 is unavailable or invalid"}
    if risk_pct > max_risk_pct:
        return {
            **invalid,
            "setup_type": normalized_setup,
            "entry": {"entry_price": round(entry_price, 4)},
            "risk_management": {
                "stop_loss": round(stop_loss, 4),
                "risk_per_share": round(risk_per_share, 4),
                "risk_pct": round(risk_pct, 2),
                "atr": round(atr_value, 4),
                "atr_period": atr_period,
                "atr_14": round(atr_value, 4) if atr_period == 14 else None,
                "trailing_stop_sma50": round(trailing_stop_sma50, 4),
            },
            "reason": (
                f"Risk {risk_pct:.2f}% exceeds the maximum "
                f"allowed {max_risk_pct:.2f}%."
            ),
        }

    buy_zone_min = entry_price
    buy_zone_max = entry_price * (1.0 + buy_zone_pct / 100.0)
    current_price = float(current["close"])
    if current_price < entry_price:
        status = "Waiting_Trigger"
    elif current_price <= buy_zone_max:
        status = "In_Buy_Zone"
    else:
        status = "Extended"

    return {
        "valid_plan": True,
        "setup_type": normalized_setup,
        "current_price": round(current_price, 4),
        "status": status,
        "entry": {
            "entry_price": round(entry_price, 4),
            "buy_zone_min": round(buy_zone_min, 4),
            "buy_zone_max": round(buy_zone_max, 4),
        },
        "risk_management": {
            "stop_loss": round(stop_loss, 4),
            "risk_per_share": round(risk_per_share, 4),
            "risk_pct": round(risk_pct, 2),
            "atr": round(atr_value, 4),
            "atr_period": atr_period,
            "atr_14": round(atr_value, 4) if atr_period == 14 else None,
            "trailing_stop_sma50": round(trailing_stop_sma50, 4),
        },
        "targets": {
            "target_1": round(entry_price + 1.5 * atr_value, 4),
            "target_2": round(entry_price + 2.5 * atr_value, 4),
            "target_3": round(entry_price + 4.0 * atr_value, 4),
        },
        "reason": None,
    }


__all__ = ["generate_trade_plan"]
