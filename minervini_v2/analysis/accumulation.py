"""Institutional demand/supply evidence diagnostics (not a qualification gate)."""

from __future__ import annotations

from typing import Any, Optional
import numpy as np
import pandas as pd

from minervini_v2.data.market_time import last_trading_day_of_week

def _normalise_daily_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("data must have a pandas DatetimeIndex")

    names = {str(col).strip().lower(): col for col in data.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    frame = data[[names[name] for name in required]].copy()
    frame.columns = ["Open", "High", "Low", "Close", "Volume"]

    # Make timestamps consistently timezone-naive without changing their
    # displayed wall-clock dates. Yahoo daily bars are date-labelled sessions.
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("America/New_York").tz_localize(None)

    frame = frame[~frame.index.isna()]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()

    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite")
    positive_prices = (frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
    nonnegative_volume = frame["Volume"] >= 0
    valid_high = frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1)
    valid_low = frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1)
    if not (valid_high & valid_low).all():
        raise ValueError("Invalid OHLC relationship")
    frame = frame[positive_prices & nonnegative_volume]

    if frame.empty:
        raise ValueError("No valid OHLCV rows remain after data validation")
    return frame

def _make_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.resample("W-FRI", label="right", closed="right").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    ).dropna(subset=["Open", "High", "Low", "Close"])

def _completed_weekly_bars(
    daily: pd.DataFrame,
    weekly: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Keep the final weekly bucket only when its last scheduled session is present."""
    result = weekly if weekly is not None else _make_weekly(daily)
    if result.empty or daily.empty:
        return result
    expected_last_session = last_trading_day_of_week(result.index[-1].date())
    latest_data_session = daily.index[-1].date()
    if expected_last_session is not None and latest_data_session < expected_last_session:
        return result.iloc[:-1]
    return result

def analyze_institutional_accumulation(df: pd.DataFrame) -> dict[str, Any]:
    """
    Measure observable demand/supply clues described by Minervini.

    This is evidence reporting, not proof of institutional ownership and not
    an independent buy/qualification gate. The book does not prescribe a
    universal numeric threshold or lookback for these observations.
    """
    data = _normalise_daily_ohlcv(df)
    weekly = _completed_weekly_bars(data)
    daily = data.copy()

    if len(weekly) < 2:
        return {
            "status": "INSUFFICIENT_DATA",
            "qualification_role": "diagnostic_only",
            "weeks_analyzed": int(len(weekly)),
            "up_weeks": 0,
            "down_weeks": 0,
            "average_up_week_volume": None,
            "average_down_week_volume": None,
            "daily_evidence": {"status": "INSUFFICIENT_DATA"},
            "reason": "At least two completed weekly bars are required.",
        }

    # Weekly demand/supply comparison.
    previous_week_close = weekly["Close"].shift(1)
    up_week = weekly["Close"] > previous_week_close
    down_week = weekly["Close"] < previous_week_close
    up_week_volume = weekly.loc[up_week, "Volume"]
    down_week_volume = weekly.loc[down_week, "Volume"]
    average_up_week_volume = (
        float(up_week_volume.mean()) if not up_week_volume.empty else None
    )
    average_down_week_volume = (
        float(down_week_volume.mean()) if not down_week_volume.empty else None
    )
    average_week_volume = float(weekly["Volume"].iloc[1:].mean())
    high_volume_week = weekly["Volume"] > average_week_volume
    up_week_volume_total = float(up_week_volume.sum())
    down_week_volume_total = float(down_week_volume.sum())
    directional_week_volume = up_week_volume_total + down_week_volume_total

    weekly_volume_ratio = (
        average_up_week_volume / average_down_week_volume
        if average_up_week_volume is not None
        and average_down_week_volume not in (None, 0.0)
        else None
    )
    weekly_status = (
        "UP_WEEKS_AVERAGE_VOLUME_HIGHER"
        if average_up_week_volume is not None
        and average_down_week_volume is not None
        and average_up_week_volume > average_down_week_volume
        else "DOWN_WEEKS_AVERAGE_VOLUME_HIGHER"
        if average_up_week_volume is not None
        and average_down_week_volume is not None
        and average_up_week_volume < average_down_week_volume
        else "INCOMPLETE_COMPARISON"
    )

    weekly_return_pct = (weekly["Close"] / previous_week_close - 1.0) * 100.0
    weekly_range = (weekly["High"] - weekly["Low"]).replace(0, np.nan)
    weekly_close_location = (weekly["Close"] - weekly["Low"]) / weekly_range * 100.0

    # Daily demand/supply comparison. The 50-session prior-volume reference is
    # an explicitly disclosed implementation proxy, not a book-mandated rule.
    previous_close = daily["Close"].shift(1)
    up_day = daily["Close"] > previous_close
    down_day = daily["Close"] < previous_close
    up_day_volume = daily.loc[up_day, "Volume"]
    down_day_volume = daily.loc[down_day, "Volume"]
    average_up_day_volume = (
        float(up_day_volume.mean()) if not up_day_volume.empty else None
    )
    average_down_day_volume = (
        float(down_day_volume.mean()) if not down_day_volume.empty else None
    )
    daily_volume_ratio = (
        average_up_day_volume / average_down_day_volume
        if average_up_day_volume is not None
        and average_down_day_volume not in (None, 0.0)
        else None
    )

    prior_50_session_average = daily["Volume"].shift(1).rolling(
        50, min_periods=20
    ).mean()
    above_average_volume = daily["Volume"] > prior_50_session_average
    high_volume_up_days = up_day & above_average_volume
    high_volume_down_days = down_day & above_average_volume

    daily_return_pct = (daily["Close"] / previous_close - 1.0) * 100.0
    daily_range = (daily["High"] - daily["Low"]).replace(0, np.nan)
    daily_close_location = (daily["Close"] - daily["Low"]) / daily_range * 100.0

    valid_volume_reference = prior_50_session_average.notna() & (
        prior_50_session_average > 0
    )
    volume_multiple = (
        daily["Volume"] / prior_50_session_average
    ).where(valid_volume_reference)
    up_volume_multiples = volume_multiple.where(up_day)
    largest_up_volume_multiple = (
        float(up_volume_multiples.max())
        if up_volume_multiples.notna().any()
        else None
    )
    largest_up_day_return_on_above_average_volume = (
        float(daily_return_pct.loc[high_volume_up_days].max())
        if high_volume_up_days.any()
        else None
    )

    # A demand day is considered followed by heavier supply if one of the
    # next five sessions closes down on greater volume than that demand day.
    # Five sessions is a monitoring window chosen by the implementation,
    # not a numeric rule stated by Minervini.
    demand_day_positions = np.flatnonzero(high_volume_up_days.to_numpy())
    heavier_supply_follow_through = 0
    for position in demand_day_positions:
        demand_volume = float(daily["Volume"].iloc[position])
        future = daily.iloc[position + 1: position + 6]
        future_previous_close = daily["Close"].shift(1).iloc[position + 1: position + 6]
        future_down = future["Close"] < future_previous_close
        if bool((future_down & (future["Volume"] > demand_volume)).any()):
            heavier_supply_follow_through += 1

    # Report whether up days are more frequent, without turning it into a
    # hard gate; Minervini describes this as supporting evidence.
    directional_days = int(up_day.sum() + down_day.sum())
    directional_weeks = int(up_week.sum() + down_week.sum())
    daily_up_share = (
        float(up_day.sum() / directional_days * 100.0)
        if directional_days else None
    )
    weekly_up_share = (
        float(up_week.sum() / directional_weeks * 100.0)
        if directional_weeks else None
    )

    return {
        "status": weekly_status,
        "qualification_role": "diagnostic_only",
        "institutional_buying_confirmed": False,
        "weeks_analyzed": int(len(weekly) - 1),
        "up_weeks": int(up_week.sum()),
        "down_weeks": int(down_week.sum()),
        "average_up_week_volume": (
            round(average_up_week_volume, 2)
            if average_up_week_volume is not None else None
        ),
        "average_down_week_volume": (
            round(average_down_week_volume, 2)
            if average_down_week_volume is not None else None
        ),
        "up_to_down_average_volume_ratio": (
            round(weekly_volume_ratio, 3)
            if weekly_volume_ratio is not None else None
        ),
        "up_week_share_of_directional_volume_pct": (
            round(up_week_volume_total / directional_week_volume * 100.0, 2)
            if directional_week_volume > 0 else None
        ),
        "up_week_share_pct": (
            round(weekly_up_share, 2) if weekly_up_share is not None else None
        ),
        "average_weekly_volume_reference": round(average_week_volume, 2),
        "up_weeks_on_above_average_volume": int((up_week & high_volume_week).sum()),
        "down_weeks_on_above_average_volume": int((down_week & high_volume_week).sum()),
        "average_up_week_return_pct": (
            round(float(weekly_return_pct.loc[up_week].mean()), 3)
            if up_week.any() else None
        ),
        "average_down_week_return_pct": (
            round(float(weekly_return_pct.loc[down_week].mean()), 3)
            if down_week.any() else None
        ),
        "average_up_week_close_location_pct": (
            round(float(weekly_close_location.loc[up_week].mean()), 2)
            if up_week.any() else None
        ),
        "average_down_week_close_location_pct": (
            round(float(weekly_close_location.loc[down_week].mean()), 2)
            if down_week.any() else None
        ),
        "daily_evidence": {
            "status": (
                "UP_DAY_AVERAGE_VOLUME_HIGHER"
                if average_up_day_volume is not None
                and average_down_day_volume is not None
                and average_up_day_volume > average_down_day_volume
                else "DOWN_DAY_AVERAGE_VOLUME_HIGHER"
                if average_up_day_volume is not None
                and average_down_day_volume is not None
                and average_up_day_volume < average_down_day_volume
                else "INCOMPLETE_COMPARISON"
            ),
            "sessions_analyzed": int(max(len(daily) - 1, 0)),
            "up_days": int(up_day.sum()),
            "down_days": int(down_day.sum()),
            "up_day_share_pct": (
                round(daily_up_share, 2) if daily_up_share is not None else None
            ),
            "average_up_day_volume": (
                round(average_up_day_volume, 2)
                if average_up_day_volume is not None else None
            ),
            "average_down_day_volume": (
                round(average_down_day_volume, 2)
                if average_down_day_volume is not None else None
            ),
            "up_to_down_average_volume_ratio": (
                round(daily_volume_ratio, 3)
                if daily_volume_ratio is not None else None
            ),
            "up_days_on_above_prior_50_session_volume": int(high_volume_up_days.sum()),
            "down_days_on_above_prior_50_session_volume": int(high_volume_down_days.sum()),
            "largest_up_day_volume_multiple_of_prior_50_session_average": (
                round(largest_up_volume_multiple, 3)
                if largest_up_volume_multiple is not None else None
            ),
            "largest_up_day_return_on_above_average_volume_pct": (
                round(largest_up_day_return_on_above_average_volume, 3)
                if largest_up_day_return_on_above_average_volume is not None else None
            ),
            "demand_days_followed_by_heavier_down_volume_within_5_sessions": int(
                heavier_supply_follow_through
            ),
            "average_up_day_close_location_pct": (
                round(float(daily_close_location.loc[up_day].mean()), 2)
                if up_day.any() else None
            ),
            "average_down_day_close_location_pct": (
                round(float(daily_close_location.loc[down_day].mean()), 2)
                if down_day.any() else None
            ),
            "volume_reference": "PRIOR_50_COMPLETED_DAILY_SESSIONS",
        },
        "methodology_notes": [
            "Price spikes on unusually high volume, especially off correction lows and on the right side of a base, are evidence consistent with institutional demand.",
            "More frequent/larger up days and weeks on higher volume, contrasted with lower-volume pullbacks, are constructive demand/supply evidence.",
            "A demand day followed by heavier-volume down days is reported as a warning sign.",
            "The prior-50-session daily volume reference and five-session follow-through window are implementation choices, not numeric rules prescribed by the book.",
            "This diagnostic cannot identify who traded, prove institutional ownership, or confirm a buy signal.",
        ],
        "volume_reference_scope": "ALL_AVAILABLE_COMPLETED_WEEKS_EXCLUDING_FIRST_COMPARISON_BAR",
        "reason": (
            "Observable daily and weekly price/volume evidence only; "
            "institutional participation is inferred, not directly observed."
        ),
    }

__all__ = ["analyze_institutional_accumulation"]
