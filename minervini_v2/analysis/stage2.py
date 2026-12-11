"""Mark Minervini Stage 2 transition evidence; not an independent gate.

The first three transition criteria (price/MA150/MA200 alignment and rising
MA200) are already evaluated by this project's seven-rule Trend Template.
The remaining evidence is higher highs/higher lows and stronger volume on
advancing weeks than pullbacks. The source supplies no fixed swing window or
numeric high-volume threshold, so this module reports evidence only.
"""
from __future__ import annotations
from datetime import timedelta
from typing import Any
import numpy as np
import pandas as pd
from minervini_v2.data.market_time import current_trading_week_is_complete,last_trading_day_of_week,today_et


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    cols={str(c).strip().lower():c for c in df.columns}
    missing={"close","volume"}.difference(cols)
    if missing:
        raise ValueError(f"Missing required Stage 2 columns: {sorted(missing)}")
    selected=["close","volume"]+[c for c in ("high","low") if c in cols]
    data=df[[cols[c] for c in selected]].copy()
    data.columns=selected
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Stage 2 requires a DatetimeIndex")
    data=data.sort_index()
    data=data[~data.index.duplicated(keep="last")]
    for c in selected:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data=data.dropna(subset=["close","volume"])
    if not np.isfinite(data[selected].to_numpy(dtype=float)).all():
        raise ValueError("Stage 2 prices and volume must be finite")
    if (data["close"] <= 0).any() or (data["volume"] < 0).any():
        raise ValueError("Stage 2 close must be positive and volume non-negative")
    return data


def _completed_weekly(data: pd.DataFrame) -> pd.DataFrame:
    agg={"close":"last","volume":"sum"}
    if "high" in data:
        agg["high"] = "max"
    if "low" in data:
        agg["low"] = "min"
    weekly=data.resample("W-FRI").agg(agg).dropna(subset=["close"])
    today=today_et()
    week_end=today+timedelta(days=4-today.weekday())
    if not current_trading_week_is_complete() and not weekly.empty and weekly.index[-1].date()==week_end:
        weekly=weekly.iloc[:-1]
    elif not weekly.empty:
        expected=last_trading_day_of_week(weekly.index[-1].date())
        if expected is not None and data.index[-1].date() < expected:
            weekly = weekly.iloc[:-1]
    return weekly


def _trailing_true_count(values: pd.Series) -> int:
    """Count consecutive True weekly observations ending at the latest week."""
    count = 0
    for value in reversed(values.fillna(False).tolist()):
        if not bool(value):
            break
        count += 1
    return count


def check_stage2(df: pd.DataFrame, stage1_result: dict[str,Any] | None=None,
                 weekly_history_df: pd.DataFrame | None=None) -> dict[str,Any]:
    """Return descriptive transition evidence; pipeline assigns TT 7/7 qualification."""
    source=weekly_history_df if weekly_history_df is not None else df
    weekly=_completed_weekly(_normalize_ohlcv(source))
    conditions={
        "higher_highs":None,
        "higher_lows":None,
        "up_week_volume_stronger_than_down_week_volume":None,
        "more_up_weeks_on_above_average_volume":None,
    }
    evidence={}
    if len(weekly)>=2:
        last,prior=weekly.iloc[-1],weekly.iloc[-2]
        swings="high" in weekly.columns and "low" in weekly.columns
        hh_series = weekly["high"] > weekly["high"].shift(1) if swings else None
        hl_series = weekly["low"] > weekly["low"].shift(1) if swings else None
        hh=bool(hh_series.iloc[-1]) if swings else None
        hl=bool(hl_series.iloc[-1]) if swings else None
        conditions["higher_highs"],conditions["higher_lows"]=hh,hl
        up=weekly["close"]>weekly["close"].shift(1)
        down=weekly["close"]<weekly["close"].shift(1)
        uv,dv=weekly.loc[up,"volume"],weekly.loc[down,"volume"]
        ua=float(uv.mean()) if not uv.empty else None
        da=float(dv.mean()) if not dv.empty else None
        cmp=ua>da if ua is not None and da is not None else None
        conditions["up_week_volume_stronger_than_down_week_volume"]=cmp

        average_weekly_volume = float(weekly["volume"].mean())
        above_average_volume = weekly["volume"] > average_weekly_volume
        up_high_volume_weeks = int((up & above_average_volume).sum())
        down_high_volume_weeks = int((down & above_average_volume).sum())
        more_up_high_volume_weeks = up_high_volume_weeks > down_high_volume_weeks
        conditions["more_up_weeks_on_above_average_volume"] = more_up_high_volume_weeks

        consecutive_higher_highs = _trailing_true_count(hh_series) if swings else None
        consecutive_higher_lows = _trailing_true_count(hl_series) if swings else None
        consecutive_higher_high_and_low = (
            _trailing_true_count(hh_series & hl_series) if swings else None
        )
        evidence={
            "latest_completed_week_higher_high":hh,
            "latest_completed_week_higher_low":hl,
            "consecutive_higher_high_weeks":consecutive_higher_highs,
            "consecutive_higher_low_weeks":consecutive_higher_lows,
            "consecutive_higher_high_and_low_weeks":consecutive_higher_high_and_low,
            "up_weeks":int(up.sum()),
            "down_weeks":int(down.sum()),
            "average_up_week_volume":round(ua,2) if ua is not None else None,
            "average_down_week_volume":round(da,2) if da is not None else None,
            "average_up_week_volume_exceeds_down":cmp,
            "average_weekly_volume_reference":round(average_weekly_volume,2),
            "volume_reference_scope":"ALL_AVAILABLE_COMPLETED_WEEKS",
            "up_weeks_on_above_average_volume":up_high_volume_weeks,
            "down_weeks_on_above_average_volume":down_high_volume_weeks,
            "more_up_weeks_on_above_average_volume":more_up_high_volume_weeks,
        }
    else:
        evidence={"available":False,"reason":"At least two completed weekly bars are required."}
    return {"status":"TRANSITION_EVIDENCE_ONLY","passed":None,"qualification_role":"diagnostic_only",
            "stage1_context_available": bool((stage1_result or {}).get("available")),
            "qualification_source":"trend_template_7_of_7","conditions":conditions,
            "transition_evidence":evidence,"weekly_bars":int(len(weekly)),
            "volume_note":"Above-average weekly volume uses the mean of all available completed weekly bars as a transparent diagnostic reference; it is not a source-mandated fixed window or an added gate.",
            "reason":"Moving-average criteria are evaluated once by Trend Template 7/7; higher-high/higher-low sequences and volume evidence remain diagnostic."}


__all__=["check_stage2"]
