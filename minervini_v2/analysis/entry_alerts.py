"""
Live entry-alert engine.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import math
import pandas as pd

from minervini_v2.data.market_time import session_for_time, next_trading_day


@dataclass
class EntryAlert:
    symbol: str
    updated_at: object

    last_price: float
    last_high: float
    last_low: float
    last_close: float
    last_volume: float

    pivot_price: float
    breakout_price: float

    entry_zone_low: float
    entry_zone_high: float

    stop_loss: float
    stop_distance_pct: float
    risk_per_share: float

    atr: float
    atr_target_multiple: float
    target: float
    target_gain_pct: float
    reward_risk: float

    nearest_resistance: Optional[float]
    resistance_within_target: bool
    partial_target: Optional[float]

    breakout_volume_ratio: Optional[float]
    volume_confirmed: bool

    alert_type: str
    alert_message: str
    pivot_source: str

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_dt_index(index: pd.Index) -> pd.DatetimeIndex:
    dt_idx = pd.to_datetime(index, errors="coerce")
    if isinstance(dt_idx, pd.DatetimeIndex) and dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert("America/New_York").tz_localize(None)
    return pd.DatetimeIndex(dt_idx.normalize())


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    required = ["open", "high", "low", "close", "volume"]
    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    out = df.copy()

    if isinstance(out.index, pd.DatetimeIndex):
        out.index = _normalize_dt_index(out.index)
        out.index.name = "date"
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]

    for column in required:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out = out.dropna(subset=required)
    return out


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    return true_range.rolling(period, min_periods=period).mean()


def _round_price(price: float, tick: float = 0.01) -> float:
    if tick <= 0:
        return float(price)

    return float(round(price / tick) * tick)


def _detect_pivot(
    df: pd.DataFrame,
    final_contraction_lookback: int = 5,
    pivot_buffer: float = 0.10,
    tick_size: float = 0.01,
) -> tuple[float, str]:
    high = df["high"]

    prior_highs = high.iloc[
        -final_contraction_lookback - 1 : -1
    ]

    if prior_highs.empty:
        raise ValueError(
            "Insufficient prior bars to determine the pivot."
        )

    pivot = float(prior_highs.max())
    breakout_price = pivot + pivot_buffer

    return _round_price(breakout_price, tick_size), "final_contraction_high"


def _detect_stop_loss(
    df: pd.DataFrame,
    lookback: int = 10,
    atr_period: int = 14,
    stop_buffer_atr: float = 0.25,
    tick_size: float = 0.01,
    exclude_latest_bar: bool = True,
) -> tuple[float, float, str]:
    stop_data = df.iloc[:-1] if exclude_latest_bar else df
    if len(stop_data) < max(lookback, atr_period):
        raise ValueError("Insufficient completed bars to determine stop loss.")

    low = stop_data["low"]
    atr = _atr(stop_data, period=atr_period)
    atr_value = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0
    recent_low = float(low.iloc[-lookback:].min())
    buffer = atr_value * stop_buffer_atr
    structural_stop = _round_price(recent_low - buffer, tick_size)

    return structural_stop, atr_value, "structural_low"


def _detect_nearest_resistance(
    df: pd.DataFrame,
    entry_price: float,
    target: float,
    lookback: int = 60,
    min_distance_pct: float = 0.50,
    tick_size: float = 0.01,
) -> Optional[float]:
    high = df["high"]

    if len(df) < 5:
        return None

    candidates: list[float] = []
    recent_highs = high.iloc[-lookback - 1:-1]

    for value in recent_highs:
        candidate = float(value)

        if candidate <= entry_price:
            continue

        if candidate >= target:
            continue

        distance_pct = (
            (candidate - entry_price) / entry_price * 100.0
        )

        if distance_pct < min_distance_pct:
            continue

        candidates.append(candidate)

    if not candidates:
        return None

    return _round_price(min(candidates), tick_size)


def calculate_entry_alert(
    df: pd.DataFrame,
    symbol: str = "SYMBOL",
    final_contraction_lookback: int = 5,
    pivot_buffer: float = 0.10,
    pivot_price: Optional[float] = None,
    pivot_source_override: Optional[str] = None,
    entry_zone_pct: float = 5.0,
    stop_lookback: int = 10,
    stop_buffer_atr: float = 0.25,
    max_stop_pct: float = 8.0,
    atr_period: int = 14,
    atr_target_multiple: float = 3.0,
    volume_lookback: int = 50,
    breakout_volume_ratio: float = 1.00,
    resistance_lookback: int = 60,
    resistance_buffer_atr: float = 0.10,
    min_resistance_distance_pct: float = 0.50,
    minimum_reward_risk: float = 1.50,
    tick_size: float = 0.01,
    exclude_latest_bar_from_stop: bool = True,
) -> EntryAlert:
    data = _prepare_df(df)

    needed_bars = max(
        final_contraction_lookback + 2,
        stop_lookback + 2,
        atr_period + 5,
        volume_lookback + 2,
        resistance_lookback + 2,
    )

    if len(data) < needed_bars:
        raise ValueError(
            f"Need at least {needed_bars} bars; received {len(data)}."
        )

    last_idx = data.index[-1]

    last_price = float(data["close"].loc[last_idx])
    last_high = float(data["high"].loc[last_idx])
    last_low = float(data["low"].loc[last_idx])
    last_close = float(data["close"].loc[last_idx])
    last_volume = float(data["volume"].loc[last_idx])

    if pivot_price is not None:
        pivot_value = float(pivot_price)
        if not math.isfinite(pivot_value) or pivot_value <= 0:
            raise ValueError("pivot_price must be a finite positive number")
        resolved_pivot = _round_price(pivot_value, tick_size)
        breakout_price = _round_price(resolved_pivot + pivot_buffer, tick_size)
        pivot_source = pivot_source_override or "vcp_pivot"
    else:
        breakout_price, pivot_source = _detect_pivot(
            data,
            final_contraction_lookback=final_contraction_lookback,
            pivot_buffer=pivot_buffer,
            tick_size=tick_size,
        )
        resolved_pivot = _round_price(breakout_price - pivot_buffer, tick_size)

    entry_zone_low = breakout_price
    entry_zone_high = _round_price(
        breakout_price * (1 + entry_zone_pct / 100.0),
        tick_size,
    )

    structural_stop, atr_value, _ = _detect_stop_loss(
        data,
        lookback=stop_lookback,
        atr_period=atr_period,
        stop_buffer_atr=stop_buffer_atr,
        tick_size=tick_size,
        exclude_latest_bar=exclude_latest_bar_from_stop,
    )

    max_stop_price = _round_price(
        breakout_price * (1 - max_stop_pct / 100.0),
        tick_size,
    )

    structural_stop_valid = structural_stop < breakout_price
    structural_stop_within_limit = structural_stop >= max_stop_price

    if structural_stop_valid and structural_stop_within_limit:
        stop_loss = structural_stop
    else:
        stop_loss = max_stop_price

    risk_per_share = breakout_price - stop_loss

    if risk_per_share <= 0:
        raise ValueError(
            "Invalid stop calculation: breakout price must be above stop loss."
        )

    stop_distance_pct = risk_per_share / breakout_price * 100.0

    if atr_value <= 0:
        raise ValueError("ATR is not available or is invalid.")

    target = _round_price(
        breakout_price + atr_value * atr_target_multiple,
        tick_size,
    )

    target_gain_pct = (
        (target - breakout_price) / breakout_price * 100.0
    )

    reward_risk = (
        (target - breakout_price) / risk_per_share
    )

    nearest_resistance = _detect_nearest_resistance(
        df=data,
        entry_price=breakout_price,
        target=target,
        lookback=resistance_lookback,
        min_distance_pct=min_resistance_distance_pct,
        tick_size=tick_size,
    )

    resistance_within_target = bool(
        nearest_resistance is not None
        and breakout_price < nearest_resistance < target
    )

    partial_target: Optional[float] = None

    if resistance_within_target:
        resistance_buffer = atr_value * resistance_buffer_atr
        candidate_partial_target = _round_price(
            nearest_resistance - resistance_buffer,
            tick_size,
        )

        if candidate_partial_target > breakout_price:
            partial_target = candidate_partial_target

    average_volume = data["volume"].shift(1).rolling(
        volume_lookback,
        min_periods=volume_lookback,
    ).mean()

    average_volume_value = float(average_volume.loc[last_idx])

    breakout_volume_ratio_value: Optional[float] = None
    volume_confirmed = False

    if average_volume_value > 0:
        breakout_volume_ratio_value = (
            last_volume / average_volume_value
        )
        volume_confirmed = bool(
            breakout_volume_ratio_value > breakout_volume_ratio
        )

    if last_price <= stop_loss:
        alert_type = "STOP_LOSS_REACHED"
        alert_message = (
            f"Price reached stop-loss reference {stop_loss:.2f}."
        )

    elif last_price >= target:
        alert_type = "TARGET_REACHED"
        alert_message = (
            f"Price reached ATR target {target:.2f}."
        )

    elif last_price < entry_zone_low:
        if last_price >= entry_zone_low * 0.98:
            alert_type = "APPROACHING_BREAKOUT"
            alert_message = (
                f"Price is approaching breakout level {breakout_price:.2f}."
            )
        else:
            alert_type = "BELOW_BREAKOUT"
            alert_message = (
                f"Price is below breakout level {breakout_price:.2f}."
            )

    elif last_price <= entry_zone_high:
        if volume_confirmed:
            alert_type = "BREAKOUT_VOLUME_CONFIRMED"
            alert_message = (
                f"Price crossed {breakout_price:.2f} with volume expansion. "
                f"Entry zone: {entry_zone_low:.2f}-{entry_zone_high:.2f}."
            )
        else:
            alert_type = "BREAKOUT_VOLUME_NOT_CONFIRMED"
            alert_message = (
                f"Price crossed {breakout_price:.2f}, but volume has not "
                "expanded enough."
            )

    else:
        alert_type = "EXTENDED_ABOVE_ENTRY_ZONE"
        alert_message = (
            f"Price is above entry zone "
            f"{entry_zone_low:.2f}-{entry_zone_high:.2f}."
        )

    if not structural_stop_valid:
        alert_message += " Structural stop is invalid."
    elif not structural_stop_within_limit:
        alert_message += (
            " Structural stop is wider than the maximum allowed risk; "
            "alert quality is weak."
        )

    if reward_risk < minimum_reward_risk:
        alert_message += (
            " ATR target does not offer acceptable reward relative to risk."
        )

    if resistance_within_target:
        alert_message += (
            f" Nearby resistance at {nearest_resistance:.2f} may slow the move."
        )

    return EntryAlert(
        symbol=symbol,
        updated_at=last_idx,
        last_price=last_price,
        last_high=last_high,
        last_low=last_low,
        last_close=last_close,
        last_volume=last_volume,
        pivot_price=resolved_pivot,
        breakout_price=breakout_price,
        entry_zone_low=entry_zone_low,
        entry_zone_high=entry_zone_high,
        stop_loss=stop_loss,
        stop_distance_pct=float(stop_distance_pct),
        risk_per_share=float(risk_per_share),
        atr=atr_value,
        atr_target_multiple=atr_target_multiple,
        target=target,
        target_gain_pct=float(target_gain_pct),
        reward_risk=float(reward_risk),
        nearest_resistance=nearest_resistance,
        resistance_within_target=resistance_within_target,
        partial_target=partial_target,
        breakout_volume_ratio=breakout_volume_ratio_value,
        volume_confirmed=volume_confirmed,
        alert_type=alert_type,
        alert_message=alert_message,
        pivot_source=pivot_source,
    )


class LiveEntryAlertMonitor:
    """
    Live entry-alert monitor.
    """

    def __init__(
        self,
        historical_df: pd.DataFrame,
        symbol: str,
        **kwargs,
    ):
        self.symbol = symbol
        self.historical_df = _prepare_df(historical_df)
        self.base_df = self.historical_df.copy()
        self.current_df = self.base_df
        self.current_session_date = None
        self.default_kwargs = kwargs
        self.latest_alert: Optional[EntryAlert] = None

    def _build_live_df(
        self,
        timestamp,
        price: float,
        high: float,
        low: float,
        volume: float,
        open_price: Optional[float] = None,
    ) -> pd.DataFrame:
        numeric_values = [price, high, low, volume]
        if open_price is not None:
            numeric_values.append(open_price)
        if not all(math.isfinite(float(value)) for value in numeric_values):
            raise ValueError("Live OHLCV values must be finite numbers.")

        if any(value <= 0 for value in (price, high, low)):
            raise ValueError("Live price values must be positive.")
        if open_price is not None and open_price <= 0:
            raise ValueError("Live open price must be positive.")
        if high < low:
            raise ValueError("Live high cannot be lower than live low.")

        if volume < 0:
            raise ValueError("Live volume must be non-negative.")

        if open_price is not None:
            high = max(high, open_price)
            low = min(low, open_price)

        high = max(high, price)
        low = min(low, price)

        if isinstance(timestamp, (int, float)):
            ts = pd.to_datetime(timestamp, unit="s", utc=True)
        else:
            ts = pd.Timestamp(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        local_ts = ts.tz_convert("America/New_York")
        session_date = local_ts.date()
        session = session_for_time(local_ts.to_pydatetime())
        if session in {"OVERNIGHT", "MAINTENANCE"} and local_ts.hour >= 20:
            session_date = next_trading_day(session_date)
        ts = pd.Timestamp(session_date)
        if self.current_session_date is not None and ts != self.current_session_date:
            self.base_df = self.current_df.copy()
        self.current_session_date = ts

        live_row = pd.DataFrame(
            {
                "open": [float(open_price) if open_price is not None else price],
                "high": [high],
                "low": [low],
                "close": [price],
                "volume": [volume],
            },
            index=pd.DatetimeIndex([ts], name="date"),
        )

        combined = pd.concat([self.base_df, live_row])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        self.current_df = combined
        return combined

    def update_live(
        self,
        timestamp,
        price: float,
        high: float,
        low: float,
        volume: float,
        open_price: Optional[float] = None,
        **kwargs,
    ) -> EntryAlert:
        effective_kwargs = {
            **self.default_kwargs,
            **kwargs,
        }

        live_df = self._build_live_df(
            timestamp=timestamp,
            price=price,
            high=high,
            low=low,
            volume=volume,
            open_price=open_price,
        )

        effective_kwargs.setdefault("exclude_latest_bar_from_stop", True)
        alert = calculate_entry_alert(
            df=live_df,
            symbol=self.symbol,
            **effective_kwargs,
        )

        self.latest_alert = alert
        return alert

    def get_latest_alert(self) -> Optional[EntryAlert]:
        return self.latest_alert
