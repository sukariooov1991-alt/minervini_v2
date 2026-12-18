"""
Live entry-alert engine.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import math
import pandas as pd

from minervini_v2.data.market_time import session_for_time, next_trading_day
from .trade_plan import generate_trade_plan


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
    target_2: float
    target_3: float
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
    valid_plan: bool
    status: str
    setup_type: str
    trailing_stop_sma50: float
    volume_is_live: bool = False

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
    if not all(
        math.isfinite(float(value))
        for value in out[required].to_numpy().ravel()
    ):
        raise ValueError("OHLCV data must contain only finite values")
    return out


def _round_price(price: float, tick: float = 0.01) -> float:
    if tick <= 0:
        return float(price)

    return float(round(price / tick) * tick)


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


def _merge_live_bar(
    base_df: pd.DataFrame,
    session_date: pd.Timestamp,
    open_price: float,
    high: float,
    low: float,
    price: float,
    volume: float,
) -> pd.DataFrame:
    """
    Merge a live quote into the daily bar without discarding a completed
    Yahoo candle when monitoring starts during the same day's after-hours.
    """
    base = base_df
    if session_date in base.index:
        historical = base.loc[session_date]
        if isinstance(historical, pd.DataFrame):
            historical = historical.iloc[-1]
        open_price = float(historical["open"])
        high = max(high, float(historical["high"]), price, open_price)
        low = min(low, float(historical["low"]), price, open_price)
        volume = max(volume, float(historical["volume"]))
        base = base.drop(index=session_date)

    live_row = pd.DataFrame(
        {
            "open": [float(open_price)],
            "high": [float(high)],
            "low": [float(low)],
            "close": [float(price)],
            "volume": [float(volume)],
        },
        index=pd.DatetimeIndex([session_date], name="date"),
    )
    combined = pd.concat([base, live_row])
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def calculate_entry_alert(
    df: pd.DataFrame,
    symbol: str = "SYMBOL",
    setup_type: str = "VCP",
    max_risk_pct: float = 7.0,
    buy_zone_pct: float = 5.0,
    atr_period: int = 14,
    volume_lookback: int = 50,
    breakout_volume_ratio: float = 1.40,
    resistance_lookback: int = 60,
    resistance_buffer_atr: float = 0.10,
    min_resistance_distance_pct: float = 0.50,
    tick_size: float = 0.01,
    market_session: Optional[str] = None,
    volume_is_live: bool = False,
    vcp_pivot_price: float | None = None,
    vcp_stop_price: float | None = None,
    pullback_entry_price: float | None = None,
    pullback_stop_loss: float | None = None,
    indicator_df: pd.DataFrame | None = None,
) -> EntryAlert:
    if volume_lookback < 1 or resistance_lookback < 1:
        raise ValueError("Volume and resistance lookbacks must be positive")
    if tick_size <= 0 or breakout_volume_ratio < 0:
        raise ValueError("Tick size must be positive and volume ratio non-negative")
    if resistance_buffer_atr < 0 or min_resistance_distance_pct < 0:
        raise ValueError("Resistance buffers must be non-negative")
    buy_zone_pct = float(buy_zone_pct)

    data = _prepare_df(df)
    indicator_data = _prepare_df(indicator_df) if indicator_df is not None else data
    plan = generate_trade_plan(
        indicator_data,
        setup_type=setup_type,
        max_risk_pct=max_risk_pct,
        buy_zone_pct=buy_zone_pct,
        atr_period=atr_period,
        vcp_pivot_price=vcp_pivot_price,
        vcp_stop_price=vcp_stop_price,
        pullback_entry_price=pullback_entry_price,
        pullback_stop_loss=pullback_stop_loss,
    )
    if "entry" not in plan or "risk_management" not in plan:
        raise ValueError(plan.get("reason") or "Unable to calculate a trade plan")

    entry_data = plan["entry"]
    risk_data = plan["risk_management"]
    targets = plan.get("targets") or {}
    entry_price = float(entry_data["entry_price"])
    stop_loss = float(risk_data["stop_loss"])
    risk_per_share = float(risk_data["risk_per_share"])
    stop_distance_pct = float(risk_data["risk_pct"])
    atr_value = float(risk_data.get("atr", risk_data.get("atr_14")))
    trailing_stop_sma50 = float(risk_data["trailing_stop_sma50"])
    if atr_value <= 0:
        raise ValueError("ATR is not available or is invalid")

    target_1 = float(targets.get("target_1", entry_price + 1.5 * atr_value))
    target_2 = float(targets.get("target_2", entry_price + 2.5 * atr_value))
    target_3 = float(targets.get("target_3", entry_price + 4.0 * atr_value))

    last_idx = data.index[-1]
    last_row = data.iloc[-1]
    last_price = float(last_row["close"])
    last_high = float(last_row["high"])
    last_low = float(last_row["low"])
    last_volume = float(last_row["volume"])
    entry_zone_low = float(entry_data.get("buy_zone_min", entry_price))
    buy_zone_max = entry_data.get("buy_zone_max")
    if buy_zone_max is None:
        buy_zone_max = entry_price * (1 + buy_zone_pct / 100.0)
    entry_zone_high = float(buy_zone_max)

    if indicator_df is not None:
        volume_history = indicator_data["volume"].tail(volume_lookback)
        average_volume_value = (
            float(volume_history.mean())
            if len(volume_history) >= volume_lookback else float("nan")
        )
    else:
        average_volume = data["volume"].shift(1).rolling(
            volume_lookback,
            min_periods=volume_lookback,
        ).mean()
        average_volume_value = float(average_volume.iloc[-1])
    volume_ratio = (
        last_volume / average_volume_value
        if math.isfinite(average_volume_value) and average_volume_value > 0
        else None
    )
    regular_session = (
        market_session is None
        or str(market_session).upper() == "REGULAR"
    )
    volume_confirmed = bool(
        regular_session
        and volume_is_live
        and volume_ratio is not None
        and volume_ratio > breakout_volume_ratio
    )

    nearest_resistance = _detect_nearest_resistance(
        df=indicator_data,
        entry_price=entry_price,
        target=target_3,
        lookback=resistance_lookback,
        min_distance_pct=min_resistance_distance_pct,
        tick_size=tick_size,
    )
    resistance_within_target = bool(
        nearest_resistance is not None
        and entry_price < nearest_resistance < target_3
    )
    partial_target = None
    if resistance_within_target:
        candidate = _round_price(
            nearest_resistance - atr_value * resistance_buffer_atr,
            tick_size,
        )
        if candidate > entry_price:
            partial_target = candidate

    reward_risk = (
        (target_1 - entry_price) / risk_per_share
        if risk_per_share > 0 else 0.0
    )
    target_gain_pct = (target_1 - entry_price) / entry_price * 100.0
    valid_plan = bool(plan.get("valid_plan"))
    if not valid_plan:
        status = "Invalid_Plan"
    elif last_price < entry_price:
        status = "Waiting_Trigger"
    elif last_price <= entry_zone_high:
        status = "In_Buy_Zone"
    else:
        status = "Extended"

    if not valid_plan:
        alert_type = "INVALID_PLAN"
        alert_message = str(plan.get("reason") or "Trade plan exceeds the maximum risk.")
    elif last_price <= stop_loss:
        alert_type = "STOP_LOSS_REACHED"
        alert_message = f"Price reached the reference stop loss {stop_loss:.2f}."
    elif last_price >= target_1:
        alert_type = "TARGET_1_REACHED"
        alert_message = f"Price reached the first ATR target {target_1:.2f}."
    elif status == "Waiting_Trigger":
        alert_type = "WAITING_TRIGGER"
        alert_message = f"Waiting for price to reach the entry trigger {entry_price:.2f}."
    elif status == "In_Buy_Zone":
        alert_type = "IN_BUY_ZONE"
        alert_message = f"Price is within the buy zone {entry_zone_low:.2f}-{entry_zone_high:.2f}."
    else:
        alert_type = "EXTENDED_ABOVE_ENTRY_ZONE"
        alert_message = f"Price is above the buy zone {entry_zone_low:.2f}-{entry_zone_high:.2f}."

    if resistance_within_target:
        alert_message += f" Nearby resistance at {nearest_resistance:.2f} may slow the move."

    normalized_setup = str(setup_type).strip().upper()
    pivot_source = (
        "VCP_FINAL_CONTRACTION_PIVOT"
        if normalized_setup == "VCP"
        else "PULLBACK_PREVIOUS_DAY_HIGH"
    )
    return EntryAlert(
        symbol=symbol,
        updated_at=last_idx,
        last_price=last_price,
        last_high=last_high,
        last_low=last_low,
        last_close=last_price,
        last_volume=last_volume,
        pivot_price=_round_price(entry_price, tick_size),
        breakout_price=_round_price(entry_price, tick_size),
        entry_zone_low=_round_price(entry_zone_low, tick_size),
        entry_zone_high=_round_price(entry_zone_high, tick_size),
        stop_loss=_round_price(stop_loss, tick_size),
        stop_distance_pct=stop_distance_pct,
        risk_per_share=risk_per_share,
        atr=atr_value,
        atr_target_multiple=1.5,
        target=_round_price(target_1, tick_size),
        target_2=_round_price(target_2, tick_size),
        target_3=_round_price(target_3, tick_size),
        target_gain_pct=target_gain_pct,
        reward_risk=reward_risk,
        nearest_resistance=nearest_resistance,
        resistance_within_target=resistance_within_target,
        partial_target=partial_target,
        breakout_volume_ratio=volume_ratio,
        volume_confirmed=volume_confirmed,
        alert_type=alert_type,
        alert_message=alert_message,
        pivot_source=pivot_source,
        valid_plan=valid_plan,
        status=status,
        setup_type=normalized_setup,
        trailing_stop_sma50=trailing_stop_sma50,
        volume_is_live=bool(volume_is_live),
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
        self.current_session = None
        self.last_regular_df = self.base_df.copy()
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
        reset_base = (
            self.current_session_date is not None
            and (
                ts != self.current_session_date
                or (session == "REGULAR" and self.current_session != "REGULAR")
                or (session == "AFTER_HOURS" and self.current_session == "REGULAR")
            )
        )
        if reset_base:
            self.base_df = self.last_regular_df.copy()
            # Keep indicator inputs anchored to completed Yahoo candles.
            # The exchange's live daily bar is used only for quote fields.
        self.current_session_date = ts
        self.current_session = session

        open_value = float(open_price) if open_price is not None else float(price)
        combined = _merge_live_bar(
            self.base_df,
            ts,
            open_value,
            float(high),
            float(low),
            float(price),
            float(volume),
        )
        self.current_df = combined
        if session == "REGULAR":
            self.last_regular_df = combined.copy()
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
        provided_session = kwargs.pop("session", None)
        volume_available = bool(kwargs.pop("volume_available", False))
        live_df = self._build_live_df(
            timestamp=timestamp,
            price=price,
            high=high,
            low=low,
            volume=volume,
            open_price=open_price,
        )
        market_session = provided_session or self.current_session
        effective_kwargs = {
            **self.default_kwargs,
            **kwargs,
            "market_session": market_session,
            "volume_is_live": volume_available,
        }

        alert = calculate_entry_alert(
            df=live_df,
            indicator_df=self.historical_df,
            symbol=self.symbol,
            **effective_kwargs,
        )

        self.latest_alert = alert
        return alert

    def get_latest_alert(self) -> Optional[EntryAlert]:
        return self.latest_alert
