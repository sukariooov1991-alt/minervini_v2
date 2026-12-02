"""Longbridge live quote adapter (Yahoo remains the historical data source)."""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timezone
from typing import Callable, Dict, Optional
from zoneinfo import ZoneInfo

from minervini_v2.data.market_time import next_trading_day, session_for_time


class LongbridgeLiveProvider:
    """Receive quote pushes and update registered live-entry monitors."""

    def __init__(self, on_alert: Optional[Callable[[str, object], None]] = None):
        self._context = None
        self._monitors: Dict[str, object] = {}
        self._symbol_aliases: Dict[str, str] = {}
        self._subscribed_symbols: set[str] = set()
        self._latest_fields: Dict[str, dict] = {}
        self._session_dates: Dict[str, object] = {}
        self._first_quote_logged: set[str] = set()
        self.on_alert = on_alert

    def _ensure_context(self):
        if self._context is not None:
            return
        try:
            from longbridge.openapi import Config, QuoteContext, SubType
        except ImportError as exc:
            raise ImportError(
                "longbridge is not installed. Install it with: pip install longbridge"
            ) from exc

        # Longbridge US overnight quotes are included with US LV1, but the
        # SDK requires this opt-in flag for both pull and push quote streams.
        os.environ.setdefault("LONGBRIDGE_ENABLE_OVERNIGHT", "true")
        self._sub_type = SubType.Quote
        self._context = QuoteContext(Config.from_apikey_env())
        self._context.set_on_quote(self._on_quote)

    @staticmethod
    def normalize_symbol(symbol: str) -> str:
        normalized = str(symbol).strip().upper()
        if not normalized:
            raise ValueError("symbol must be a non-empty string")
        base = normalized[:-3] if normalized.endswith(".US") else normalized
        if "-" in base:
            ticker, share_class = base.rsplit("-", 1)
            if ticker and len(share_class) == 1 and share_class.isalpha():
                base = f"{ticker}.{share_class}"
        return f"{base}.US"

    @classmethod
    def _normalize_symbol(cls, symbol: str) -> str:
        return cls.normalize_symbol(symbol)

    @staticmethod
    def canonical_symbol(symbol: str) -> str:
        normalized = str(symbol).strip().upper()
        if normalized.endswith(".US"):
            normalized = normalized[:-3]
        if "." in normalized:
            ticker, share_class = normalized.rsplit(".", 1)
            if ticker and len(share_class) == 1 and share_class.isalpha():
                normalized = f"{ticker}-{share_class}"
        return normalized

    @staticmethod
    def _value(event: object, name: str):
        value = getattr(event, name, None)
        if value in (None, ""):
            return None
        return value

    @staticmethod
    def _valid_quote_number(value, *, allow_zero: bool = False) -> Optional[float]:
        """Return a finite quote number, rejecting invalid provider sentinels."""
        if value in (None, ""):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(number):
            return None
        if number < 0 or (number == 0 and not allow_zero):
            return None
        return number

    def register_monitor(self, symbol: str, monitor: object) -> None:
        normalized = self.normalize_symbol(symbol)
        canonical = self.canonical_symbol(symbol)
        self._monitors[normalized] = monitor
        self._symbol_aliases[normalized] = canonical

    def unregister_monitor(self, symbol: str) -> None:
        normalized = self.normalize_symbol(symbol)
        self._monitors.pop(normalized, None)
        self._symbol_aliases.pop(normalized, None)

    def get_monitor(self, symbol: str) -> Optional[object]:
        normalized = self.normalize_symbol(symbol)
        return self._monitors.get(normalized)

    def subscribe(self, symbol: str) -> None:
        self.subscribe_many([symbol])

    def subscribe_many(self, symbols) -> None:
        normalized_symbols = list(dict.fromkeys(
            self.normalize_symbol(symbol) for symbol in symbols
        ))
        pending = [
            symbol for symbol in normalized_symbols
            if symbol not in self._subscribed_symbols
        ]
        if not pending:
            return
        self._ensure_context()
        self._context.subscribe(pending, [self._sub_type])
        self._subscribed_symbols.update(pending)
        logging.getLogger("minervini_v2.longbridge").info(
            "تم قبول اشتراك أسعار Longbridge | عدد الرموز: %d | الرموز: %s",
            len(pending),
            ",".join(pending),
        )

    def unsubscribe(self, symbol: str) -> None:
        self.unsubscribe_many([symbol])

    def unsubscribe_many(self, symbols) -> None:
        normalized_symbols = list(dict.fromkeys(
            self.normalize_symbol(symbol) for symbol in symbols
        ))
        pending = [
            symbol for symbol in normalized_symbols
            if symbol in self._subscribed_symbols
        ]
        for normalized in normalized_symbols:
            self._subscribed_symbols.discard(normalized)
            self._latest_fields.pop(normalized, None)
            self._session_dates.pop(normalized, None)
        if self._context is None or not pending:
            return
        try:
            self._context.unsubscribe(pending, [self._sub_type])
        except Exception as exc:
            logging.getLogger("minervini_v2.longbridge").warning(
                "تعذر إلغاء اشتراكات الأسهم اللحظية | الموقع: LongbridgeLiveProvider.unsubscribe_many | الرموز: %s | السبب: %s",
                ",".join(pending),
                exc,
            )

    def _on_quote(self, symbol: str, event: object) -> None:
        self.dispatch_quote(symbol, event)

    def dispatch_quote(self, symbol: str, raw_quote: object):
        normalized = self.normalize_symbol(symbol)
        monitor = self._monitors.get(normalized)
        if monitor is None:
            return None
        if normalized not in self._first_quote_logged:
            self._first_quote_logged.add(normalized)
            logging.getLogger("minervini_v2.longbridge").info(
                "تم استلام أول تحديث سعر من Longbridge | الرمز: %s",
                normalized,
            )

        raw_timestamp = self._value(raw_quote, "timestamp")
        if raw_timestamp is None:
            timestamp = datetime.now(timezone.utc)
        elif isinstance(raw_timestamp, (int, float)):
            timestamp = datetime.fromtimestamp(raw_timestamp, tz=timezone.utc)
        else:
            timestamp = raw_timestamp
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)

        local_timestamp = timestamp.astimezone(ZoneInfo("America/New_York"))
        session_date = local_timestamp.date()
        session = session_for_time(local_timestamp)
        if session in {"OVERNIGHT", "MAINTENANCE"} and local_timestamp.hour >= 20:
            session_date = next_trading_day(session_date)

        if self._session_dates.get(normalized) != session_date:
            self._latest_fields[normalized] = {}
            self._session_dates[normalized] = session_date
        fields = self._latest_fields.setdefault(normalized, {})

        # Longbridge can publish partial quote snapshots and zero-valued
        # placeholders for fields that have not traded/updated in this
        # session. Never let those placeholders overwrite a valid price.
        raw_last_done = self._value(raw_quote, "last_done")
        if raw_last_done is not None:
            valid_last_done = self._valid_quote_number(raw_last_done)
            if valid_last_done is None:
                return None
            fields["last_done"] = valid_last_done

        for name in ("open", "high", "low"):
            value = self._valid_quote_number(self._value(raw_quote, name))
            if value is not None:
                fields[name] = value

        raw_volume = self._value(raw_quote, "volume")
        if raw_volume is not None:
            valid_volume = self._valid_quote_number(raw_volume, allow_zero=True)
            if valid_volume is not None:
                fields["volume"] = valid_volume

        price = self._valid_quote_number(fields.get("last_done"))
        if price is None:
            return None

        high = max(self._valid_quote_number(fields.get("high")) or price, price)
        low = min(self._valid_quote_number(fields.get("low")) or price, price)
        fields["high"] = high
        fields["low"] = low

        volume = self._valid_quote_number(fields.get("volume"), allow_zero=True)
        if volume is None:
            volume = 0.0
        open_price = self._valid_quote_number(fields.get("open")) or price
        try:
            alert = monitor.update_live(
                timestamp=timestamp,
                price=price,
                high=high,
                low=low,
                volume=volume,
                open_price=open_price,
            )
        except Exception:
            logging.getLogger("minervini_v2.longbridge").exception(
                "فشل تحديث نموذج السهم من سعر Longbridge | الرمز: %s",
                normalized,
            )
            return None
        if self.on_alert is not None:
            canonical = self._symbol_aliases.get(normalized, self.canonical_symbol(normalized))
            self.on_alert(canonical, alert)
        return alert

    def close(self) -> None:
        if self._context is not None:
            try:
                self._context.close()
            finally:
                self._context = None
                self._subscribed_symbols.clear()
                self._latest_fields.clear()
                self._session_dates.clear()
                self._first_quote_logged.clear()
                self._monitors.clear()
                self._symbol_aliases.clear()
        else:
            self._subscribed_symbols.clear()
            self._latest_fields.clear()
            self._session_dates.clear()
            self._first_quote_logged.clear()
            self._monitors.clear()
            self._symbol_aliases.clear()
