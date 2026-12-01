"""Longbridge live quote adapter (Yahoo remains the historical data source)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Dict, Optional


class LongbridgeLiveProvider:
    """Receive quote pushes and update registered live-entry monitors."""

    def __init__(self, on_alert: Optional[Callable[[str, object], None]] = None):
        self._context = None
        self._monitors: Dict[str, object] = {}
        self._symbol_aliases: Dict[str, str] = {}
        self._subscribed_symbols: set[str] = set()
        self._latest_fields: Dict[str, dict] = {}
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

        self._sub_type = SubType.Quote
        self._context = QuoteContext(Config.from_apikey_env())
        self._context.set_on_quote(self._on_quote)

    @staticmethod
    def normalize_symbol(symbol: str) -> str:
        normalized = str(symbol).strip().upper()
        if not normalized:
            raise ValueError("symbol must be a non-empty string")
        if normalized.endswith(".US"):
            return normalized
        return f"{normalized}.US"

    @classmethod
    def _normalize_symbol(cls, symbol: str) -> str:
        return cls.normalize_symbol(symbol)

    @staticmethod
    def canonical_symbol(symbol: str) -> str:
        normalized = str(symbol).strip().upper()
        if normalized.endswith(".US"):
            return normalized[:-3]
        return normalized

    @staticmethod
    def _value(event: object, name: str):
        value = getattr(event, name, None)
        if value in (None, ""):
            return None
        return value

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
        self._ensure_context()
        normalized = self.normalize_symbol(symbol)
        if normalized in self._subscribed_symbols:
            return
        self._context.subscribe([normalized], [self._sub_type], is_first_push=True)
        self._subscribed_symbols.add(normalized)

    def unsubscribe(self, symbol: str) -> None:
        normalized = self.normalize_symbol(symbol)
        self._subscribed_symbols.discard(normalized)
        self._latest_fields.pop(normalized, None)
        if self._context is None:
            return
        try:
            self._context.unsubscribe([normalized], [self._sub_type])
        except Exception as exc:
            import logging
            logging.getLogger("minervini_v2.longbridge").warning(
                "تعذر إلغاء اشتراك السهم اللحظي | الموقع: LongbridgeLiveProvider.unsubscribe | الرمز: %s | السبب: %s",
                normalized,
                exc,
            )

    def _on_quote(self, symbol: str, event: object) -> None:
        self.dispatch_quote(symbol, event)

    def dispatch_quote(self, symbol: str, raw_quote: object):
        normalized = self.normalize_symbol(symbol)
        monitor = self._monitors.get(normalized)
        if monitor is None:
            return None

        fields = self._latest_fields.setdefault(normalized, {})
        for name in ("last_done", "open", "high", "low", "volume", "timestamp"):
            value = self._value(raw_quote, name)
            if value is not None:
                fields[name] = value

        price = fields.get("last_done")
        if price is None:
            return None
        price = float(price)

        high = max(float(fields.get("high", price)), price)
        low = min(float(fields.get("low", price)), price)
        fields["high"] = high
        fields["low"] = low

        raw_timestamp = fields.get("timestamp")
        if raw_timestamp is None:
            timestamp = datetime.now(timezone.utc)
        elif isinstance(raw_timestamp, (int, float)):
            timestamp = datetime.fromtimestamp(raw_timestamp, tz=timezone.utc)
        else:
            timestamp = raw_timestamp

        volume = float(fields.get("volume", 0) or 0)
        alert = monitor.update_live(
            timestamp=timestamp,
            price=price,
            high=high,
            low=low,
            volume=volume,
            open_price=float(fields.get("open", price)),
        )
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
        else:
            self._subscribed_symbols.clear()
            self._latest_fields.clear()
