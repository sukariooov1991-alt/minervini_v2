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
        self._latest_quote_timestamps: Dict[str, datetime] = {}
        self._first_quote_logged: set[str] = set()
        self.on_alert = on_alert
        # Raw quote delivery is independent from technical-model recalculation.
        self.on_quote: Optional[Callable[[str, dict], None]] = None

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
        logger = logging.getLogger("minervini_v2.longbridge")
        logger.info("LONGBridge_CONTEXT_CONNECTING | sdk=QuoteContext | overnight=%s", os.environ.get("LONGBRIDGE_ENABLE_OVERNIGHT"))
        self._context = QuoteContext(Config.from_apikey_env())
        self._context.set_on_quote(self._on_quote)
        logger.info("LONGBridge_CONTEXT_READY | callback_registered=true")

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

    def subscribe(self, symbol: str) -> list[str]:
        return self.subscribe_many([symbol])

    def subscribe_many(self, symbols) -> list[str]:
        normalized_symbols = list(dict.fromkeys(
            self.normalize_symbol(symbol) for symbol in symbols
        ))
        pending = [
            symbol for symbol in normalized_symbols
            if symbol not in self._subscribed_symbols
        ]
        logger = logging.getLogger("minervini_v2.longbridge")
        if not pending:
            return [
                self._symbol_aliases.get(symbol, self.canonical_symbol(symbol))
                for symbol in normalized_symbols
                if symbol in self._subscribed_symbols
            ]

        # Longbridge limits both a single subscribe request and the total
        # account subscription set to 500 symbols.
        available = max(0, 500 - len(self._subscribed_symbols))
        accepted_candidates = pending[:available]
        skipped = pending[available:]
        if skipped:
            logger.warning(
                "LONGBRIDGE_SUBSCRIPTION_CAP_REACHED | accepted=%d | skipped=%d | account_limit=500",
                len(accepted_candidates), len(skipped),
            )

        if accepted_candidates:
            logger.info("LONGBRIDGE_SUBSCRIBE_REQUEST | count=%d | symbols=%s", len(accepted_candidates), ",".join(accepted_candidates))
            self._ensure_context()
            newly_added = []
            try:
                for offset in range(0, len(accepted_candidates), 500):
                    batch = accepted_candidates[offset:offset + 500]
                    self._context.subscribe(batch, [self._sub_type])
                    self._subscribed_symbols.update(batch)
                    newly_added.extend(batch)
            except Exception:
                logger.exception("LONGBRIDGE_SUBSCRIBE_FAILED | count=%d | symbols=%s", len(newly_added), ",".join(newly_added))
                if newly_added:
                    try:
                        self._context.unsubscribe(newly_added, [self._sub_type])
                        self._subscribed_symbols.difference_update(newly_added)
                    except Exception:
                        logger.exception("LONGBRIDGE_PARTIAL_SUBSCRIBE_CLEANUP_FAILED")
                raise
            logger.info("LONGBRIDGE_SUBSCRIBE_ACCEPTED | count=%d | symbols=%s", len(newly_added), ",".join(newly_added))

        return [
            self._symbol_aliases.get(symbol, self.canonical_symbol(symbol))
            for symbol in normalized_symbols
            if symbol in self._subscribed_symbols
        ]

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
        if self._context is None:
            self._subscribed_symbols.difference_update(normalized_symbols)
        else:
            logger = logging.getLogger("minervini_v2.longbridge")
            for offset in range(0, len(pending), 500):
                batch = pending[offset:offset + 500]
                try:
                    self._context.unsubscribe(batch, [self._sub_type])
                except Exception as exc:
                    logger.warning(
                        "تعذر إلغاء اشتراكات الأسهم اللحظية | الموقع: LongbridgeLiveProvider.unsubscribe_many | الرموز: %s | السبب: %s",
                        ",".join(batch),
                        exc,
                    )
                else:
                    self._subscribed_symbols.difference_update(batch)
        for normalized in normalized_symbols:
            if normalized not in self._subscribed_symbols:
                self._latest_fields.pop(normalized, None)
                self._session_dates.pop(normalized, None)
                self._latest_quote_timestamps.pop(normalized, None)

    def _on_quote(self, symbol: str, event: object) -> None:
        logger = logging.getLogger("minervini_v2.longbridge")
        logger.info(
            "LONGBRIDGE_WS_CALLBACK_RECEIVED | symbol=%s | event_type=%s | last_done=%s | timestamp=%s | volume=%s | raw_event=%s",
            symbol,
            type(event).__name__,
            self._value(event, "last_done"),
            self._value(event, "timestamp"),
            self._value(event, "volume"),
            repr(event)[:1200],
        )
        self.dispatch_quote(symbol, event)

    def dispatch_quote(self, symbol: str, raw_quote: object):
        logger = logging.getLogger("minervini_v2.longbridge")
        normalized = self.normalize_symbol(symbol)
        monitor = self._monitors.get(normalized)

        raw_timestamp = self._value(raw_quote, "timestamp")
        if raw_timestamp is None:
            timestamp = datetime.now(timezone.utc)
        elif isinstance(raw_timestamp, (int, float)):
            timestamp = datetime.fromtimestamp(raw_timestamp, tz=timezone.utc)
        else:
            timestamp = raw_timestamp
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)

        raw_last_done = self._value(raw_quote, "last_done")
        fresh_price = None
        if raw_last_done is not None:
            try:
                candidate_price = float(raw_last_done)
            except (TypeError, ValueError):
                candidate_price = float("nan")
            if math.isfinite(candidate_price) and candidate_price > 0:
                fresh_price = candidate_price
            else:
                logger.warning(
                    "LONGBRIDGE_INVALID_LAST_DONE | symbol=%s | value=%r",
                    normalized, raw_last_done,
                )

        # Longbridge callbacks can be delivered out of order. Reject an older
        # exchange tick before it can roll session state back or overwrite price.
        previous_timestamp = self._latest_quote_timestamps.get(normalized)
        if previous_timestamp is not None and timestamp < previous_timestamp:
            logger.warning(
                "LONGBRIDGE_OUT_OF_ORDER_QUOTE_IGNORED | symbol=%s | timestamp=%s | latest_timestamp=%s | price=%s",
                normalized, timestamp.isoformat(), previous_timestamp.isoformat(), fresh_price,
            )
            return None
        # Track every accepted exchange event, including sparse events without
        # last_done. Otherwise an older price tick could overwrite newer
        # high/low/volume/session fields after a newer sparse callback arrived.
        self._latest_quote_timestamps[normalized] = timestamp

        local_timestamp = timestamp.astimezone(ZoneInfo("America/New_York"))
        session_date = local_timestamp.date()
        session = session_for_time(local_timestamp)
        if session in {"OVERNIGHT", "MAINTENANCE"} and local_timestamp.hour >= 20:
            session_date = next_trading_day(session_date)

        if self._session_dates.get(normalized) != session_date:
            self._latest_fields[normalized] = {}
            self._session_dates[normalized] = session_date
        fields = self._latest_fields.setdefault(normalized, {})
        has_fresh_price = fresh_price is not None
        if has_fresh_price:
            fields["last_done"] = fresh_price

        # Ignore malformed fields rather than poisoning the cached quote or
        # serializing NaN/Infinity into a browser WebSocket message.
        for name in ("open", "high", "low", "volume"):
            value = self._value(raw_quote, name)
            if value is None:
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            valid = math.isfinite(numeric_value) and (
                numeric_value >= 0 if name == "volume" else numeric_value > 0
            )
            if valid:
                fields[name] = numeric_value
            else:
                logger.warning(
                    "LONGBRIDGE_INVALID_QUOTE_FIELD | symbol=%s | field=%s | value=%r",
                    normalized, name, value,
                )

        # Sparse quote events may carry only volume/high/low. Cache those
        # fields for the next price tick, but do not recalculate the entry model
        # with a cached price and a newer timestamp.
        if not has_fresh_price:
            logger.info(
                "LONGBRIDGE_SPARSE_QUOTE_FIELDS_CACHED | symbol=%s | timestamp=%s",
                normalized, timestamp.isoformat(),
            )
            return None

        price = fields.get("last_done")
        if price is None:
            logger.warning(
                "LONGBRIDGE_QUOTE_WITHOUT_LAST_DONE | symbol=%s | raw_quote_type=%s | timestamp=%s",
                normalized,
                type(raw_quote).__name__,
                timestamp.isoformat(),
            )
            return None
        price = float(price)
        if normalized not in self._first_quote_logged:
            self._first_quote_logged.add(normalized)
            logger.info("تم استلام أول تحديث سعر من Longbridge | الرمز: %s", normalized)

        high = max(float(fields.get("high", price)), price)
        low = min(float(fields.get("low", price)), price)
        fields["high"] = high
        fields["low"] = low
        volume = float(fields.get("volume", 0) or 0)

        # Publish the raw exchange price before running technical calculations.
        # A missing monitor or calculation error must not freeze the UI price.
        if has_fresh_price and self.on_quote is not None:
            quote = {
                "price": price,
                "volume": volume,
                "timestamp": timestamp.isoformat(),
                "session": session,
            }
            try:
                self.on_quote(
                    self._symbol_aliases.get(normalized, self.canonical_symbol(normalized)),
                    quote,
                )
            except Exception:
                logger.exception(
                    "LONGBRIDGE_RAW_QUOTE_CALLBACK_FAILED | symbol=%s | price=%.6f",
                    normalized,
                    price,
                )

        logger.info(
            "LONGBRIDGE_QUOTE_PARSED | symbol=%s | price=%.6f | high=%s | low=%s | volume=%s | quote_timestamp=%s | session=%s",
            normalized, price, high, low, volume, timestamp.isoformat(), session,
        )
        if monitor is None:
            logger.warning(
                "LONGBRIDGE_QUOTE_NO_MODEL_MONITOR | symbol=%s | subscribed=%s | price=%.6f",
                normalized, normalized in self._subscribed_symbols, price,
            )
            return None

        try:
            alert = monitor.update_live(
                timestamp=timestamp,
                price=price,
                high=high,
                low=low,
                volume=volume,
                open_price=float(fields.get("open", price)),
            )
        except Exception:
            logging.getLogger("minervini_v2.longbridge").exception(
                "فشل تحديث نموذج السهم من سعر Longbridge | الرمز: %s",
                normalized,
            )
            return None
        logger.info(
            "LONGBRIDGE_MONITOR_UPDATED | symbol=%s | price=%.6f | monitor_type=%s | quote_timestamp=%s",
            normalized,
            price,
            type(monitor).__name__,
            timestamp.isoformat(),
        )
        if self.on_alert is not None:
            canonical = self._symbol_aliases.get(normalized, self.canonical_symbol(normalized))
            logger.info("LONGBRIDGE_ALERT_CALLBACK_CALL | symbol=%s | canonical=%s | alert_type=%s", normalized, canonical, type(alert).__name__)
            try:
                self.on_alert(canonical, alert)
            except Exception:
                logger.exception(
                    "LONGBRIDGE_ALERT_CALLBACK_FAILED | symbol=%s | alert_type=%s",
                    canonical,
                    type(alert).__name__,
                )
            else:
                logger.info("LONGBRIDGE_ALERT_CALLBACK_RETURNED | symbol=%s", canonical)
        else:
            logger.warning("LONGBRIDGE_ALERT_CALLBACK_MISSING | symbol=%s", normalized)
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
                self._latest_quote_timestamps.clear()
                self._first_quote_logged.clear()
                self._monitors.clear()
                self._symbol_aliases.clear()
        else:
            self._subscribed_symbols.clear()
            self._latest_fields.clear()
            self._session_dates.clear()
            self._latest_quote_timestamps.clear()
            self._first_quote_logged.clear()
            self._monitors.clear()
            self._symbol_aliases.clear()
