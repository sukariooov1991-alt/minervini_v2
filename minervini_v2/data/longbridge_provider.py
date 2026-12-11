"""Longbridge live quote adapter (Yahoo remains the historical data source)."""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timezone
from typing import Callable, Dict, Optional
from zoneinfo import ZoneInfo

from minervini_v2.data.market_time import next_trading_day, now_et, session_for_time


class LongbridgeLiveProvider:
    """Receive quote pushes and update registered live-entry monitors."""

    def __init__(self, on_alert: Optional[Callable[[str, object], None]] = None):
        self._context = None
        self._monitors: Dict[str, object] = {}
        self._symbol_aliases: Dict[str, str] = {}
        self._subscribed_symbols: set[str] = set()
        self._latest_fields: Dict[str, dict] = {}
        self._session_dates: Dict[str, object] = {}
        self._sessions: Dict[str, str] = {}
        self._latest_quote_timestamps: Dict[str, datetime] = {}
        self._latest_quote_sequences: Dict[str, int] = {}
        self._first_quote_logged: set[str] = set()
        self.on_alert = on_alert
        # Each real-time field has its own delivery callback and UI event path.
        self.on_price: Optional[Callable[[str, dict], None]] = None
        self.on_volume: Optional[Callable[[str, dict], None]] = None
        self.on_high: Optional[Callable[[str, dict], None]] = None
        self.on_low: Optional[Callable[[str, dict], None]] = None
        self.on_open: Optional[Callable[[str, dict], None]] = None
        # Backward-compatible observer for external integrations; the app uses field-specific callbacks.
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
        failures = []
        if self._context is None:
            self._subscribed_symbols.difference_update(normalized_symbols)
        else:
            logger = logging.getLogger("minervini_v2.longbridge")
            failures = []
            for offset in range(0, len(pending), 500):
                batch = pending[offset:offset + 500]
                try:
                    self._context.unsubscribe(batch, [self._sub_type])
                except Exception as exc:
                    failures.append((batch, exc))
                    logger.exception(
                        "LONGBRIDGE_UNSUBSCRIBE_FAILED | symbols=%s",
                        ",".join(batch),
                    )
                else:
                    self._subscribed_symbols.difference_update(batch)

        for normalized in normalized_symbols:
            if normalized not in self._subscribed_symbols:
                self._latest_fields.pop(normalized, None)
                self._session_dates.pop(normalized, None)
                self._sessions.pop(normalized, None)
                self._latest_quote_timestamps.pop(normalized, None)
                self._latest_quote_sequences.pop(normalized, None)

        if self._context is not None and failures:
            failed_symbols = [
                symbol for batch, _exc in failures for symbol in batch
            ]
            raise RuntimeError(
                "Longbridge failed to unsubscribe: " + ", ".join(failed_symbols)
            ) from failures[0][1]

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

        # Some SDK builds may expose an optional sequence. The documented
        # PushQuote model does not require it, so timestamp ordering remains
        # the primary guard and sequence is used only when actually present.
        raw_sequence = self._value(raw_quote, "sequence")
        sequence = None
        if raw_sequence is not None:
            try:
                sequence = int(raw_sequence)
            except (TypeError, ValueError):
                sequence = None
        previous_timestamp = self._latest_quote_timestamps.get(normalized)
        # Timestamps are checked even when sequence is present so a delayed
        # event from a prior session cannot reset the current session state.
        if previous_timestamp is not None and timestamp < previous_timestamp:
            logger.warning(
                "LONGBRIDGE_OUT_OF_ORDER_QUOTE_IGNORED | symbol=%s | timestamp=%s | latest_timestamp=%s",
                normalized, timestamp.isoformat(), previous_timestamp.isoformat(),
            )
            return None

        local_timestamp = timestamp.astimezone(ZoneInfo("America/New_York"))
        session_date = local_timestamp.date()
        session = session_for_time(local_timestamp)
        if session in {"OVERNIGHT", "MAINTENANCE"} and local_timestamp.hour >= 20:
            session_date = next_trading_day(session_date)

        # A process restart clears the per-symbol timestamp history. Without
        # this guard, the first delayed quote from yesterday could be accepted
        # and labeled live during today's session. Accept only quotes belonging
        # to the exchange session currently in progress.
        current_local = now_et()
        current_session = session_for_time(current_local)
        current_session_date = current_local.date()
        if current_session in {"OVERNIGHT", "MAINTENANCE"} and current_local.hour >= 20:
            current_session_date = next_trading_day(current_session_date)
        if (
            current_session in {"CLOSED", "MAINTENANCE"}
            or session != current_session
            or session_date != current_session_date
        ):
            logger.warning(
                "LONGBRIDGE_STALE_SESSION_QUOTE_IGNORED | symbol=%s | quote_session=%s | quote_session_date=%s | current_session=%s | current_session_date=%s | timestamp=%s",
                normalized, session, session_date, current_session,
                current_session_date, timestamp.isoformat(),
            )
            return None

        previous_session_date = self._session_dates.get(normalized)
        previous_session = self._sessions.get(normalized)
        if (
            previous_session_date is not None
            and (previous_session_date != session_date or previous_session != session)
        ):
            # Quote fields and sequence numbers are session-scoped, not merely
            # date-scoped. Clear them at pre-market/regular/after-hours changes
            # so a prior session's cumulative volume or range cannot be reused.
            self._latest_fields[normalized] = {}
            self._latest_quote_sequences.pop(normalized, None)
            self._latest_quote_timestamps.pop(normalized, None)
        self._session_dates[normalized] = session_date
        self._sessions[normalized] = session

        previous_sequence = self._latest_quote_sequences.get(normalized)
        if sequence is not None and previous_sequence is not None and sequence <= previous_sequence:
            logger.warning(
                "LONGBRIDGE_OUT_OF_ORDER_SEQUENCE_IGNORED | symbol=%s | sequence=%s | latest_sequence=%s",
                normalized, sequence, previous_sequence,
            )
            return None
        fields = self._latest_fields.setdefault(normalized, {})
        canonical = self._symbol_aliases.get(normalized, self.canonical_symbol(normalized))
        event_meta = {"timestamp": timestamp.isoformat(), "session": session}

        # Parse and dispatch each field independently. Sparse Longbridge pushes
        # must reach the corresponding field path immediately, even when no
        # last_done price accompanies them.
        changed = {}
        for source_name, field_name in (
            ("last_done", "price"),
            ("open", "open"),
            ("high", "high"),
            ("low", "low"),
            ("volume", "volume"),
        ):
            raw_value = self._value(raw_quote, source_name)
            if raw_value is None:
                continue
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                continue
            valid = math.isfinite(numeric_value) and (
                numeric_value >= 0 if field_name == "volume" else numeric_value > 0
            )
            if not valid:
                logger.warning(
                    "LONGBRIDGE_INVALID_QUOTE_FIELD | symbol=%s | field=%s | value=%r",
                    normalized, field_name, raw_value,
                )
                continue
            fields[source_name] = numeric_value
            changed[field_name] = numeric_value

        # Invalid/empty pushes must not advance the ordering watermark; doing
        # so could cause a later valid quote with an earlier timestamp to drop.
        if not changed:
            logger.warning(
                "LONGBRIDGE_EMPTY_OR_INVALID_QUOTE_IGNORED | symbol=%s | timestamp=%s",
                normalized, timestamp.isoformat(),
            )
            return None
        if sequence is not None:
            self._latest_quote_sequences[normalized] = sequence
        self._latest_quote_timestamps[normalized] = timestamp

        callbacks = {
            "price": self.on_price,
            "volume": self.on_volume,
            "high": self.on_high,
            "low": self.on_low,
            "open": self.on_open,
        }
        for field_name, callback in callbacks.items():
            if field_name not in changed or callback is None:
                continue
            payload = {field_name: changed[field_name], **event_meta}
            try:
                callback(canonical, payload)
            except Exception:
                logger.exception(
                    "LONGBRIDGE_FIELD_CALLBACK_FAILED | symbol=%s | field=%s",
                    normalized, field_name,
                )

        # Preserve the former aggregate observer for existing integrations.
        # Dashboard delivery no longer uses this combined callback.
        if "price" in changed and self.on_quote is not None:
            try:
                self.on_quote(canonical, {
                    "price": float(fields["last_done"]),
                    "volume": float(fields.get("volume", 0) or 0),
                    **event_meta,
                })
            except Exception:
                logger.exception(
                    "LONGBRIDGE_LEGACY_QUOTE_CALLBACK_FAILED | symbol=%s",
                    normalized,
                )

        # Recalculate the live model on either a price or volume update. The
        # latest cached values of the other OHLCV fields keep the model coherent.
        price = fields.get("last_done")
        if price is None:
            logger.info(
                "LONGBRIDGE_SPARSE_QUOTE_FIELDS_DISPATCHED | symbol=%s | fields=%s | timestamp=%s",
                normalized, ",".join(changed), timestamp.isoformat(),
            )
            return None

        price = float(price)
        high = max(float(fields.get("high", price)), price)
        low = min(float(fields.get("low", price)), price)
        fields["high"] = high
        fields["low"] = low
        volume = float(fields.get("volume", 0) or 0)
        if normalized not in self._first_quote_logged:
            self._first_quote_logged.add(normalized)
            logger.info("تم استلام أول تحديث سعر من Longbridge | الرمز: %s", normalized)

        if monitor is None:
            logger.info(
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
                session=session,
                volume_available=("volume" in fields),
            )
        except Exception:
            logger.exception(
                "فشل تحديث نموذج السهم من بيانات Longbridge اللحظية | الرمز: %s",
                normalized,
            )
            return None

        logger.info(
            "LONGBRIDGE_MONITOR_UPDATED | symbol=%s | price=%.6f | volume=%.0f | changed_fields=%s | quote_timestamp=%s",
            normalized, price, volume, ",".join(changed), timestamp.isoformat(),
        )
        if self.on_alert is not None:
            try:
                self.on_alert(canonical, alert)
            except Exception:
                logger.exception(
                    "LONGBRIDGE_ALERT_CALLBACK_FAILED | symbol=%s | alert_type=%s",
                    canonical, type(alert).__name__,
                )
        return alert

    def close(self) -> None:
        try:
            if self._context is not None:
                self._context.close()
        finally:
            # Clear every per-symbol cache even when the SDK context fails to
            # close. A later reconnect must start with no prior-session state.
            self._context = None
            self._subscribed_symbols.clear()
            self._latest_fields.clear()
            self._session_dates.clear()
            self._sessions.clear()
            self._latest_quote_timestamps.clear()
            self._latest_quote_sequences.clear()
            self._first_quote_logged.clear()
            self._monitors.clear()
            self._symbol_aliases.clear()
