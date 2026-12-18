"""Longbridge live quote adapter (Yahoo remains the historical data source)."""

from __future__ import annotations

import logging
import math
import os
import threading
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

from minervini_v2.data.market_time import next_trading_day, now_et, session_for_time


class LongbridgeLiveProvider:
    """Receive quote pushes and update registered live-entry monitors."""

    def __init__(self, on_alert: Optional[Callable[[str, object], None]] = None):
        self._context = None
        self._monitors: Dict[str, object] = {}
        self._symbol_aliases: Dict[str, str] = {}
        self._subscribed_symbols: set[str] = set()
        self._desired_symbols: set[str] = set()
        self._pending_unsubscribe: set[str] = set()
        self._subscription_lock = threading.RLock()
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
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
        with self._subscription_lock:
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
            self._start_subscription_watchdog()
            logger.info("LONGBridge_CONTEXT_READY | callback_registered=true")

    def _start_subscription_watchdog(self) -> None:
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            return
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._subscription_watchdog_loop,
            name="longbridge-subscription-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()

    def _read_active_subscriptions_locked(self) -> set[str]:
        if self._context is None:
            return set()
        active = set()
        for item in self._context.subscriptions():
            symbol = getattr(item, "symbol", None)
            if symbol:
                active.add(self.normalize_symbol(symbol))
        return active

    def _reset_context_locked(self) -> None:
        previous = self._context
        self._context = None
        self._subscribed_symbols.clear()
        if previous is not None:
            try:
                previous.close()
            except Exception:
                logging.getLogger("minervini_v2.longbridge").exception(
                    "LONGBRIDGE_OLD_CONTEXT_CLOSE_FAILED"
                )
        self._ensure_context()

    def _subscribe_pending_locked(self, symbols) -> list[str]:
        normalized = list(dict.fromkeys(self.normalize_symbol(s) for s in symbols))
        pending = [
            symbol for symbol in normalized
            if symbol not in self._subscribed_symbols
            and symbol not in self._pending_unsubscribe
        ]
        logger = logging.getLogger("minervini_v2.longbridge")
        available = max(0, 500 - len(self._subscribed_symbols))
        accepted_candidates = pending[:available]
        skipped = pending[available:]
        if skipped:
            logger.warning(
                "LONGBRIDGE_SUBSCRIPTION_CAP_REACHED | accepted=%d | skipped=%d | account_limit=500",
                len(accepted_candidates), len(skipped),
            )

        if accepted_candidates:
            logger.info(
                "LONGBRIDGE_SUBSCRIBE_REQUEST | count=%d | symbols=%s",
                len(accepted_candidates), ",".join(accepted_candidates),
            )
            self._ensure_context()
            newly_added = []
            try:
                for offset in range(0, len(accepted_candidates), 500):
                    batch = accepted_candidates[offset:offset + 500]
                    self._context.subscribe(batch, [self._sub_type])
                    newly_added.extend(batch)
            except Exception:
                logger.exception(
                    "LONGBRIDGE_SUBSCRIBE_FAILED | count=%d | symbols=%s",
                    len(newly_added), ",".join(newly_added),
                )
                if newly_added:
                    try:
                        self._context.unsubscribe(newly_added, [self._sub_type])
                    except Exception:
                        logger.exception("LONGBRIDGE_PARTIAL_SUBSCRIBE_CLEANUP_FAILED")
                raise

            # subscribe() returns None in the Python SDK. Verify the server-side
            # subscription list instead of treating a successful method call as
            # proof that the quote stream is active.
            self._subscribed_symbols = self._read_active_subscriptions_locked()
            unconfirmed = [
                symbol for symbol in accepted_candidates
                if symbol not in self._subscribed_symbols
            ]
            if unconfirmed:
                logger.warning(
                    "LONGBRIDGE_SUBSCRIPTION_NOT_VISIBLE_YET | symbols=%s",
                    ",".join(unconfirmed),
                )
            else:
                logger.info(
                    "LONGBRIDGE_SUBSCRIBE_CONFIRMED | count=%d | symbols=%s",
                    len(accepted_candidates), ",".join(accepted_candidates),
                )

        return [
            self._symbol_aliases.get(symbol, self.canonical_symbol(symbol))
            for symbol in normalized
            if symbol in self._subscribed_symbols
        ]

    def _reconcile_subscriptions(self) -> None:
        """Restore desired subscriptions and retry pending unsubscriptions."""
        logger = logging.getLogger("minervini_v2.longbridge")
        with self._subscription_lock:
            if not self._desired_symbols and not self._pending_unsubscribe:
                return
            if self._context is None:
                if not self._desired_symbols:
                    self._pending_unsubscribe.clear()
                    self._subscribed_symbols.clear()
                    return
                self._ensure_context()

            try:
                active = self._read_active_subscriptions_locked()
            except Exception:
                logger.exception("LONGBRIDGE_SUBSCRIPTION_STATE_READ_FAILED")
                try:
                    self._reset_context_locked()
                    active = set()
                except Exception:
                    logger.exception("LONGBRIDGE_CONTEXT_RECREATE_FAILED")
                    return
            self._subscribed_symbols = active
            self._pending_unsubscribe.difference_update(
                self._pending_unsubscribe - active
            )

            removals = sorted(self._pending_unsubscribe.intersection(active))
            for offset in range(0, len(removals), 500):
                batch = removals[offset:offset + 500]
                try:
                    self._context.unsubscribe(batch, [self._sub_type])
                    active = self._read_active_subscriptions_locked()
                    self._subscribed_symbols = active
                    self._pending_unsubscribe.difference_update(
                        symbol for symbol in batch if symbol not in active
                    )
                except Exception:
                    logger.exception(
                        "LONGBRIDGE_PENDING_UNSUBSCRIBE_RETRY_FAILED | symbols=%s",
                        ",".join(batch),
                    )

            # A reconnect creates a new connection-scoped subscription set.
            # Re-read it and subscribe every desired symbol that is missing.
            missing = sorted(self._desired_symbols - self._pending_unsubscribe - self._subscribed_symbols)
            if missing:
                try:
                    self._subscribe_pending_locked(missing)
                except Exception:
                    logger.exception(
                        "LONGBRIDGE_SUBSCRIPTION_RESTORE_FAILED | symbols=%s",
                        ",".join(missing),
                    )

    def _subscription_watchdog_loop(self) -> None:
        while not self._watchdog_stop.wait(30.0):
            try:
                self._reconcile_subscriptions()
            except Exception:
                logging.getLogger("minervini_v2.longbridge").exception(
                    "LONGBRIDGE_SUBSCRIPTION_WATCHDOG_FAILED"
                )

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
        with self._subscription_lock:
            self._monitors[normalized] = monitor
            self._symbol_aliases[normalized] = canonical

    def unregister_monitor(self, symbol: str) -> None:
        normalized = self.normalize_symbol(symbol)
        with self._subscription_lock:
            self._monitors.pop(normalized, None)
            self._symbol_aliases.pop(normalized, None)

    def get_monitor(self, symbol: str) -> Optional[object]:
        normalized = self.normalize_symbol(symbol)
        with self._subscription_lock:
            return self._monitors.get(normalized)

    def subscribe(self, symbol: str) -> list[str]:
        return self.subscribe_many([symbol])

    def subscribe_many(self, symbols) -> list[str]:
        normalized_symbols = list(dict.fromkeys(
            self.normalize_symbol(symbol) for symbol in symbols
        ))
        if not normalized_symbols:
            return []

        with self._subscription_lock:
            self._desired_symbols.update(normalized_symbols)
            self._pending_unsubscribe.difference_update(normalized_symbols)
            if self._context is None:
                self._ensure_context()
            else:
                try:
                    self._subscribed_symbols = self._read_active_subscriptions_locked()
                except Exception:
                    logging.getLogger("minervini_v2.longbridge").exception(
                        "LONGBRIDGE_SUBSCRIPTION_STATE_READ_FAILED_BEFORE_SUBSCRIBE"
                    )
                    self._reset_context_locked()
            return self._subscribe_pending_locked(normalized_symbols)

    def unsubscribe(self, symbol: str) -> None:
        self.unsubscribe_many([symbol])

    def unsubscribe_many(self, symbols) -> None:
        normalized_symbols = list(dict.fromkeys(
            self.normalize_symbol(symbol) for symbol in symbols
        ))
        if not normalized_symbols:
            return

        logger = logging.getLogger("minervini_v2.longbridge")
        failures = []
        with self._subscription_lock:
            self._desired_symbols.difference_update(normalized_symbols)
            self._pending_unsubscribe.update(normalized_symbols)
            if self._context is None:
                self._subscribed_symbols.difference_update(normalized_symbols)
                self._pending_unsubscribe.difference_update(normalized_symbols)
            else:
                try:
                    self._subscribed_symbols = self._read_active_subscriptions_locked()
                    self._pending_unsubscribe.difference_update(
                        symbol for symbol in normalized_symbols
                        if symbol not in self._subscribed_symbols
                    )
                    pending = [
                        symbol for symbol in normalized_symbols
                        if symbol in self._subscribed_symbols
                    ]
                    for offset in range(0, len(pending), 500):
                        batch = pending[offset:offset + 500]
                        try:
                            self._context.unsubscribe(batch, [self._sub_type])
                            self._subscribed_symbols = self._read_active_subscriptions_locked()
                            self._pending_unsubscribe.difference_update(
                                symbol for symbol in batch
                                if symbol not in self._subscribed_symbols
                            )
                        except Exception as exc:
                            failures.append((batch, exc))
                            logger.exception(
                                "LONGBRIDGE_UNSUBSCRIBE_FAILED | symbols=%s",
                                ",".join(batch),
                            )
                except Exception as exc:
                    failures.append((normalized_symbols, exc))
                    logger.exception("LONGBRIDGE_SUBSCRIPTION_STATE_READ_FAILED_DURING_UNSUBSCRIBE")

            for normalized in normalized_symbols:
                if normalized not in self._subscribed_symbols:
                    self._latest_fields.pop(normalized, None)
                    self._session_dates.pop(normalized, None)
                    self._sessions.pop(normalized, None)
                    self._latest_quote_timestamps.pop(normalized, None)
                    self._latest_quote_sequences.pop(normalized, None)

        if failures:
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
        with self._subscription_lock:
            monitor = self._monitors.get(normalized)

        # PushQuote.timestamp is the time of the latest price, not necessarily
        # the time this sparse field update was delivered. Use receive time for
        # session assignment and daily-bar placement.
        received_at = now_et()
        session = session_for_time(received_at)
        session_date = received_at.date()
        if session in {"OVERNIGHT", "MAINTENANCE"} and received_at.hour >= 20:
            session_date = next_trading_day(session_date)
        if session in {"CLOSED", "MAINTENANCE"}:
            logger.debug(
                "LONGBRIDGE_QUOTE_OUTSIDE_ACTIVE_SESSION | symbol=%s | session=%s | received_at=%s",
                normalized, session, received_at.isoformat(),
            )
            return None

        raw_timestamp = self._value(raw_quote, "timestamp")
        if raw_timestamp is None:
            quote_timestamp = received_at.astimezone(timezone.utc)
        elif isinstance(raw_timestamp, datetime):
            quote_timestamp = raw_timestamp
            if quote_timestamp.tzinfo is None:
                quote_timestamp = quote_timestamp.replace(tzinfo=timezone.utc)
            quote_timestamp = quote_timestamp.astimezone(timezone.utc)
        elif isinstance(raw_timestamp, (int, float)) and not isinstance(raw_timestamp, bool):
            quote_timestamp = datetime.fromtimestamp(float(raw_timestamp), tz=timezone.utc)
        else:
            try:
                timestamp_text = str(raw_timestamp).replace("Z", "+00:00")
                quote_timestamp = datetime.fromisoformat(timestamp_text)
                if quote_timestamp.tzinfo is None:
                    quote_timestamp = quote_timestamp.replace(tzinfo=timezone.utc)
                quote_timestamp = quote_timestamp.astimezone(timezone.utc)
            except (TypeError, ValueError, OverflowError):
                quote_timestamp = received_at.astimezone(timezone.utc)

        raw_sequence = self._value(raw_quote, "sequence")
        sequence = None
        if raw_sequence is not None:
            try:
                sequence = int(raw_sequence)
            except (TypeError, ValueError, OverflowError):
                sequence = None

        raw_tag = self._value(raw_quote, "tag")
        tag_value = getattr(raw_tag, "value", raw_tag)
        revised_after_close = str(tag_value) in {"1", "1.0"}

        incoming = {}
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
            except (TypeError, ValueError, OverflowError):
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
            incoming[field_name] = numeric_value

        if not incoming:
            logger.warning(
                "LONGBRIDGE_EMPTY_OR_INVALID_QUOTE_IGNORED | symbol=%s | quote_timestamp=%s",
                normalized, quote_timestamp.isoformat(),
            )
            return None

        with self._subscription_lock:
            previous_session_date = self._session_dates.get(normalized)
            previous_session = self._sessions.get(normalized)
            if (
                previous_session_date is not None
                and (previous_session_date != session_date or previous_session != session)
            ):
                # Quote fields and sequence numbers are session-scoped.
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
            if sequence is not None:
                self._latest_quote_sequences[normalized] = sequence

            fields = self._latest_fields.setdefault(normalized, {})
            changed = {}

            if "price" in incoming:
                previous_price_timestamp = self._latest_quote_timestamps.get(normalized)
                stale_price = (
                    sequence is None
                    and previous_price_timestamp is not None
                    and quote_timestamp < previous_price_timestamp
                    and not revised_after_close
                )
                if stale_price:
                    logger.warning(
                        "LONGBRIDGE_STALE_PRICE_FIELD_IGNORED | symbol=%s | quote_timestamp=%s | latest_price_timestamp=%s",
                        normalized, quote_timestamp.isoformat(),
                        previous_price_timestamp.isoformat(),
                    )
                else:
                    fields["last_done"] = incoming["price"]
                    self._latest_quote_timestamps[normalized] = quote_timestamp
                    changed["price"] = incoming["price"]

            if "open" in incoming:
                previous_open = fields.get("open")
                fields["open"] = incoming["open"]
                if previous_open != incoming["open"]:
                    changed["open"] = incoming["open"]

            if "high" in incoming:
                previous_high = fields.get("high")
                next_high = (
                    incoming["high"]
                    if revised_after_close or previous_high is None
                    else max(float(previous_high), incoming["high"])
                )
                fields["high"] = next_high
                if previous_high != next_high:
                    changed["high"] = next_high

            if "low" in incoming:
                previous_low = fields.get("low")
                next_low = (
                    incoming["low"]
                    if revised_after_close or previous_low is None
                    else min(float(previous_low), incoming["low"])
                )
                fields["low"] = next_low
                if previous_low != next_low:
                    changed["low"] = next_low

            if "volume" in incoming:
                previous_volume = fields.get("volume")
                next_volume = (
                    incoming["volume"]
                    if revised_after_close or previous_volume is None
                    else max(float(previous_volume), incoming["volume"])
                )
                fields["volume"] = next_volume
                if previous_volume != next_volume:
                    changed["volume"] = next_volume

            if not changed:
                return None

            canonical = self._symbol_aliases.get(
                normalized, self.canonical_symbol(normalized)
            )
            event_meta = {
                "timestamp": received_at.isoformat(),
                "quote_timestamp": quote_timestamp.isoformat(),
                "session": session,
                "sequence": sequence,
            }
            price = fields.get("last_done")
            high = max(float(fields.get("high", price or 0)), float(price or 0))
            low = min(float(fields.get("low", price or 0)), float(price or 0))
            if price is not None:
                fields["high"] = high
                fields["low"] = low
            volume = float(fields.get("volume", 0) or 0)
            volume_available = "volume" in fields
            open_price = (
            float(fields["open"]) if fields.get("open") is not None else None
        )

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
        if "price" in changed and self.on_quote is not None:
            try:
                self.on_quote(canonical, {
                    "price": float(price),
                    "volume": volume,
                    **event_meta,
                })
            except Exception:
                logger.exception(
                    "LONGBRIDGE_LEGACY_QUOTE_CALLBACK_FAILED | symbol=%s",
                    normalized,
                )

        # A sparse volume/high/low push still refreshes the model with the
        # latest cached price; the price timestamp is not used as receive time.
        if price is None:
            logger.info(
                "LONGBRIDGE_SPARSE_QUOTE_FIELDS_DISPATCHED | symbol=%s | fields=%s | received_at=%s",
                normalized, ",".join(changed), received_at.isoformat(),
            )
            return None

        if normalized not in self._first_quote_logged:
            self._first_quote_logged.add(normalized)
            logger.info("تم استلام أول تحديث سعر من Longbridge | الرمز: %s", normalized)

        if monitor is None:
            logger.info(
                "LONGBRIDGE_QUOTE_NO_MODEL_MONITOR | symbol=%s | subscribed=%s | price=%.6f",
                normalized, normalized in self._subscribed_symbols, float(price),
            )
            return None

        try:
            alert = monitor.update_live(
                timestamp=received_at,
                price=float(price),
                high=float(high),
                low=float(low),
                volume=float(volume),
                open_price=open_price,
                session=session,
                session_date=session_date,
                quote_timestamp=quote_timestamp,
                sequence=sequence,
                volume_available=volume_available,
                revised_after_close=revised_after_close,
            )
        except Exception:
            logger.exception(
                "فشل تحديث نموذج السهم من بيانات Longbridge اللحظية | الرمز: %s",
                normalized,
            )
            return None

        logger.info(
            "LONGBRIDGE_MONITOR_UPDATED | symbol=%s | price=%.6f | volume=%.0f | changed_fields=%s | quote_timestamp=%s | received_at=%s | session=%s",
            normalized, float(price), float(volume), ",".join(changed),
            quote_timestamp.isoformat(), received_at.isoformat(), session,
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
        self._watchdog_stop.set()
        watchdog = self._watchdog_thread
        if watchdog is not None and watchdog.is_alive():
            watchdog.join(timeout=2.0)
        context = None
        with self._subscription_lock:
            context = self._context
            self._context = None
            # Clear all connection and per-symbol state even if SDK shutdown fails.
            self._subscribed_symbols.clear()
            self._desired_symbols.clear()
            self._pending_unsubscribe.clear()
            self._latest_fields.clear()
            self._session_dates.clear()
            self._sessions.clear()
            self._latest_quote_timestamps.clear()
            self._latest_quote_sequences.clear()
            self._first_quote_logged.clear()
            self._monitors.clear()
            self._symbol_aliases.clear()
        if context is not None:
            try:
                context.close()
            except Exception:
                logging.getLogger("minervini_v2.longbridge").exception(
                    "LONGBRIDGE_CONTEXT_CLOSE_FAILED"
                )
