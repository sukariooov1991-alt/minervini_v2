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

        # Sparse quote events may carry only volume/high/low. Never forward a
        # cached last_done as if it were a fresh exchange price tick.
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
            self.on_alert(canonical, alert)
            logger.info("LONGBRIDGE_ALERT_CALLBACK_RETURNED | symbol=%s", canonical)
        return alert
