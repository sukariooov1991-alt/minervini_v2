"""HTTP & WebSocket server connecting MinerviniScanner with web/index.html."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import queue
import socket
import struct
import sys
import threading
import traceback
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Set
from urllib.parse import urlsplit

from dotenv import load_dotenv

# Load .env before importing modules that read configuration at import time.
load_dotenv()

from minervini_v2.data.market_time import now_et, session_for_time  # noqa: E402
from minervini_v2.scanner import MinerviniScanner  # noqa: E402
from minervini_v2.ai.gemini_auditor import audit_symbol, is_configured as gemini_is_configured  # noqa: E402
from minervini_v2.ai.telegram_notifier import (  # noqa: E402
    is_configured as telegram_is_configured,
    send_candidate_notification,
)

logger = logging.getLogger("minervini_v2.server")
if not logger.handlers:
    _srv_handler = logging.StreamHandler(sys.stdout)
    _srv_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_srv_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_WEBSOCKET_FRAME_BYTES = 64 * 1024


def _should_auto_monitor(result: Dict[str, Any]) -> bool:
    """Every visible manual-search card receives live market data, regardless of filters."""
    return isinstance(result, dict) and bool(result.get("stage"))


MAX_REQUEST_BODY_BYTES = 32768


def _origin_is_allowed(handler) -> bool:
    origin = handler.headers.get("Origin")
    if not origin:
        return True
    try:
        parsed_origin = urlsplit(origin)
    except ValueError:
        return False
    origin_host = parsed_origin.netloc.lower()
    request_host = str(handler.headers.get("Host") or "").lower()
    return (
        parsed_origin.scheme in {"http", "https"}
        and bool(origin_host)
        and origin_host == request_host
    )


def _read_json_payload(handler) -> Optional[Dict[str, Any]]:
    try:
        content_length = int(handler.headers.get("Content-Length", "0") or "0")
    except (TypeError, ValueError):
        handler.close_connection = True
        handler._send_json({"error": "Invalid Content-Length."}, status=400)
        return None
    if content_length < 0:
        handler.close_connection = True
        handler._send_json({"error": "Invalid Content-Length."}, status=400)
        return None
    if content_length > MAX_REQUEST_BODY_BYTES:
        handler.close_connection = True
        handler._send_json({"error": "Request body is too large."}, status=413)
        return None
    raw = handler.rfile.read(content_length) if content_length else b"{}"
    if len(raw) != content_length and content_length:
        handler.close_connection = True
        handler._send_json({"error": "Incomplete request body."}, status=400)
        return None
    try:
        payload = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        handler._send_json({"error": "Invalid JSON request body."}, status=400)
        return None
    if not isinstance(payload, dict):
        handler._send_json({"error": "JSON request body must be an object."}, status=400)
        return None
    return payload


class WebSocketHub:
    """Broadcasts JSON messages to connected browser WebSocket clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: Set[socket.socket] = set()
        self._send_locks: Dict[socket.socket, threading.Lock] = {}
        self._outboxes: Dict[socket.socket, queue.Queue] = {}
        self._outbox_size = 128


    @staticmethod
    def _encode_text_frame(payload_text: str) -> bytes:
        data = payload_text.encode("utf-8")
        length = len(data)
        header = bytearray([0x81])
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))
        return bytes(header) + data

    def register(
        self,
        conn: socket.socket,
        initial_frame: bytes | None = None,
        initial_frames: list[bytes] | None = None,
    ) -> None:
        # Queue the snapshot and its current quote replay before exposing this
        # client to broadcasts. This guarantees snapshot-first FIFO ordering.
        frames = list(initial_frames or [])
        if initial_frame is not None:
            frames.insert(0, initial_frame)
        # A reconnect can need one snapshot plus one replay frame per watched
        # symbol. Size the queue for that initial burst so a large watchlist
        # cannot fail the WebSocket handshake before the writer starts.
        outbox: queue.Queue = queue.Queue(
            maxsize=max(self._outbox_size, len(frames) + 128)
        )
        for frame in frames:
            outbox.put_nowait(frame)
        with self._lock:
            self._clients.add(conn)
            self._send_locks.setdefault(conn, threading.Lock())
            self._outboxes[conn] = outbox
            client_count = len(self._clients)
        logger.info("BROWSER_WS_CLIENT_CONNECTED | clients=%d", client_count)
        threading.Thread(
            target=self._writer_loop,
            args=(conn, outbox),
            name="websocket-writer",
            daemon=True,
        ).start()

    def _writer_loop(self, conn: socket.socket, outbox: queue.Queue) -> None:
        while True:
            frame = outbox.get()
            if frame is None:
                return
            try:
                self.send_frame(conn, frame)
                logger.info("BROWSER_WS_FRAME_SENT | bytes=%d", len(frame))
            except (OSError, RuntimeError):
                logger.exception("BROWSER_WS_FRAME_SEND_FAILED")
                self._drop_client(conn)
                return

    def unregister(self, conn: socket.socket) -> None:
        with self._lock:
            was_connected = conn in self._clients
            self._clients.discard(conn)
            self._send_locks.pop(conn, None)
            outbox = self._outboxes.pop(conn, None)
        if was_connected:
            logger.info("BROWSER_WS_CLIENT_DISCONNECTED | clients=%d", len(self._clients))
        if outbox is not None:
            # Ensure a full queue cannot strand its writer thread on get().
            try:
                outbox.put_nowait(None)
            except queue.Full:
                while True:
                    try:
                        outbox.get_nowait()
                    except queue.Empty:
                        break
                try:
                    outbox.put_nowait(None)
                except queue.Full:
                    pass

    def _drop_client(self, conn: socket.socket) -> None:
        self.unregister(conn)
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            conn.close()
        except OSError:
            pass

    def send_frame(self, conn: socket.socket, frame: bytes) -> None:
        with self._lock:
            send_lock = self._send_locks.get(conn)
        if send_lock is None:
            return
        with send_lock:
            conn.sendall(frame)

    def broadcast(self, message: Dict[str, Any]) -> None:
        """Queue broadcasts so a slow browser can never stall the scan worker."""
        encoded = self._encode_text_frame(json.dumps(message, ensure_ascii=False, default=str))
        with self._lock:
            recipients = list(self._outboxes.items())
        is_live_message = message.get("live") is True or message.get("type") == "live_quote"
        card = message.get("card") or {}
        symbol = card.get("symbol") or message.get("symbol")
        price = card.get("price") if card else message.get("price")
        if is_live_message:
            logger.info(
                "BROWSER_WS_LIVE_BROADCAST | type=%s | symbol=%s | price=%s | clients=%d",
                message.get("type"), symbol, price, len(recipients),
            )
        for conn, outbox in recipients:
            try:
                outbox.put_nowait(encoded)
                if is_live_message:
                    logger.info(
                        "BROWSER_WS_LIVE_QUEUED | type=%s | symbol=%s | price=%s | queue_size=%d",
                        message.get("type"), symbol, price, outbox.qsize(),
                    )
            except queue.Full:
                # A client that cannot keep up is disconnected; scan and other
                # clients continue without waiting for its TCP send buffer.
                self._drop_client(conn)

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._clients)
            outboxes = list(self._outboxes.values())
            self._clients.clear()
            self._send_locks.clear()
            self._outboxes.clear()
        for outbox in outboxes:
            try:
                outbox.put_nowait(None)
            except queue.Full:
                while True:
                    try:
                        outbox.get_nowait()
                    except queue.Empty:
                        break
                try:
                    outbox.put_nowait(None)
                except queue.Full:
                    pass
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except Exception as exc:
                logger.error(
                    "تعذر إغلاق اتصال WebSocket | الموقع: WebSocketHub.close_all | السبب: %s\\n%s",
                    exc,
                    traceback.format_exc(),
                )


class ScannerAppState:
    def __init__(self) -> None:
        self.scanner = MinerviniScanner()
        self.ws_hub = WebSocketHub()
        self._lock = threading.RLock()
        self._emitter_stop = threading.Event()
        self._emitter_thread: threading.Thread | None = None
        self._emitted_symbols: Set[str] = set()
        self._last_card_snapshots: Dict[str, str] = {}
        self._last_session: str | None = None
        # Buffer exchange ticks that arrive before the post-scan card snapshot.
        self._latest_live_quotes: Dict[str, Dict[str, Any]] = {}
        # Prevent a slow optional Gemini review from being attached to a
        # newer manual analysis of the same symbol.
        self._symbol_service_generation: Dict[str, int] = {}
        self._scan_lock = threading.RLock()
        self._scan_stop_event = threading.Event()
        self._scan_thread: threading.Thread | None = None
        self._scan_progress: Dict[str, Any] = {
            "status": "idle", "total": 0, "completed": 0, "succeeded": 0,
            "failed": 0, "current_symbol": None, "percent": 0,
            "message": "لم يبدأ الفحص بعد.",
        }

        self.scanner.on_result = self._on_scan_result
        self.scanner.on_live_alert = self._on_live_alert
        # Raw quote fields are forwarded independently from the recalculated
        # model/card event produced by the scanner's live-alert callback.
        self.scanner.longbridge.on_price = self._handle_live_price
        self.scanner.longbridge.on_volume = self._handle_live_volume
        self.scanner.longbridge.on_high = self._handle_live_high
        self.scanner.longbridge.on_low = self._handle_live_low
        self.scanner.longbridge.on_open = self._handle_live_open
        self._start_emitter()

    def _on_scan_result(self, symbol: str, result: Dict[str, Any]) -> None:
        logger.info(
            "SERVER_SCAN_EVALUATION_RESULT | symbol=%s | stage=%s | setup_path=%s",
            symbol, result.get("stage"), result.get("setup_path"),
        )
        self._publish_symbol_update(symbol)

    def _on_live_alert(self, symbol: str, alert_or_result: object) -> None:
        canonical = self.scanner._canonical_symbol(symbol)
        alert_data = (
            alert_or_result.to_dict()
            if hasattr(alert_or_result, "to_dict")
            else alert_or_result
        )
        alert_fields = (
            alert_data.get("latest_alert", alert_data)
            if isinstance(alert_data, dict) else {}
        )
        logger.info(
            "SERVER_LONGBRIDGE_ALERT | symbol=%s | alert_type=%s | last_price=%s | last_volume=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s",
            canonical, type(alert_or_result).__name__,
            alert_fields.get("last_price"), alert_fields.get("last_volume"),
            alert_fields.get("stop_loss"), alert_fields.get("entry_zone_low"),
            alert_fields.get("entry_zone_high"), alert_fields.get("target"),
        )
        current = self.scanner.results.get(canonical) or {}
        latest = current.get("latest_alert") or {}
        logger.info(
            "SERVER_LONGBRIDGE_ALERT_STORED | symbol=%s | last_price=%s | last_volume=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s",
            canonical, latest.get("last_price"), latest.get("last_volume"),
            latest.get("stop_loss"), latest.get("entry_zone_low"),
            latest.get("entry_zone_high"), latest.get("target"),
        )
        self._publish_symbol_update(canonical, is_live_quote=True)

    def _publish_live_field(self, symbol: str, field: str, payload: Dict[str, Any]) -> None:
        """Cache and broadcast one exchange field without coupling other fields."""
        # Apply a session transition before caching the first tick from the
        # new session, so an emitter race cannot immediately clear that tick.
        self._publish_session_if_changed()
        canonical = self.scanner._canonical_symbol(symbol)
        value = payload.get(field)
        if value is None:
            return
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(numeric_value):
            return
        tick_session = str(payload.get("session") or self.current_session())
        current_session = self.current_session()
        if tick_session != current_session:
            logger.warning(
                "SERVER_STALE_SESSION_FIELD_IGNORED | symbol=%s | field=%s | tick_session=%s | current_session=%s",
                canonical, field, tick_session, current_session,
            )
            return
        message = {
            "type": f"live_{field}",
            "live": True,
            "symbol": canonical,
            field: numeric_value,
            "timestamp": payload.get("timestamp"),
            "session": tick_session,
        }
        with self._lock:
            cached = self._latest_live_quotes.setdefault(canonical, {})
            cached[field] = numeric_value
            cached.setdefault("field_timestamps", {})[field] = message["timestamp"]
            cached["session"] = message["session"]
        logger.info(
            "SERVER_LIVE_FIELD_FORWARDED | symbol=%s | field=%s | value=%s | timestamp=%s",
            canonical, field, numeric_value, message["timestamp"],
        )
        self.ws_hub.broadcast(message)

    def _handle_live_price(self, symbol: str, payload: Dict[str, Any]) -> None:
        self._publish_live_field(symbol, "price", payload)

    def _handle_live_volume(self, symbol: str, payload: Dict[str, Any]) -> None:
        self._publish_live_field(symbol, "volume", payload)

    def _handle_live_high(self, symbol: str, payload: Dict[str, Any]) -> None:
        self._publish_live_field(symbol, "high", payload)

    def _handle_live_low(self, symbol: str, payload: Dict[str, Any]) -> None:
        self._publish_live_field(symbol, "low", payload)

    def _handle_live_open(self, symbol: str, payload: Dict[str, Any]) -> None:
        self._publish_live_field(symbol, "open", payload)

    def _latest_live_quote_messages(self, symbols) -> list[Dict[str, Any]]:
        """Replay each cached exchange field through its independent event path."""
        field_names = ("price", "volume", "high", "low", "open")
        messages = []
        with self._lock:
            for symbol in dict.fromkeys(symbols):
                cached = self._latest_live_quotes.get(symbol)
                if not cached:
                    continue
                for field in field_names:
                    if cached.get(field) is None:
                        continue
                    messages.append({
                        "type": f"live_{field}",
                        "live": True,
                        "symbol": symbol,
                        field: cached[field],
                        "timestamp": (cached.get("field_timestamps") or {}).get(field),
                        "session": cached.get("session", self.current_session()),
                    })
        return messages

    def _start_emitter(self) -> None:
        if self._emitter_thread is not None and self._emitter_thread.is_alive():
            return
        self._emitter_stop.clear()
        self._emitter_thread = threading.Thread(target=self._emit_loop, daemon=True)
        self._emitter_thread.start()

    def _emit_loop(self) -> None:
        """Publish market-session transitions; cards are event-driven."""
        while not self._emitter_stop.is_set():
            try:
                self._publish_session_if_changed()
            except Exception as exc:
                logger.error(
                    "خطأ في حلقة متابعة التقدم | الموقع: ScannerAppState._emit_loop | السبب: %s\\n%s",
                    exc,
                    traceback.format_exc(),
                )
            self._emitter_stop.wait(0.35)

    def _publish_session_if_changed(self) -> None:
        """Broadcast market-session transitions."""
        session = self.current_session()
        symbols_to_refresh = []
        with self._lock:
            if session == self._last_session:
                return
            previous_session = self._last_session
            if previous_session is not None:
                # Snapshot the scanner mapping before changing session state.
                # The scanner can add a result on an HTTP worker while this
                # emitter runs; a failed iteration must leave _last_session
                # unchanged so the transition is retried on the next pass.
                results_snapshot = list(self.scanner.results.items())
                # Never replay a quote from a different market session as if
                # it were current. Keep the last value for diagnostics, but
                # mark it non-live until a quote arrives in this session.
                self._latest_live_quotes.clear()
                for symbol, result in results_snapshot:
                    latest_alert = result.get("latest_alert")
                    if isinstance(latest_alert, dict):
                        latest_alert["price_is_live"] = False
                        latest_alert["volume_is_live"] = False
                        symbols_to_refresh.append(symbol)
            self._last_session = session
        self.ws_hub.broadcast({"type": "market_session", "session": session})
        for symbol in symbols_to_refresh:
            self._publish_symbol_update(symbol)

    def _publish_symbol_update(self, symbol: str, is_live_quote: bool = False) -> None:
        # Publish cards immediately after manual analysis and live updates.
        # Building cards can calculate entry previews and is unnecessary during scanning.
        canonical = self.scanner._canonical_symbol(symbol)
        with self._lock:
            card = self.scanner.build_card_for_symbol(canonical, include_waiting=True)
            already_emitted = canonical in self._emitted_symbols
            if card is None:
                if not already_emitted:
                    return
                self._emitted_symbols.discard(canonical)
                self._last_card_snapshots.pop(canonical, None)
                payload = {
                    "type": "card_removed",
                    "symbol": canonical,
                    "session": self.current_session(),
                }
            else:
                snap = json.dumps(card, ensure_ascii=False, sort_keys=True, default=str)
                prev_snap = self._last_card_snapshots.get(canonical)
                if already_emitted and prev_snap == snap:
                    if is_live_quote:
                        logger.info("SERVER_LIVE_CARD_UNCHANGED | symbol=%s | price=%s", canonical, card.get("price"))
                    return
                self._emitted_symbols.add(canonical)
                self._last_card_snapshots[canonical] = snap
                msg_type = "card_update" if already_emitted else "card_added"
                payload = {
                    "type": msg_type,
                    "live": is_live_quote,
                    "session": self.current_session(),
                    "card": card,
                }
        if is_live_quote:
            logger.info(
                "SERVER_LIVE_CARD_PUBLISHED | type=%s | symbol=%s | price=%s | live=true",
                payload.get("type"),
                canonical,
                (payload.get("card") or {}).get("price"),
            )
        self.ws_hub.broadcast(payload)

    def _publish_all_symbol_updates(self) -> None:
        """Refresh every visible card after global market context changes."""
        symbols = list(dict.fromkeys(
            list(self.scanner._card_order)
            + list(self.scanner._saved_cards)
            + list(self.scanner.results)
        ))
        for symbol in symbols:
            self._publish_symbol_update(symbol)

    def current_session(self) -> str:
        return session_for_time(now_et())

    def status_payload(self) -> Dict[str, Any]:
        with self._lock:
            try:
                cards = self.scanner.to_ui_cards(include_waiting=True)
            except Exception:
                logger.exception("STATUS_CARD_SNAPSHOT_FAILED")
                cards = [
                    json.loads(snapshot)
                    for snapshot in self._last_card_snapshots.values()
                ]
            return {
                "session": self.current_session(),
                "cards": cards,
                "scan": self.scan_progress_payload(),
            }

    def scan_progress_payload(self) -> Dict[str, Any]:
        with self._scan_lock:
            return dict(self._scan_progress)

    def _publish_scan_progress(self) -> None:
        self.ws_hub.broadcast({
            "type": "scan_progress",
            "scan": self.scan_progress_payload(),
        })

    def start_bulk_scan(self, symbols: list[str]) -> bool:
        if not isinstance(symbols, list):
            raise ValueError("symbols must be a list")
        canonical_symbols = []
        seen = set()
        for raw in symbols:
            if not isinstance(raw, str):
                raise ValueError("each scan symbol must be text")
            value = raw.strip()
            if not value or len(value) > 24 or any(ch.isspace() for ch in value):
                raise ValueError(f"invalid scan symbol: {raw!r}")
            canonical = self.scanner._canonical_symbol(value)
            if canonical not in seen:
                seen.add(canonical)
                canonical_symbols.append(canonical)
        if not canonical_symbols:
            raise ValueError("أدخل قائمة رموز صحيحة لبدء الفحص.")
        if len(canonical_symbols) > 1000:
            raise ValueError("الحد الأقصى للفحص الواحد هو 1000 رمز.")

        with self._scan_lock:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                return False
            self._scan_stop_event.clear()
            self._scan_progress = {
                "status": "running", "total": len(canonical_symbols),
                "completed": 0, "succeeded": 0, "failed": 0,
                "current_symbol": None, "percent": 0,
                "message": f"بدأ الفحص — {len(canonical_symbols)} سهم.",
            }
            self._scan_thread = threading.Thread(
                target=self._run_bulk_scan,
                args=(canonical_symbols,),
                name="minervini-bulk-scan",
                daemon=True,
            )
            self._scan_thread.start()
        self._publish_scan_progress()
        return True

    def stop_bulk_scan(self) -> bool:
        with self._scan_lock:
            if self._scan_thread is None or not self._scan_thread.is_alive():
                return False
            self._scan_stop_event.set()
            self._scan_progress["status"] = "stopping"
            self._scan_progress["message"] = (
                "طلب الإيقاف — سينتهي بعد اكتمال تحليل السهم الجاري."
            )
        self._publish_scan_progress()
        return True

    def _run_bulk_scan(self, symbols: list[str]) -> None:
        total = len(symbols)
        try:
            # Refresh the shared market index once, not once per ticker.
            self.scanner.load_market_data()
        except Exception as market_exc:
            logger.exception("BULK_SCAN_MARKET_INDEX_REFRESH_FAILED")
            if self.scanner.index_df is None:
                self.scanner.refresh_market_filter()
            else:
                self.scanner.market_status["market_favorable"] = None
                self.scanner.market_status["data_stale"] = True
                reasons = list(self.scanner.market_status.get("reasons") or [])
                reasons.append(f"market index refresh failed; using the last available snapshot: {market_exc}")
                self.scanner.market_status["reasons"] = reasons
        monitor_symbols = []
        for symbol in symbols:
            if self._scan_stop_event.is_set():
                break
            with self._scan_lock:
                self._scan_progress["current_symbol"] = symbol
                self._scan_progress["message"] = f"جاري تحليل {symbol}..."
            self._publish_scan_progress()

            failed = False
            try:
                result = self.scanner.scan_symbol(symbol, refresh_market=False)
                fundamentals = result.get("fundamentals") or {}
                if (
                    result.get("stage") in {"DATA_ERROR", "ANALYSIS_ERROR"}
                    or fundamentals.get("status") == "UNAVAILABLE"
                ):
                    failed = True
                if _should_auto_monitor(result):
                    # Register monitors during the scan, then subscribe them
                    # in one batch after the historical analysis loop.
                    self.scanner.start_live_monitoring(symbol, subscribe=False)
                    monitor_symbols.append(symbol)
                self._publish_symbol_update(symbol)
            except Exception:
                failed = True
                logger.exception("BULK_SCAN_SYMBOL_FAILED | symbol=%s", symbol)

            with self._scan_lock:
                self._scan_progress["completed"] += 1
                self._scan_progress["failed"] += int(failed)
                self._scan_progress["succeeded"] += int(not failed)
                self._scan_progress["percent"] = round(
                    self._scan_progress["completed"] / total * 100, 1
                )
                self._scan_progress["message"] = (
                    f"اكتمل {self._scan_progress['completed']} من {total} — "
                    f"ناجح: {self._scan_progress['succeeded']}، "
                    f"أخطاء: {self._scan_progress['failed']}."
                )
            self._publish_scan_progress()

        if monitor_symbols:
            with self._scan_lock:
                self._scan_progress["current_symbol"] = None
                self._scan_progress["message"] = (
                    f"اكتمل تحليل {self._scan_progress['completed']} سهم؛ "
                    "جارٍ مزامنة اشتراكات Longbridge دفعة واحدة..."
                )
            self._publish_scan_progress()
            try:
                accepted = set(self.scanner.longbridge.subscribe_many(monitor_symbols))
                for symbol in monitor_symbols:
                    result = self.scanner.results.get(symbol)
                    if result is None:
                        continue
                    subscribed = symbol in accepted
                    result["live_monitor_subscribed"] = subscribed
                    if subscribed:
                        result.pop("live_monitor_error", None)
                    else:
                        result["live_monitor_error"] = (
                            "Longbridge did not confirm this symbol in the accepted subscription set."
                        )
                logger.info(
                    "BULK_SCAN_LONGBRIDGE_SUBSCRIPTIONS | requested=%d | accepted=%d",
                    len(monitor_symbols), len(accepted),
                )
            except Exception as exc:
                logger.exception("BULK_SCAN_LONGBRIDGE_BULK_SUBSCRIBE_FAILED")
                for symbol in monitor_symbols:
                    result = self.scanner.results.get(symbol)
                    if result is not None:
                        result["live_monitor_subscribed"] = False
                        result["live_monitor_error"] = str(exc)
            self._publish_all_symbol_updates()

        with self._scan_lock:
            stopped = self._scan_stop_event.is_set()
            self._scan_progress["status"] = "stopped" if stopped else "completed"
            self._scan_progress["current_symbol"] = None
            if stopped:
                self._scan_progress["message"] = (
                    f"توقف الفحص بعد {self._scan_progress['completed']} من {total} سهم."
                )
            else:
                self._scan_progress["percent"] = 100
                self._scan_progress["message"] = (
                    f"اكتمل الفحص: {total} سهم — "
                    f"ناجح: {self._scan_progress['succeeded']}، "
                    f"أخطاء: {self._scan_progress['failed']}."
                )
        self._publish_scan_progress()

    def begin_symbol_analysis(self, symbol: str) -> int:
        """Return a generation token for this symbol's latest manual analysis."""
        with self._lock:
            generation = self._symbol_service_generation.get(symbol, 0) + 1
            self._symbol_service_generation[symbol] = generation
            return generation

    def invalidate_symbol_services(self, symbol: str) -> None:
        """Invalidate optional work already running for a dismissed symbol."""
        with self._lock:
            self._symbol_service_generation[symbol] = (
                self._symbol_service_generation.get(symbol, 0) + 1
            )

    def _start_symbol_services(self, symbol: str, generation: int) -> None:
        """Run optional Gemini review and Telegram notification for one manual search."""
        if not (gemini_is_configured() or telegram_is_configured()):
            return
        threading.Thread(
            target=self._run_symbol_services,
            args=(symbol, generation),
            name=f"symbol-services-{symbol}",
            daemon=True,
        ).start()

    def _run_symbol_services(self, symbol: str, generation: int) -> None:
        try:
            with self._lock:
                if self._symbol_service_generation.get(symbol) != generation:
                    return
                source_result = self.scanner.results.get(symbol)
                source_frame = self.scanner._stock_data.get(symbol)
                if source_result is None:
                    return
                result_snapshot = dict(source_result)
                frame_snapshot = source_frame.copy() if source_frame is not None else None

            if gemini_is_configured() and frame_snapshot is not None:
                audit = audit_symbol(symbol, frame_snapshot, result_snapshot)
            else:
                audit = {
                    "status": "NOT_CONFIGURED" if not gemini_is_configured() else "NO_CANDLE_DATA",
                    "summary": (
                        "Gemini API key is not configured."
                        if not gemini_is_configured()
                        else "Historical candle data was unavailable for this audit."
                    ),
                }

            with self._lock:
                # Ignore results from an older analysis, even if the symbol
                # was searched again before the previous request completed.
                if self._symbol_service_generation.get(symbol) != generation:
                    logger.info(
                        "SYMBOL_SERVICES_RESULT_IGNORED_STALE_GENERATION | symbol=%s | generation=%d",
                        symbol, generation,
                    )
                    return
                # A slow Gemini response must not resurrect a card after the
                # user has explicitly dismissed that symbol.
                if symbol not in self.scanner._card_order:
                    logger.info(
                        "SYMBOL_SERVICES_RESULT_IGNORED_DISMISSED_SYMBOL | symbol=%s",
                        symbol,
                    )
                    return
                current_result = self.scanner.results.get(symbol)
                if current_result is not None:
                    current_result["gemini_audit"] = audit
                    notification_snapshot = dict(current_result)
                else:
                    notification_snapshot = result_snapshot

            if (
                telegram_is_configured()
                and notification_snapshot.get("stage")
                in {"WAITING", "READY_FOR_LIVE_MONITORING"}
            ):
                send_candidate_notification(symbol, notification_snapshot, audit)

            self._publish_symbol_update(symbol)
        except Exception as exc:
            logger.exception("تعذر إكمال مراجعة السهم %s أو إرسال تنبيهه: %s", symbol, exc)

    def close(self) -> None:
        self.stop_bulk_scan()
        with self._scan_lock:
            scan_thread = self._scan_thread
        if scan_thread is not None and scan_thread.is_alive():
            scan_thread.join(timeout=2.0)
        self._emitter_stop.set()
        with self._lock:
            emitter = self._emitter_thread
        if emitter is not None and emitter.is_alive():
            emitter.join(timeout=1.0)
        self.ws_hub.close_all()
        self.scanner.close()


def _recv_exact(conn: socket.socket, size: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < size:
        part = conn.recv(size - len(chunks))
        if not part:
            return None
        chunks.extend(part)
    return bytes(chunks)


def _handle_ws_upgrade(handler: SimpleHTTPRequestHandler, state: ScannerAppState) -> None:
    if not _origin_is_allowed(handler):
        handler.send_error(HTTPStatus.FORBIDDEN, "WebSocket origin is not allowed")
        return

    key = handler.headers.get("Sec-WebSocket-Key", "").strip()
    if not key:
        handler.send_error(400, "Missing Sec-WebSocket-Key")
        return
    accept_raw = (key + WS_GUID).encode("utf-8")
    accept_b64 = base64.b64encode(hashlib.sha1(accept_raw).digest()).decode("ascii")

    response_headers = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept_b64}\r\n\r\n"
    ).encode("ascii")

    conn = handler.connection
    conn.sendall(response_headers)

    try:
        # Hold the state lock while building and registering the initial
        # snapshot. Updates that race with the handshake are then queued
        # after the snapshot instead of being lost between snapshot/register.
        with state._lock:
            snap_data = state.status_payload()
            init_msg = {
                "type": "snapshot",
                "session": snap_data.get("session", state.current_session()),
                "cards": snap_data.get("cards", []),
            }
            initial_frames = [
                WebSocketHub._encode_text_frame(
                    json.dumps(init_msg, ensure_ascii=False, default=str)
                )
            ]
            quote_messages = state._latest_live_quote_messages(
                card.get("symbol") for card in init_msg["cards"] if card.get("symbol")
            )
            initial_frames.extend(
                WebSocketHub._encode_text_frame(
                    json.dumps(message, ensure_ascii=False, default=str)
                )
                for message in quote_messages
            )
            logger.info(
                "BROWSER_WS_INITIAL_LIVE_QUOTES_QUEUED | count=%d",
                len(quote_messages),
            )
            state.ws_hub.register(conn, initial_frames=initial_frames)
        while not state._emitter_stop.is_set():
            hdr = _recv_exact(conn, 2)
            if hdr is None:
                break
            b1, b2 = hdr[0], hdr[1]
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if (b1 & 0x70) != 0 or not masked:
                state.ws_hub.send_frame(conn, struct.pack("!BBH", 0x88, 2, 1002))
                break
            if length == 126:
                ext = _recv_exact(conn, 2)
                if ext is None:
                    break
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = _recv_exact(conn, 8)
                if ext is None:
                    break
                length = struct.unpack("!Q", ext)[0]
            if length > MAX_WEBSOCKET_FRAME_BYTES:
                state.ws_hub.send_frame(conn, struct.pack("!BBH", 0x88, 2, 1009))
                break
            if opcode >= 0x8 and (not (b1 & 0x80) or length > 125):
                state.ws_hub.send_frame(conn, struct.pack("!BBH", 0x88, 2, 1002))
                break
            mask = _recv_exact(conn, 4)
            if mask is None:
                break
            payload = _recv_exact(conn, length)
            if payload is None:
                break
            payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
            if opcode == 0x8:
                close_payload = payload[:125]
                state.ws_hub.send_frame(
                    conn,
                    bytes((0x88, len(close_payload))) + close_payload,
                )
                break
            if opcode == 0x9:
                # RFC 6455 requires the Pong payload to echo the Ping payload.
                state.ws_hub.send_frame(
                    conn,
                    bytes((0x8A, len(payload))) + payload,
                )
    except OSError as exc:
        logger.debug(
            "انغلاق أو انقطاع اتصال WebSocket | الموقع: _handle_ws_upgrade | السبب: %s",
            exc,
        )
    except Exception as exc:
        logger.error(
            "خطأ غير متوقع في جلسة WebSocket | الموقع: _handle_ws_upgrade | السبب: %s\n%s",
            exc,
            traceback.format_exc(),
        )
    finally:
        state.ws_hub.unregister(conn)
        try:
            conn.close()
        except OSError:
            pass


def create_handler(state: ScannerAppState) -> Callable[..., SimpleHTTPRequestHandler]:
    class MinerviniRequestHandler(SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=WEB_DIR, **kwargs)

        def _authorized(self) -> bool:
            username = os.environ.get("MINERVINI_USERNAME")
            password = os.environ.get("MINERVINI_PASSWORD")
            # Authentication is opt-in so existing deployments remain
            # available until both credentials are configured in Render.
            if not username or not password:
                return True

            header = self.headers.get("Authorization", "")
            scheme, _, encoded = header.partition(" ")
            supplied_user = ""
            supplied_password = ""
            if scheme.lower() == "basic" and encoded:
                try:
                    decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
                    supplied_user, separator, supplied_password = decoded.partition(":")
                    if not separator:
                        supplied_user = supplied_password = ""
                except (ValueError, UnicodeDecodeError):
                    supplied_user = supplied_password = ""

            valid_user = hmac.compare_digest(supplied_user, username)
            valid_password = hmac.compare_digest(supplied_password, password)
            if valid_user and valid_password:
                return True

            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Minervini Scanner", charset="UTF-8"')
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return False

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def end_headers(self) -> None:
            # The dashboard HTML contains the card renderer; never let a mobile
            # browser keep an older copy after a deployment.
            if self.path.split("?", 1)[0] in ("/", "/index.html"):
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
            super().end_headers()

        def do_GET(self) -> None:
            if not self._authorized():
                return
            path = self.path.split("?", 1)[0]
            if path == "/ws":
                upgrade = (self.headers.get("Upgrade") or "").lower()
                if upgrade == "websocket":
                    _handle_ws_upgrade(self, state)
                    return
                self.send_error(426, "Upgrade Required")
                return
            if path == "/api/status":
                self._send_json(state.status_payload(), status=200)
                return
            if path == "/":
                self.path = "/index.html"
            return super().do_GET()

        def do_POST(self) -> None:
            if not self._authorized():
                return
            if not _origin_is_allowed(self):
                self.send_error(HTTPStatus.FORBIDDEN, "Request origin is not allowed")
                return
            path = self.path.split("?", 1)[0]
            if path == "/api/analyze":
                try:
                    payload = _read_json_payload(self)
                    if payload is None:
                        return
                    symbol = str(payload.get("symbol") or "").strip()
                    if not symbol:
                        self._send_json({"error": "أدخل رمز السهم أولاً."}, status=400)
                        return
                    if len(symbol) > 24 or any(ch.isspace() for ch in symbol):
                        self._send_json({"error": "رمز السهم غير صالح."}, status=400)
                        return
                    canonical = state.scanner._canonical_symbol(symbol)
                    service_generation = state.begin_symbol_analysis(canonical)
                    result = state.scanner.scan_symbol(canonical)

                    # Card visibility and strategy qualification are independent.
                    # Every manually searched symbol that produces a card must
                    # receive Longbridge price/volume updates, even when any
                    # analysis filter fails.
                    if _should_auto_monitor(result):
                        logger.info(
                            "SERVER_LONGBRIDGE_AUTO_MONITOR_BEGIN | symbol=%s | stage=%s | stage1=%s | stage2=%s | stage2_score=%s/7",
                            canonical, result.get("stage"),
                            (result.get("stage1") or {}).get("available"),
                            (result.get("stage2") or {}).get("passed"),
                            (result.get("stage2") or {}).get("score"),
                        )
                        try:
                            subscribed = state.scanner.start_live_monitoring(canonical, subscribe=True)
                            result = state.scanner.results.get(canonical, result)
                            result["live_monitor_subscribed"] = bool(subscribed)
                            if not subscribed:
                                result["live_monitor_error"] = (
                                    "Longbridge subscription was not accepted; check provider credentials, market-data permissions, and subscription response."
                                )
                            logger.info(
                                "SERVER_LONGBRIDGE_AUTO_MONITOR_RESULT | symbol=%s | accepted=%s | created=%s | error=%s",
                                canonical, bool(subscribed), result.get("live_monitor_created"),
                                result.get("live_monitor_error"),
                            )
                        except Exception as monitor_exc:
                            result["live_monitor_subscribed"] = False
                            result["live_monitor_error"] = str(monitor_exc)
                            logger.exception(
                                "SERVER_LONGBRIDGE_AUTO_MONITOR_FAILED | symbol=%s | error=%s",
                                canonical, monitor_exc,
                            )
                    # Publish every search result, including failed gates and
                    # provider/analysis errors, so the user can see diagnostics.
                    # A scan refreshes the shared market index. Republish all
                    # cards so the per-card market-regime panel stays consistent.
                    state._publish_all_symbol_updates()
                    card = state.scanner.build_card_for_symbol(canonical, include_waiting=True)
                    if card is not None:
                        state._start_symbol_services(canonical, service_generation)
                    message = None
                    if card is None:
                        message = result.get("reason") or (
                            "لم يستوفِ الرمز شروط الظهور في بطاقة التحليل."
                            if result.get("stage") == "STAGE2_FAILED"
                            else "تعذر إنشاء بطاقة لهذا الرمز."
                        )
                    self._send_json({
                        "symbol": canonical,
                        "stage": result.get("stage"),
                        "card": card,
                        "message": message,
                        "session": state.current_session(),
                    }, status=200)
                except Exception as exc:
                    logger.error(
                        "خطأ في تحليل رمز يدوي | الموقع: MinerviniRequestHandler.do_POST (/api/analyze) | السبب: %s\\n%s",
                        exc,
                        traceback.format_exc(),
                    )
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/scan":
                try:
                    payload = _read_json_payload(self)
                    if payload is None:
                        return
                    symbols = payload.get("symbols")
                    if not isinstance(symbols, list):
                        self._send_json({"error": "أرسل قائمة الأسهم في الحقل symbols."}, status=400)
                        return
                    if len(symbols) > 1000:
                        self._send_json({"error": "الحد الأقصى للفحص الواحد هو 1000 رمز."}, status=400)
                        return
                    started = state.start_bulk_scan(symbols)
                    if not started:
                        self._send_json({"error": "يوجد فحص جماعي قيد التشغيل بالفعل.", "scan": state.scan_progress_payload()}, status=409)
                        return
                    self._send_json({"scan": state.scan_progress_payload()}, status=202)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                except Exception as exc:
                    logger.exception("BULK_SCAN_START_FAILED")
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/scan/stop":
                stopped = state.stop_bulk_scan()
                self._send_json({
                    "stopped": stopped,
                    "scan": state.scan_progress_payload(),
                }, status=200)
                return
            if path == "/api/cards/delete":
                try:
                    payload = _read_json_payload(self)
                    if payload is None:
                        return
                    symbol = str(payload.get("symbol") or "").strip()
                    if symbol:
                        canonical = state.scanner._canonical_symbol(symbol)
                        state.invalidate_symbol_services(canonical)
                        state.scanner.dismiss_card(canonical)
                        with state._lock:
                            state._emitted_symbols.discard(canonical)
                            state._last_card_snapshots.pop(canonical, None)
                            state._latest_live_quotes.pop(canonical, None)
                        state.ws_hub.broadcast({
                            "type": "card_removed",
                            "symbol": canonical,
                            "session": state.current_session(),
                        })
                    self._send_json(state.status_payload(), status=200)
                except Exception as exc:
                    logger.error(
                        "خطأ في حذف البطاقة | الموقع: MinerviniRequestHandler.do_POST (/api/cards/delete) | السبب: %s\n%s",
                        exc,
                        traceback.format_exc(),
                    )
                    self._send_json({"error": str(exc)}, status=500)
                return
            self._send_json({"error": "Not found"}, status=404)

        def log_message(self, _format: str, *args) -> None:
            return

    return MinerviniRequestHandler


def run_server(host: str = "0.0.0.0", port: int | None = None) -> None:
    if port is None:
        port = int(os.environ.get("PORT", "8000"))
    state = ScannerAppState()
    if not (os.environ.get("MINERVINI_USERNAME") and os.environ.get("MINERVINI_PASSWORD")):
        logger.warning(
            "HTTP_AUTH_DISABLED | configure MINERVINI_USERNAME and MINERVINI_PASSWORD to protect the public dashboard"
        )
    server = ThreadingHTTPServer((host, port), create_handler(state))
    server.daemon_threads = True
    logger.info("تشغيل خادم Minervini و WebSocket | الموقع: run_server | العنوان: http://%s:%s", host, port)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        logger.info("إيقاف الخادم بناءً على إشارة المقاطعة | الموقع: run_server")
    finally:
        server.server_close()
        state.close()


if __name__ == "__main__":
    run_server()
