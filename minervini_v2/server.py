"""HTTP & WebSocket server connecting MinerviniScanner with web/index.html."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import queue
import socket
import struct
import sys
import threading
import traceback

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
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Set

from minervini_v2.data.market_time import now_et, session_for_time
from minervini_v2.scanner import MinerviniScanner
from minervini_v2.ai.gemini_auditor import audit_symbol, is_configured as gemini_is_configured
from minervini_v2.ai.telegram_notifier import (
    is_configured as telegram_is_configured,
    send_candidate_notification,
)


WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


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
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._scanning = False
        self._last_error: str | None = None
        self._worker: threading.Thread | None = None
        self._emitter_stop = threading.Event()
        self._emitter_thread: threading.Thread | None = None
        self._emitted_symbols: Set[str] = set()
        self._last_card_snapshots: Dict[str, str] = {}
        self._last_progress_seq: int = 0
        self._last_session: str | None = None
        self._post_scan_thread: threading.Thread | None = None
        # Buffer exchange ticks that arrive before the post-scan card snapshot.
        self._latest_live_quotes: Dict[str, Dict[str, Any]] = {}

        self._orig_eval = self.scanner._evaluate_loaded_symbol
        self._orig_handle_alert = self.scanner._handle_live_alert

        def _wrapped_eval(symbol: str, stock_df):
            logger.info("SERVER_SCAN_EVALUATION_ENTER | symbol=%s | bars=%d", symbol, len(stock_df) if stock_df is not None else 0)
            res = self._orig_eval(symbol, stock_df)
            logger.info("SERVER_SCAN_EVALUATION_EXIT | symbol=%s | stage=%s | setup_path=%s", res.get("symbol", symbol), res.get("stage"), res.get("setup_path"))
            self._publish_symbol_update(res.get("symbol", symbol))
            self._publish_progress_if_changed()
            return res

        def _wrapped_alert(symbol: str, alert_or_result: object):
            canonical = self.scanner._canonical_symbol(symbol)
            alert_data = (
                alert_or_result.to_dict()
                if hasattr(alert_or_result, "to_dict")
                else alert_or_result
            )
            alert_fields = (
                alert_data.get("latest_alert", alert_data)
                if isinstance(alert_data, dict)
                else {}
            )
            logger.info(
                "SERVER_LONGBridge_ALERT_ENTER | symbol=%s | alert_type=%s | last_price=%s | last_volume=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s",
                canonical,
                type(alert_or_result).__name__,
                alert_fields.get("last_price"),
                alert_fields.get("last_volume"),
                alert_fields.get("stop_loss"),
                alert_fields.get("entry_zone_low"),
                alert_fields.get("entry_zone_high"),
                alert_fields.get("target"),
            )
            self._orig_handle_alert(symbol, alert_or_result)
            current = self.scanner.results.get(canonical) or {}
            latest = current.get("latest_alert") or {}
            logger.info(
                "SERVER_LONGBridge_ALERT_STORED | symbol=%s | last_price=%s | last_volume=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s",
                canonical,
                latest.get("last_price"),
                latest.get("last_volume"),
                latest.get("stop_loss"),
                latest.get("entry_zone_low"),
                latest.get("entry_zone_high"),
                latest.get("target"),
            )
            self._publish_symbol_update(canonical, is_live_quote=True)

        self.scanner._evaluate_loaded_symbol = _wrapped_eval
        self.scanner._handle_live_alert = _wrapped_alert
        # Model alerts update entry/stop/target fields. Raw exchange quotes
        # have their own direct path and never wait for model recalculation.
        self.scanner.longbridge.on_alert = _wrapped_alert
        self.scanner.longbridge.on_quote = self._handle_live_quote
        self._start_emitter()

    def _handle_live_quote(self, symbol: str, quote: Dict[str, Any]) -> None:
        """Forward each Longbridge last-done tick to the browser without rebuilding a card."""
        canonical = self.scanner._canonical_symbol(symbol)
        price = quote.get("price")
        if price is None:
            return
        payload = {
            "type": "live_quote",
            "symbol": canonical,
            "price": float(price),
            "volume": quote.get("volume"),
            "timestamp": quote.get("timestamp"),
            "session": self.current_session(),
        }
        with self._lock:
            self._latest_live_quotes[canonical] = {
                "price": payload["price"],
                "volume": payload["volume"],
                "timestamp": payload["timestamp"],
                "session": payload["session"],
            }
        logger.info(
            "SERVER_LIVE_QUOTE_FORWARDED | symbol=%s | price=%.6f | timestamp=%s",
            canonical, float(price), quote.get("timestamp"),
        )
        self.ws_hub.broadcast(payload)

    def _latest_live_quote_messages(self, symbols) -> list[Dict[str, Any]]:
        """Build current quote events for the requested symbols without broadcasting."""
        with self._lock:
            quotes = [
                {
                    "type": "live_quote",
                    "symbol": symbol,
                    **dict(self._latest_live_quotes[symbol]),
                }
                for symbol in dict.fromkeys(symbols)
                if symbol in self._latest_live_quotes
            ]
        return quotes

    def _replay_latest_live_quotes(self, symbols) -> None:
        """Apply ticks buffered during scanning after the browser has its cards."""
        for message in self._latest_live_quote_messages(symbols):
            self.ws_hub.broadcast(message)
            logger.info(
                "SERVER_LIVE_QUOTE_REPLAYED_AFTER_SCAN | symbol=%s | price=%s | timestamp=%s",
                message.get("symbol"), message.get("price"), message.get("timestamp"),
            )

    def _start_emitter(self) -> None:
        if self._emitter_thread is not None and self._emitter_thread.is_alive():
            return
        self._emitter_stop.clear()
        self._emitter_thread = threading.Thread(target=self._emit_loop, daemon=True)
        self._emitter_thread.start()

    def _emit_loop(self) -> None:
        """Publish scan progress only; market cards are event-driven.

        Live card prices must only be published by the Longbridge quote callback.
        This background loop must never rebuild cards or emit cached price snapshots.
        """
        while not self._emitter_stop.is_set():
            try:
                self._publish_progress_if_changed()
                self._publish_session_if_changed()
            except Exception as exc:
                logger.error(
                    "خطأ في حلقة متابعة التقدم | الموقع: ScannerAppState._emit_loop | السبب: %s\\n%s",
                    exc,
                    traceback.format_exc(),
                )
            self._emitter_stop.wait(0.35)

    def _publish_progress_if_changed(self) -> None:
        with self._lock:
            prog = self.scanner.get_progress()
            prog["active"] = bool(self._scanning and prog.get("active", True))
            seq = int(prog.get("seq", 0))
            if seq != self._last_progress_seq:
                self._last_progress_seq = seq
                payload = {
                    "type": "progress",
                    "session": self.current_session(),
                    "scanning": self._scanning,
                    "progress": prog,
                }
            else:
                payload = None
        if payload is not None:
            self.ws_hub.broadcast(payload)

    def _publish_session_if_changed(self) -> None:
        """Broadcast market-session transitions even when scan progress is idle."""
        session = self.current_session()
        with self._lock:
            if session == self._last_session:
                return
            self._last_session = session
        self.ws_hub.broadcast({"type": "market_session", "session": session})

    def _decorate_card_with_ai(self, card: Dict[str, Any], symbol: str) -> Dict[str, Any]:
        """Attach the independent Gemini audit state for display in each card."""
        result = self.scanner.results.get(symbol) or {}
        audit = result.get("gemini_audit")
        if audit is None:
            audit = {
                "status": "PENDING" if gemini_is_configured() else "NOT_CONFIGURED",
                "summary": (
                    "بانتظار مراجعة Gemini بعد اكتمال الفحص."
                    if gemini_is_configured()
                    else "أضف GEMINI_API_KEY لتفعيل المراجعة."
                ),
            }
        card["gemini_audit"] = audit
        return card

    def _publish_symbol_update(self, symbol: str, is_live_quote: bool = False) -> None:
        # Defer card construction and publication until the initial scan is complete.
        # Building cards can calculate entry previews and is unnecessary during scanning.
        if self._scanning:
            if is_live_quote:
                logger.warning("SERVER_LIVE_CARD_UPDATE_SKIPPED_SCAN_ACTIVE | symbol=%s", symbol)
            return
        canonical = self.scanner._canonical_symbol(symbol)
        with self._lock:
            card = self.scanner.build_card_for_symbol(canonical, include_waiting=True)
            if card is not None:
                self._decorate_card_with_ai(card, canonical)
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

    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def current_session(self) -> str:
        return session_for_time(now_et())

    def status_payload(self) -> Dict[str, Any]:
        with self._lock:
            prog = self.scanner.get_progress()
            prog["active"] = bool(self._scanning and prog.get("active", True))
            try:
                cards = [] if self._scanning else [
                    self._decorate_card_with_ai(card, self.scanner._canonical_symbol(card.get("symbol", "")))
                    for card in self.scanner.to_ui_cards(include_waiting=True)
                ]
            except RuntimeError:
                cards = [] if self._scanning else [
                    json.loads(snapshot)
                    for snapshot in self._last_card_snapshots.values()
                ]
            return {
                "session": self.current_session(),
                "scanning": self._scanning,
                "progress": prog,
                "error": self._last_error,
                "cards": cards,
            }

    def _run_scan_worker(self) -> None:
        logger.info("SERVER_SCAN_WORKER_STARTED")
        # Keep the last complete dashboard state available for rollback if a
        # full scan fails after the scanner has cleared its previous results.
        scanner_snapshot = {
            "index_df": self.scanner.index_df,
            "market_status": dict(self.scanner.market_status),
            "results": dict(self.scanner.results),
            "stock_data": dict(self.scanner._stock_data),
            "live_monitors": dict(self.scanner.live_monitors),
            "breadth_pct": self.scanner.breadth_pct,
            "breadth_status": dict(self.scanner.breadth_status),
            "card_order": list(self.scanner._card_order),
            "saved_cards": dict(self.scanner._saved_cards),
            "dismissed_symbols": set(self.scanner._dismissed_symbols),
        }
        try:
            self.scanner.scan_all(stop_callback=self.is_stop_requested)
            logger.info("SERVER_SCAN_WORKER_SCAN_RETURNED | results=%d | cards=%d | monitors=%d", len(self.scanner.results), len(self.scanner.to_ui_cards(include_waiting=True)), len(self.scanner.live_monitors))
            active_syms = set(self.scanner.results.copy()) | set(self.scanner._saved_cards.copy())
            for sym in list(active_syms):
                self._publish_symbol_update(sym)
        except Exception as exc:
            logger.error(
                "فشل أثناء تنفيذ الفحص في الخلفية | الموقع: ScannerAppState._run_scan_worker | السبب: %s\n%s",
                exc,
                traceback.format_exc(),
            )
            try:
                # Remove any subscriptions created by the failed scan before
                # restoring the last known-good monitor set.
                subscribed = list(self.scanner.longbridge._subscribed_symbols)
                if subscribed:
                    self.scanner.longbridge.unsubscribe_many(subscribed)
                for symbol in list(self.scanner.live_monitors):
                    self.scanner.longbridge.unregister_monitor(symbol)

                self.scanner.index_df = scanner_snapshot["index_df"]
                self.scanner.market_status = scanner_snapshot["market_status"]
                self.scanner.results = scanner_snapshot["results"]
                self.scanner._stock_data = scanner_snapshot["stock_data"]
                self.scanner.live_monitors = scanner_snapshot["live_monitors"]
                self.scanner.breadth_pct = scanner_snapshot["breadth_pct"]
                self.scanner.breadth_status = scanner_snapshot["breadth_status"]
                self.scanner._card_order = scanner_snapshot["card_order"]
                self.scanner._saved_cards = scanner_snapshot["saved_cards"]
                self.scanner._dismissed_symbols = scanner_snapshot["dismissed_symbols"]

                for symbol, monitor in self.scanner.live_monitors.items():
                    self.scanner.longbridge.register_monitor(symbol, monitor)
                if self.scanner.live_monitors:
                    try:
                        self.scanner.longbridge.subscribe_many(
                            list(self.scanner.live_monitors)
                        )
                    except Exception:
                        logger.exception(
                            "SERVER_SCAN_ROLLBACK_SUBSCRIBE_FAILED | symbols=%s",
                            ",".join(self.scanner.live_monitors),
                        )
                logger.warning(
                    "SERVER_SCAN_STATE_RESTORED_AFTER_FAILURE | cards=%d | monitors=%d",
                    len(self.scanner.get_watchlist_symbols()),
                    len(self.scanner.live_monitors),
                )
            except Exception:
                logger.exception("SERVER_SCAN_STATE_ROLLBACK_FAILED")
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._scanning = False
                current = dict(self.scanner.get_progress())
                logger.info("SERVER_SCAN_WORKER_FINISHING | phase=%s | results=%d | eligible=%d | monitors=%d | error=%s", current.get("phase"), len(self.scanner.results), len(self.scanner.get_watchlist_symbols()), len(self.scanner.live_monitors), self._last_error)
                failed = self._last_error is not None
                stopped = self._stop_event.is_set() and not failed
                phase = (
                    "error" if failed
                    else "stopped" if stopped
                    else current.get("phase", "completed")
                )
                message = (
                    f"فشل الفحص: {self._last_error}" if failed
                    else "تم إيقاف الفحص" if stopped
                    else current.get("message", "اكتمل الفحص")
                )
                self.scanner._set_progress(
                    active=False,
                    phase=phase,
                    message=message,
                    current_symbol=current.get("current_symbol"),
                    scanned_count=current.get("scanned_count", 0),
                    total_count=current.get("total_count", 0),
                    percent_override=current.get("percent", 0),
                )
            self._publish_progress_if_changed()
            try:
                final_cards = [
                    self._decorate_card_with_ai(card, self.scanner._canonical_symbol(card.get("symbol", "")))
                    for card in self.scanner.to_ui_cards(include_waiting=True)
                ]
            except RuntimeError:
                with self._lock:
                    snapshots = list(self._last_card_snapshots.values())
                final_cards = [json.loads(snapshot) for snapshot in snapshots]
            self.ws_hub.broadcast({
                "type": "scan_stopped" if stopped else "scan_finished",
                "session": self.current_session(),
                "scanning": False,
                "progress": self.scanner.get_progress(),
                "cards": final_cards,
            })
            # The browser intentionally ignores live_quote messages for symbols
            # whose cards do not exist yet. Replay the newest tick only after
            # scan_finished has installed the final card list.
            self._replay_latest_live_quotes(
                card.get("symbol") for card in final_cards if card.get("symbol")
            )
            if not stopped and not failed:
                self._start_post_scan_services()

    def _start_post_scan_services(self) -> None:
        """Run optional AI audits and Telegram alerts outside the scan worker."""
        if not (gemini_is_configured() or telegram_is_configured()):
            return
        worker = self._post_scan_thread
        if worker is not None and worker.is_alive():
            logger.warning("تأجيل خدمات ما بعد الفحص: مراجعة الدورة السابقة لا تزال تعمل")
            return
        self._post_scan_thread = threading.Thread(
            target=self._run_post_scan_services,
            name="post-scan-ai-telegram",
            daemon=True,
        )
        self._post_scan_thread.start()

    def _run_post_scan_services(self) -> None:
        """Audit eligible candidates and notify Telegram without blocking scans."""
        try:
            symbols = list(self.scanner.get_watchlist_symbols())
            logger.info(
                "بدء خدمات ما بعد الفحص | Gemini=%s | Telegram=%s | الأسهم المؤهلة=%d",
                gemini_is_configured(),
                telegram_is_configured(),
                len(symbols),
            )
            for symbol in symbols:
                with self._lock:
                    source_result = self.scanner.results.get(symbol)
                    source_frame = self.scanner._stock_data.get(symbol)
                    if source_result is None:
                        continue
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
                    current_result = self.scanner.results.get(symbol)
                    if current_result is not None:
                        current_result["gemini_audit"] = audit

                if telegram_is_configured():
                    send_candidate_notification(symbol, result_snapshot, audit)

                self._publish_symbol_update(symbol)
            logger.info("انتهت خدمات ما بعد الفحص | عدد الأسهم التي تمت مراجعتها=%d", len(symbols))
        except Exception as exc:
            logger.exception("تعذر إكمال خدمات ما بعد الفحص: %s", exc)

    def start_scan_async(self) -> Dict[str, Any]:
        with self._lock:
            worker_alive = self._worker is not None and self._worker.is_alive()
            already_running = self._scanning or worker_alive
            if not already_running:
                self._stop_event.clear()
                self._last_error = None
                self._last_card_snapshots.clear()
                self._emitted_symbols.clear()
                self._latest_live_quotes.clear()
                self._scanning = True
                self._worker = threading.Thread(target=self._run_scan_worker, daemon=True)
                self._worker.start()
        if already_running:
            return self.status_payload()
        logger.info("تم بدء الفحص بناءً على طلب المستخدم | الموقع: ScannerAppState.start_scan_async | الجلسة: %s", self.current_session())
        snapshot = self.status_payload()
        self.ws_hub.broadcast({
            "type": "scan_started",
            "session": snapshot.get("session", self.current_session()),
            "scanning": True,
            "progress": snapshot.get("progress", {}),
            "cards": snapshot.get("cards", []),
        })
        return snapshot

    def run_scan(self) -> Dict[str, Any]:
        self.start_scan_async()
        while True:
            with self._lock:
                active = self._scanning
                worker = self._worker
            if not active:
                break
            if worker is not None:
                worker.join(timeout=0.5)
        return self.status_payload()

    def stop_scan(self) -> Dict[str, Any]:
        logger.info("تم طلب إيقاف الفحص من المستخدم | الموقع: ScannerAppState.stop_scan")
        with self._lock:
            if self._scanning:
                self._stop_event.set()
                current = dict(self.scanner.get_progress())
                self.scanner._set_progress(
                    active=True,
                    phase="stopping",
                    message="جارٍ إيقاف الفحص وإلغاء طلبات التنزيل غير المكتملة...",
                    current_symbol=current.get("current_symbol"),
                    scanned_count=current.get("scanned_count", 0),
                    total_count=current.get("total_count", 0),
                    percent_override=current.get("percent", 0),
                )
            else:
                self._stop_event.clear()
        self._publish_progress_if_changed()
        return self.status_payload()

    def close(self) -> None:
        self._stop_event.set()
        self._emitter_stop.set()
        with self._lock:
            self._scanning = False
            worker = self._worker
            emitter = self._emitter_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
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

    snap_data = state.status_payload()
    init_msg = {
        "type": "snapshot",
        "session": snap_data.get("session", state.current_session()),
        "scanning": snap_data.get("scanning", False),
        "progress": snap_data.get("progress", {}),
        "cards": snap_data.get("cards", []),
    }
    try:
        initial_frames = [
            WebSocketHub._encode_text_frame(
                json.dumps(init_msg, ensure_ascii=False, default=str)
            )
        ]
        # A browser reload loses its in-memory quote cache. Queue the latest
        # server-held exchange ticks immediately after its snapshot so prices
        # are restored on reconnect without waiting for another market tick.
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
            mask = _recv_exact(conn, 4) if masked else b""
            if mask is None:
                break
            remaining = length
            while remaining > 0:
                chunk = conn.recv(min(remaining, 4096))
                if not chunk:
                    remaining = -1
                    break
                remaining -= len(chunk)
            if remaining < 0 or opcode == 0x8:
                break
            if opcode == 0x9:
                state.ws_hub.send_frame(conn, struct.pack("!BB", 0x8A, 0))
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
            path = self.path.split("?", 1)[0]
            if path == "/api/analyze":
                try:
                    content_len = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"
                    payload = json.loads(body or "{}")
                    symbol = str(payload.get("symbol") or "").strip()
                    if not symbol:
                        self._send_json({"error": "أدخل رمز السهم أولاً."}, status=400)
                        return
                    if len(symbol) > 24 or any(ch.isspace() for ch in symbol):
                        self._send_json({"error": "رمز السهم غير صالح."}, status=400)
                        return
                    if state._scanning:
                        self._send_json({"error": "الفحص الآلي ما زال يعمل؛ أعد المحاولة بعد انتهائه."}, status=409)
                        return
                    canonical = state.scanner._canonical_symbol(symbol)
                    result = state.scanner.scan_symbol(canonical)

                    # A manually searched, qualified symbol must immediately
                    # enter the same Longbridge monitoring path as other
                    # eligible candidates. WAITING symbols are monitored too,
                    # so VCP/Pullback can be detected from subsequent quotes.
                    if result.get("stage") in {"WAITING", "READY_FOR_LIVE_MONITORING"}:
                        try:
                            state.scanner.start_live_monitoring(canonical, subscribe=True)
                        except Exception as monitor_exc:
                            result["live_monitor_error"] = str(monitor_exc)
                            logger.exception(
                                "تعذر بدء مراقبة Longbridge بعد البحث اليدوي | الرمز: %s",
                                canonical,
                            )

                    card = state.scanner.build_card_for_symbol(canonical, include_waiting=True)
                    message = None
                    if card is None:
                        message = result.get("reason") or (
                            "لم يستوفِ الرمز شروط الظهور في بطاقة التحليل."
                            if result.get("stage") == "TREND_TEMPLATE_FAILED"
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
                    data = state.start_scan_async()
                    self._send_json(data, status=202 if data.get("scanning") else 200)
                except Exception as exc:
                    logger.error(
                        "خطأ في معالجة طلب POST /api/scan | الموقع: MinerviniRequestHandler.do_POST | السبب: %s\n%s",
                        exc,
                        traceback.format_exc(),
                    )
                    self._send_json(
                        {"error": str(exc), "session": state.current_session(), "cards": []},
                        status=500,
                    )
                return
            if path == "/api/scan/stop":
                self._send_json(state.stop_scan(), status=200)
                return
            if path == "/api/cards/delete":
                try:
                    content_len = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"
                    payload = json.loads(body or "{}")
                    symbol = str(payload.get("symbol") or "").strip()
                    if symbol:
                        canonical = state.scanner._canonical_symbol(symbol)
                        with state._lock:
                            state.scanner.dismiss_card(canonical)
                            state._emitted_symbols.discard(canonical)
                            state._last_card_snapshots.pop(canonical, None)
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

        def log_message(self, format: str, *args) -> None:
            return

    return MinerviniRequestHandler


def run_server(host: str = "0.0.0.0", port: int | None = None) -> None:
    if port is None:
        port = int(os.environ.get("PORT", "8000"))
    state = ScannerAppState()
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
