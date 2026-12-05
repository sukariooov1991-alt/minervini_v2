"""Main Minervini scanner integrating historical analysis and live quotes."""

from __future__ import annotations

import logging
import math
import traceback
from typing import Any, Dict, Optional

logger = logging.getLogger("minervini_v2.scanner")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

import pandas as pd

from minervini_v2.analysis import (
    evaluate_stock,
    create_live_monitor,
    calculate_market_breadth,
    calculate_entry_alert,
)
from minervini_v2.data import (
    sync_symbol,
    sync_many,
    LongbridgeLiveProvider,
    SP500_SYMBOLS,
)
from minervini_v2.data.market_time import session_for_time, next_trading_day


def _build_entry_kwargs(result: Dict[str, Any]) -> Dict[str, Any]:
    setup_path = result.get("setup_path")
    if setup_path == "VCP_PATH":
        vcp_result = result.get("vcp") or {}
        vcp_pivot = (vcp_result.get("pivot") or {}).get("price")
        if vcp_pivot is not None:
            return {
                "pivot_price": vcp_pivot,
                "pivot_source_override": "vcp_pivot",
            }
    elif setup_path == "PULLBACK_PATH":
        pullback_result = result.get("pullback") or {}
        pb_high = pullback_result.get("pullback_high")
        if pb_high is not None:
            return {
                "pivot_price": pb_high,
                "pivot_source_override": "pullback_high",
            }
    return {}


class _WaitingCandidateMonitor:
    """Re-evaluate a Trend Template candidate on each Longbridge quote push."""

    def __init__(self, scanner: "MinerviniScanner", symbol: str, historical_df: pd.DataFrame):
        self.scanner = scanner
        self.symbol = LongbridgeLiveProvider.canonical_symbol(symbol)
        self.historical_df = historical_df.copy().sort_index()
        self.base_df = self.historical_df.copy()
        initial_result = scanner.results.get(self.symbol) or {}
        self.trend_template = dict(initial_result.get("trend_template") or {})
        self.stage1 = dict(initial_result.get("stage1") or {})
        if not self.trend_template.get("passed") or not self.stage1.get("passed"):
            raise ValueError(
                f"{self.symbol} must pass the prior Stage 1 base and Stage 2 Trend Template before live monitoring"
            )
        self.current_session_date = None
        self.current_df = self.base_df

    @staticmethod
    def _session_date(timestamp) -> pd.Timestamp:
        if isinstance(timestamp, (int, float)):
            stamp = pd.to_datetime(timestamp, unit="s", utc=True)
        else:
            stamp = pd.Timestamp(timestamp)
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize("UTC")
        local_stamp = stamp.tz_convert("America/New_York")
        session_date = local_stamp.date()
        session = session_for_time(local_stamp.to_pydatetime())
        if session in {"OVERNIGHT", "MAINTENANCE"} and local_stamp.hour >= 20:
            session_date = next_trading_day(session_date)
        return pd.Timestamp(session_date)

    def update_live(
        self,
        timestamp,
        price: float,
        high: float,
        low: float,
        volume: float,
        open_price: Optional[float] = None,
        **kwargs,
    ):
        values = [price, high, low, volume]
        if open_price is not None:
            values.append(open_price)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Live candidate quote contains invalid numeric values")
        if min(float(price), float(high), float(low)) <= 0 or float(volume) < 0:
            raise ValueError("Live candidate quote contains out-of-range values")
        if open_price is not None and float(open_price) <= 0:
            raise ValueError("Live candidate open price must be positive")
        if float(high) < float(low):
            raise ValueError("Live candidate high cannot be lower than low")

        session_date = self._session_date(timestamp)
        if self.current_session_date is not None and session_date != self.current_session_date:
            self.base_df = self.current_df.copy()
            self.historical_df = self.base_df.copy()

        self.current_session_date = session_date
        open_value = float(open_price) if open_price is not None else float(price)
        high_value = max(float(high), float(price), open_value)
        low_value = min(float(low), float(price), open_value)
        live_row = pd.DataFrame(
            {
                "open": [open_value],
                "high": [high_value],
                "low": [low_value],
                "close": [float(price)],
                "volume": [float(volume)],
            },
            index=pd.DatetimeIndex([session_date], name="date"),
        )
        combined = pd.concat([self.base_df, live_row])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        self.current_df = combined

        logger.info("LIVE_MONITOR_REEVALUATION_START | symbol=%s | price=%.6f | high=%.6f | low=%.6f | volume=%.0f | quote_time=%s | bars=%d", self.symbol, float(price), float(high), float(low), float(volume), timestamp, len(combined))
        result = evaluate_stock(
            symbol=self.symbol,
            stock_df=combined,
            index_df=self.scanner.index_df,
            breadth_pct=self.scanner.breadth_pct,
            trend_template_override=self.trend_template,
            stage1_override=self.stage1,
        )
        result["market_filter"] = dict(self.scanner.market_status)
        self.scanner.results[self.symbol] = result
        self.scanner._stock_data[self.symbol] = combined
        logger.info("LIVE_MONITOR_REEVALUATION_RESULT | symbol=%s | price=%.6f | stage=%s | setup_path=%s | vcp_state=%s | pullback_active=%s | reason=%s", self.symbol, float(price), result.get("stage"), result.get("setup_path"), (result.get("vcp") or {}).get("pattern_state"), (result.get("pullback") or {}).get("pullback_active"), result.get("reason"))

        if result.get("stage") == "READY_FOR_LIVE_MONITORING":
            entry_kwargs = _build_entry_kwargs(result)
            entry_monitor = create_live_monitor(
                symbol=self.symbol,
                historical_df=self.historical_df,
                **entry_kwargs,
            )
            result["live_monitor_created"] = True
            self.scanner.live_monitors[self.symbol] = entry_monitor
            self.scanner.longbridge.register_monitor(self.symbol, entry_monitor)
            alert = entry_monitor.update_live(
                timestamp=timestamp,
                price=price,
                high=high_value,
                low=low_value,
                volume=volume,
                open_price=open_value,
            )
            result["latest_alert"] = alert.to_dict() if hasattr(alert, "to_dict") else alert
            logger.info("LIVE_ENTRY_MODEL_RECALCULATED | symbol=%s | last_price=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s", self.symbol, (result.get("latest_alert") or {}).get("last_price"), (result.get("latest_alert") or {}).get("stop_loss"), (result.get("latest_alert") or {}).get("entry_zone_low"), (result.get("latest_alert") or {}).get("entry_zone_high"), (result.get("latest_alert") or {}).get("target"))
            return result

        if result.get("stage") == "WAITING":
            # WAITING candidates also receive quote pushes. Keep their live
            # quote and recalculated entry model on the card instead of
            # leaving the historical close/volume frozen until setup confirmation.
            alert = calculate_entry_alert(
                df=combined,
                symbol=self.symbol,
                **_build_entry_kwargs(result),
            )
            result["latest_alert"] = alert.to_dict()
            result["live_monitor_created"] = True
            logger.info("LIVE_WAITING_ENTRY_MODEL_RECALCULATED | symbol=%s | last_price=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s", self.symbol, result["latest_alert"].get("last_price"), result["latest_alert"].get("stop_loss"), result["latest_alert"].get("entry_zone_low"), result["latest_alert"].get("entry_zone_high"), result["latest_alert"].get("target"))
            return result

        if result.get("stage") not in {"WAITING", "READY_FOR_LIVE_MONITORING"}:
            self.scanner.live_monitors.pop(self.symbol, None)
            result["live_monitor_created"] = False
            self.scanner.longbridge.unregister_monitor(self.symbol)
            self.scanner.longbridge.unsubscribe(self.symbol)

        return result


class MinerviniScanner:
    def __init__(self, index_symbol: str = "^GSPC", breadth_pct: Optional[float] = None):
        self.index_symbol = index_symbol
        self.breadth_pct = breadth_pct
        self._explicit_breadth_pct = breadth_pct is not None
        self._explicit_breadth_value = breadth_pct
        self.breadth_status: Dict[str, Any] = {
            "available": breadth_pct is not None,
            "reason": None if breadth_pct is not None else "breadth has not been calculated",
        }
        self.index_df: Optional[pd.DataFrame] = None
        self.market_status: Dict[str, Any] = {
            "market_favorable": False,
            "regime": "UNKNOWN",
            "reasons": ["market data has not been loaded"],
        }
        self.results: Dict[str, Dict[str, Any]] = {}
        self.live_monitors: Dict[str, object] = {}
        self._stock_data: Dict[str, pd.DataFrame] = {}
        self._card_order: list[str] = []
        self._saved_cards: Dict[str, Dict[str, Any]] = {}
        self._dismissed_symbols: set[str] = set()
        self._progress_seq: int = 0
        self.progress: Dict[str, Any] = {
            "active": False,
            "phase": "idle",
            "message": "جاهز للفحص",
            "current_symbol": None,
            "scanned_count": 0,
            "total_count": len(SP500_SYMBOLS),
            "percent": 0,
            "seq": 0,
        }
        self.longbridge = LongbridgeLiveProvider(on_alert=self._handle_live_alert)

    def get_progress(self) -> Dict[str, Any]:
        return dict(self.progress)

    def _set_progress(
        self,
        *,
        active: bool,
        phase: str,
        message: str,
        current_symbol: Optional[str],
        scanned_count: int,
        total_count: int,
        percent_override: Optional[int] = None,
    ) -> None:
        safe_total = max(int(total_count), 1)
        safe_scanned = max(0, min(int(scanned_count), int(total_count)))
        pct = (
            max(0, min(100, int(percent_override)))
            if percent_override is not None
            else (int(round((safe_scanned / safe_total) * 100)) if total_count > 0 else 0)
        )
        if percent_override is None and active and pct == 0 and scanned_count == 0 and phase != "idle":
            pct = 2
        self._progress_seq += 1
        self.progress = {
            "active": bool(active),
            "phase": phase,
            "message": message,
            "current_symbol": current_symbol,
            "scanned_count": safe_scanned,
            "total_count": int(total_count),
            "percent": pct,
            "seq": self._progress_seq,
        }

    @staticmethod
    def _canonical_symbol(symbol: str) -> str:
        return LongbridgeLiveProvider.canonical_symbol(symbol)

    def _handle_live_alert(self, symbol: str, alert_or_result: object) -> None:
        canonical = self._canonical_symbol(symbol)
        result = self.results.get(canonical)
        if result is None:
            logger.warning("LIVE_ALERT_DROPPED_NO_SCAN_RESULT | symbol=%s | alert_type=%s", canonical, type(alert_or_result).__name__)
            return
        logger.info("LIVE_ALERT_RECEIVED_BY_SCANNER | symbol=%s | alert_type=%s", canonical, type(alert_or_result).__name__)
        if hasattr(alert_or_result, "to_dict"):
            result["latest_alert"] = alert_or_result.to_dict()
        elif isinstance(alert_or_result, dict) and "latest_alert" in alert_or_result:
            result["latest_alert"] = alert_or_result["latest_alert"]
        monitor = self.live_monitors.get(canonical)
        if monitor is not None and hasattr(monitor, "current_df"):
            self._stock_data[canonical] = monitor.current_df
        logger.info("LIVE_ALERT_STORED_BY_SCANNER | symbol=%s | last_price=%s | last_volume=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s | monitor_type=%s", canonical, (result.get("latest_alert") or {}).get("last_price"), (result.get("latest_alert") or {}).get("last_volume"), (result.get("latest_alert") or {}).get("stop_loss"), (result.get("latest_alert") or {}).get("entry_zone_low"), (result.get("latest_alert") or {}).get("entry_zone_high"), (result.get("latest_alert") or {}).get("target"), type(monitor).__name__ if monitor is not None else None)

    def load_market_data(self) -> pd.DataFrame:
        self.index_df = sync_symbol(self.index_symbol)
        self.refresh_market_filter()
        return self.index_df

    def refresh_market_filter(self) -> Dict[str, Any]:
        from minervini_v2.analysis.market_filter import check_market_regime

        if self.index_df is None:
            self.market_status = {
                "market_favorable": False,
                "regime": "UNKNOWN",
                "reasons": ["market index data is unavailable"],
            }
        else:
            self.market_status = check_market_regime(
                self.index_df,
                breadth_pct=self.breadth_pct,
            )
            self.market_status["breadth"] = dict(self.breadth_status)

        for result in self.results.values():
            result["market_filter"] = dict(self.market_status)
        return dict(self.market_status)

    def _record_card_order_if_eligible(self, canonical: str, result: Dict[str, Any]) -> None:
        stage = result.get("stage")
        if stage in {"WAITING", "READY_FOR_LIVE_MONITORING"}:
            self._dismissed_symbols.discard(canonical)
            if canonical not in self._card_order:
                self._card_order.append(canonical)

    def dismiss_card(self, symbol: str) -> None:
        canonical = self._canonical_symbol(symbol)
        self._dismissed_symbols.add(canonical)
        self._saved_cards.pop(canonical, None)
        if canonical in self._card_order:
            self._card_order.remove(canonical)

    def _evaluate_loaded_symbol(self, symbol: str, stock_df: pd.DataFrame) -> Dict[str, Any]:
        canonical = self._canonical_symbol(symbol)
        self._stock_data[canonical] = stock_df
        started_at = __import__("time").perf_counter()
        logger.info("SCAN_SYMBOL_ANALYSIS_START | symbol=%s | bars=%d | first_bar=%s | last_bar=%s", canonical, len(stock_df), stock_df.index.min() if not stock_df.empty else None, stock_df.index.max() if not stock_df.empty else None)
        try:
            result = evaluate_stock(
                symbol=canonical,
                stock_df=stock_df,
                index_df=self.index_df,
                breadth_pct=self.breadth_pct,
            )
        except Exception as exc:
            logger.error(
                "خطأ في تحليل السهم | الموقع: MinerviniScanner._evaluate_loaded_symbol | الرمز: %s | السبب: %s\n%s",
                canonical,
                exc,
                traceback.format_exc(),
            )
            result = {
                "symbol": canonical,
                "stage": "ANALYSIS_ERROR",
                "setup_path": None,
                "trend_template": None,
                "vcp": None,
                "pullback": None,
                "market_filter": dict(self.market_status),
                "live_monitor_created": False,
                "reason": str(exc),
            }
        result["market_filter"] = dict(self.market_status)
        self.results[canonical] = result
        self._record_card_order_if_eligible(canonical, result)
        trend = result.get("trend_template") or {}
        vcp = result.get("vcp") or {}
        pullback = result.get("pullback") or {}
        logger.info(
            "SCAN_SYMBOL_ANALYSIS_RESULT | symbol=%s | stage=%s | setup_path=%s | trend_passed=%s | trend_score=%s | vcp_state=%s | vcp_passed=%s | pullback_active=%s | reason=%s | price=%s | bars=%d | elapsed_seconds=%.3f",
            canonical, result.get("stage"), result.get("setup_path"), trend.get("passed"), trend.get("score", trend.get("score_text")),
            vcp.get("pattern_state"), vcp.get("passed"), pullback.get("pullback_active"), result.get("reason"),
            trend.get("price"), len(stock_df), __import__("time").perf_counter() - started_at,
        )
        logger.info("SCAN_SYMBOL_ANALYSIS_DETAILS | symbol=%s | trend_template=%s | vcp=%s | pullback=%s | market_filter=%s", canonical, repr(trend)[:1800], repr(vcp)[:1800], repr(pullback)[:1800], repr(result.get("market_filter"))[:800])
        return result

    def scan_symbol(self, symbol: str) -> Dict[str, Any]:
        canonical = self._canonical_symbol(symbol)
        try:
            stock_df = sync_symbol(canonical)
        except Exception as exc:
            logger.error(
                "خطأ في جلب بيانات السهم | الموقع: MinerviniScanner.scan_symbol | الرمز: %s | السبب: %s\n%s",
                canonical,
                exc,
                traceback.format_exc(),
            )
            result = {
                "symbol": canonical,
                "stage": "DATA_ERROR",
                "setup_path": None,
                "trend_template": None,
                "vcp": None,
                "pullback": None,
                "market_filter": dict(self.market_status),
                "live_monitor_created": False,
                "reason": str(exc),
            }
            self.results[canonical] = result
            return result
        if self.index_df is None:
            try:
                self.load_market_data()
            except Exception as exc:
                logger.error(
                    "خطأ في تحميل بيانات المؤشر أثناء فحص السهم | الموقع: MinerviniScanner.scan_symbol -> load_market_data | الرمز: %s | المؤشر: %s | السبب: %s\n%s",
                    canonical,
                    self.index_symbol,
                    exc,
                    traceback.format_exc(),
                )
                result = {
                    "symbol": canonical,
                    "stage": "MARKET_DATA_ERROR",
                    "setup_path": None,
                    "trend_template": None,
                    "vcp": None,
                    "pullback": None,
                    "market_filter": None,
                    "live_monitor_created": False,
                    "reason": str(exc),
                }
                self.results[canonical] = result
                return result
        if self._explicit_breadth_pct:
            self.breadth_pct = self._explicit_breadth_value
            self.breadth_status = {"available": True, "reason": None}
            self.refresh_market_filter()
        elif not self.breadth_status.get("available"):
            self.breadth_status = {"available": False, "reason": "full-universe scan required"}
            self.breadth_pct = None
            self.refresh_market_filter()
        return self._evaluate_loaded_symbol(canonical, stock_df)

    def create_live_monitor(self, symbol: str, historical_df: Optional[pd.DataFrame] = None) -> object:
        canonical = self._canonical_symbol(symbol)
        result = self.results.get(canonical)
        if result is None or result.get("stage") != "READY_FOR_LIVE_MONITORING":
            raise ValueError(f"{canonical} is not ready for live monitoring")
        stock_df = historical_df if historical_df is not None else self._stock_data.get(canonical)
        if stock_df is None:
            stock_df = sync_symbol(canonical)
            self._stock_data[canonical] = stock_df
        entry_kwargs = _build_entry_kwargs(result)
        monitor = create_live_monitor(
            symbol=canonical,
            historical_df=stock_df,
            **entry_kwargs,
        )
        self.live_monitors[canonical] = monitor
        result["live_monitor_created"] = True
        return monitor

    def start_live_monitoring(self, symbol: str, subscribe: bool = True) -> None:
        canonical = self._canonical_symbol(symbol)
        result = self.results.get(canonical)
        if result is None:
            raise ValueError(f"{canonical} has not been scanned")

        monitor = self.live_monitors.get(canonical)
        if monitor is None:
            if result.get("stage") == "WAITING":
                stock_df = self._stock_data.get(canonical)
                if stock_df is None:
                    stock_df = sync_symbol(canonical)
                    self._stock_data[canonical] = stock_df
                monitor = _WaitingCandidateMonitor(self, canonical, stock_df)
                self.live_monitors[canonical] = monitor
            elif result.get("stage") == "READY_FOR_LIVE_MONITORING":
                monitor = self.create_live_monitor(canonical)
            else:
                raise ValueError(f"{canonical} is not eligible for live monitoring")

        self.longbridge.register_monitor(canonical, monitor)
        result["live_monitor_created"] = True
        if subscribe:
            self.longbridge.subscribe(canonical)

    def start_watchlist_monitoring(self, stop_callback=None) -> Dict[str, str]:
        errors: Dict[str, str] = {}
        prepared: list[str] = []
        watchlist_symbols = self.get_watchlist_symbols()
        logger.info("LONGBRIDGE_MONITOR_SETUP_START | eligible_symbols=%d | symbols=%s", len(watchlist_symbols), ",".join(watchlist_symbols))
        for symbol in watchlist_symbols:
            if stop_callback is not None and stop_callback():
                break
            try:
                logger.info("LONGBRIDGE_MONITOR_REGISTER_START | symbol=%s", symbol)
                self.start_live_monitoring(symbol, subscribe=False)
                prepared.append(symbol)
                logger.info("LONGBRIDGE_MONITOR_REGISTERED | symbol=%s | monitor_type=%s", symbol, type(self.live_monitors.get(symbol)).__name__)
            except Exception as exc:
                logger.warning(
                    "فشل تجهيز المراقبة اللحظية لرمز القائمة | الموقع: MinerviniScanner.start_watchlist_monitoring | الرمز: %s | السبب: %s",
                    symbol,
                    exc,
                )
                errors[symbol] = str(exc)
                self.results[symbol]["live_monitor_error"] = str(exc)

        if prepared and stop_callback is not None and stop_callback():
            for symbol in prepared:
                self.longbridge.unregister_monitor(symbol)
                self.live_monitors.pop(symbol, None)
                self.results[symbol]["live_monitor_created"] = False
        elif prepared:
            try:
                logger.info("LONGBRIDGE_MONITOR_SUBSCRIBE_BATCH_START | count=%d | symbols=%s", len(prepared), ",".join(prepared))
                subscribed_symbols = set(self.longbridge.subscribe_many(prepared) or [])
                logger.info("LONGBRIDGE_MONITOR_SUBSCRIBE_BATCH_RETURNED | requested=%d | subscribed=%d", len(prepared), len(subscribed_symbols))
                for symbol in prepared:
                    if symbol in subscribed_symbols:
                        continue
                    self.longbridge.unregister_monitor(symbol)
                    self.live_monitors.pop(symbol, None)
                    self.results[symbol]["live_monitor_created"] = False
                    self.results[symbol]["live_monitor_error"] = (
                        "Longbridge account subscription limit reached (500)."
                    )
                    errors[symbol] = self.results[symbol]["live_monitor_error"]
                if stop_callback is not None and stop_callback():
                    for symbol in prepared:
                        self.longbridge.unregister_monitor(symbol)
                        self.results[symbol]["live_monitor_created"] = False
                    self.longbridge.unsubscribe_many(prepared)
                    for symbol in prepared:
                        self.live_monitors.pop(symbol, None)
            except Exception as exc:
                logger.warning(
                    "فشل الاشتراك الجماعي في أسعار Longbridge | الموقع: MinerviniScanner.start_watchlist_monitoring | الرموز: %s | السبب: %s",
                    ",".join(prepared),
                    exc,
                )
                self.longbridge.unsubscribe_many(prepared)
                for symbol in prepared:
                    self.longbridge.unregister_monitor(symbol)
                    self.live_monitors.pop(symbol, None)
                    self.results[symbol]["live_monitor_created"] = False
                    self.results[symbol]["live_monitor_error"] = str(exc)
                    errors[symbol] = str(exc)
        logger.info("LONGBRIDGE_MONITOR_SETUP_FINISHED | prepared=%d | errors=%d | error_symbols=%s", len(prepared), len(errors), ",".join(errors))
        return errors

    def scan_all(self, max_workers: int = 4, stop_callback=None) -> Dict[str, Dict[str, Any]]:
        total = len(SP500_SYMBOLS)
        previous_state = {
            "index_df": self.index_df,
            "market_status": dict(self.market_status),
            "results": dict(self.results),
            "stock_data": dict(self._stock_data),
            "live_monitors": dict(self.live_monitors),
            "breadth_pct": self.breadth_pct,
            "breadth_status": dict(self.breadth_status),
            "card_order": list(self._card_order),
            "saved_cards": dict(self._saved_cards),
            "dismissed_symbols": set(self._dismissed_symbols),
        }

        def _restore_previous_state_after_stop() -> None:
            had_previous_watchlist = bool(
                previous_state["results"]
                or previous_state["live_monitors"]
                or previous_state["saved_cards"]
            )
            if not had_previous_watchlist:
                # On the first-ever scan, retain any candidates already
                # analyzed before Stop and keep their live monitoring active.
                if self.get_watchlist_symbols():
                    self.start_watchlist_monitoring()
                return

            self.index_df = previous_state["index_df"]
            self.market_status = previous_state["market_status"]
            self.results = previous_state["results"]
            self._stock_data = previous_state["stock_data"]
            self.live_monitors = previous_state["live_monitors"]
            self.breadth_pct = previous_state["breadth_pct"]
            self.breadth_status = previous_state["breadth_status"]
            self._card_order = previous_state["card_order"]
            self._saved_cards = previous_state["saved_cards"]
            self._dismissed_symbols = previous_state["dismissed_symbols"]

            for symbol, monitor in self.live_monitors.items():
                self.longbridge.register_monitor(symbol, monitor)
            if self.live_monitors:
                try:
                    self.longbridge.subscribe_many(list(self.live_monitors))
                except Exception as exc:
                    logger.warning(
                        "تعذر استئناف مراقبة القائمة السابقة بعد إيقاف الفحص | الموقع: MinerviniScanner.scan_all | السبب: %s",
                        exc,
                    )

        logger.info("SCAN_RUN_STARTED | index=%s | total_symbols=%d | max_workers=%d | historical_source=Yahoo_Finance | live_source=Longbridge", self.index_symbol, total, max_workers)
        self._set_progress(
            active=True,
            phase="market",
            message="جاري تحميل بيانات المؤشر العام...",
            current_symbol=self.index_symbol,
            scanned_count=0,
            total_count=total,
        )
        if stop_callback is not None and stop_callback():
            self._set_progress(
                active=False,
                phase="stopped",
                message="تم إيقاف الفحص",
                current_symbol=None,
                scanned_count=0,
                total_count=total,
                percent_override=self.progress.get("percent", 0),
            )
            return self.results

        try:
            logger.info("SCAN_MARKET_DATA_START | index=%s", self.index_symbol)
            self.load_market_data()
            logger.info("SCAN_MARKET_DATA_READY | index=%s | bars=%d | last_bar=%s | market_regime=%s | market_favorable=%s", self.index_symbol, len(self.index_df) if self.index_df is not None else 0, self.index_df.index.max() if self.index_df is not None and not self.index_df.empty else None, self.market_status.get("regime"), self.market_status.get("market_favorable"))
        except Exception as exc:
            logger.error(
                "فشل تحميل بيانات المؤشر العام | الموقع: MinerviniScanner.scan_all -> load_market_data | المؤشر: %s | السبب: %s\n%s",
                self.index_symbol,
                exc,
                traceback.format_exc(),
            )
            self._set_progress(
                active=False,
                phase="error",
                message=f"خطأ في المؤشر: {exc}",
                current_symbol=self.index_symbol,
                scanned_count=0,
                total_count=total,
            )
            raise

        # Snapshot after the market data refresh, because refresh_market_filter()
        # updates the existing cards with the latest index regime.
        previous_state.update({
            "index_df": self.index_df,
            "market_status": dict(self.market_status),
            "results": dict(self.results),
            "stock_data": dict(self._stock_data),
            "live_monitors": dict(self.live_monitors),
            "breadth_pct": self.breadth_pct,
            "breadth_status": dict(self.breadth_status),
            "card_order": list(self._card_order),
            "saved_cards": dict(self._saved_cards),
            "dismissed_symbols": set(self._dismissed_symbols),
        })

        if stop_callback is not None and stop_callback():
            self._set_progress(
                active=False,
                phase="stopped",
                message="تم إيقاف الفحص",
                current_symbol=None,
                scanned_count=0,
                total_count=total,
                percent_override=self.progress.get("percent", 0),
            )
            return self.results

        active_symbols = list(self.live_monitors)
        for symbol in active_symbols:
            self.longbridge.unregister_monitor(symbol)
        if active_symbols:
            self.longbridge.unsubscribe_many(active_symbols)
        self.live_monitors.clear()
        self._stock_data.clear()
        self.results.clear()
        self.breadth_pct = None
        self.breadth_status = {"available": False, "reason": "breadth has not been calculated"}

        if stop_callback and stop_callback():
            _restore_previous_state_after_stop()
            self._set_progress(
                active=False,
                phase="stopped",
                message="تم إيقاف الفحص",
                current_symbol=None,
                scanned_count=0,
                total_count=total,
                percent_override=self.progress.get("percent", 0),
            )
            return self.results

        self._set_progress(
            active=True,
            phase="fetching",
            message="جاري جلب بيانات الأسهم...",
            current_symbol=SP500_SYMBOLS[0] if total > 0 else None,
            scanned_count=0,
            total_count=total,
        )

        def _download_progress(completed, total_downloads, symbol, successful):
            logger.info("SCAN_DOWNLOAD_SYMBOL_PROGRESS | symbol=%s | completed=%d | total=%d | successful=%d | failed=%d", symbol, completed, total_downloads, successful, completed - successful)
            self._set_progress(
                active=True,
                phase="fetching",
                message=(
                    f"تمت معالجة {completed} من {total_downloads} سهماً "
                    f"(نجح تنزيل {successful})"
                ),
                current_symbol=symbol,
                scanned_count=completed,
                total_count=total,
                percent_override=max(2, round(50 * completed / max(total_downloads, 1))),
            )

        fetched = sync_many(
            SP500_SYMBOLS,
            max_workers=max_workers,
            stop_callback=stop_callback,
            progress_callback=_download_progress,
        )
        if stop_callback and stop_callback():
            _restore_previous_state_after_stop()
            self._set_progress(
                active=False,
                phase="stopped",
                message="تم إيقاف الفحص",
                current_symbol=None,
                scanned_count=0,
                total_count=total,
                percent_override=self.progress.get("percent", 0),
            )
            return self.results

        self._stock_data.update(fetched)
        logger.info("SCAN_DOWNLOAD_BATCH_FINISHED | requested=%d | downloaded=%d | missing=%d", total, len(fetched), total - len(fetched))

        if stop_callback and stop_callback():
            _restore_previous_state_after_stop()
            self._set_progress(
                active=False,
                phase="stopped",
                message="تم إيقاف الفحص",
                current_symbol=None,
                scanned_count=0,
                total_count=total,
                percent_override=self.progress.get("percent", 0),
            )
            return self.results

        index_reference_date = (
            self.index_df.index.max()
            if self.index_df is not None and not self.index_df.empty
            else None
        )
        logger.info("SCAN_MARKET_BREADTH_START | downloaded_symbols=%d | universe_size=%d", len(self._stock_data), total)
        self.breadth_status = calculate_market_breadth(
            self._stock_data,
            universe_size=total,
            reference_date=index_reference_date,
        )
        self.breadth_pct = (
            self.breadth_status.get("above_sma50_pct")
            if self.breadth_status.get("available")
            else None
        )
        self.refresh_market_filter()
        logger.info("SCAN_MARKET_BREADTH_RESULT | available=%s | above_sma50_pct=%s | regime=%s | market_favorable=%s | reasons=%s", self.breadth_status.get("available"), self.breadth_pct, self.market_status.get("regime"), self.market_status.get("market_favorable"), self.market_status.get("reasons"))

        logger.info("SCAN_ANALYSIS_PHASE_STARTED | symbols=%d", total)
        for idx, symbol in enumerate(SP500_SYMBOLS, start=1):
            if stop_callback and stop_callback():
                self._set_progress(
                    active=False,
                    phase="stopped",
                    message="تم إيقاف الفحص",
                    current_symbol=symbol,
                    scanned_count=idx - 1,
                    total_count=total,
                    percent_override=self.progress.get("percent", 0),
                )
                break
            self._set_progress(
                active=True,
                phase="analyzing",
                message="جاري الفحص",
                current_symbol=symbol,
                scanned_count=idx,
                total_count=total,
                percent_override=50 + round(50 * idx / max(total, 1)),
            )
            logger.info("SCAN_SYMBOL_BEGIN | index=%d | total=%d | symbol=%s", idx, total, symbol)
            frame = self._stock_data.get(symbol)
            if frame is None:
                logger.warning(
                    "بيانات السهم اليومية غير متوفرة | الموقع: MinerviniScanner.scan_all | الرمز: %s | السبب: daily data unavailable",
                    symbol,
                )
                logger.error("SCAN_SYMBOL_SKIPPED_NO_DAILY_DATA | index=%d | total=%d | symbol=%s", idx, total, symbol)
                self.results[symbol] = {
                    "symbol": symbol,
                    "stage": "DATA_ERROR",                    "setup_path": None,
                    "trend_template": None,
                    "vcp": None,
                    "pullback": None,
                    "market_filter": dict(self.market_status),
                    "live_monitor_created": False,
                    "reason": "daily data unavailable",
                }
                continue
            self._evaluate_loaded_symbol(symbol, frame)

        logger.info("SCAN_ANALYSIS_PHASE_FINISHED | analyzed=%d | results=%d | eligible=%d", len(self.results), len(self.results), len(self.get_watchlist_symbols()))
        if stop_callback and stop_callback():
            _restore_previous_state_after_stop()
            return self.results

        self.start_watchlist_monitoring(stop_callback=stop_callback)
        if stop_callback and stop_callback():
            _restore_previous_state_after_stop()
            return self.results

        if not (stop_callback and stop_callback()):
            self._reconcile_saved_cards()
            qualified_cnt = len(self.get_watchlist_symbols())
            logger.info(
                "اكتمل الفحص الشامل | الموقع: MinerviniScanner.scan_all | إجمالي الأسهم: %d | الأسهم المؤهلة: %d",
                total,
                qualified_cnt,
            )
            logger.info("SCAN_RUN_COMPLETED | total_symbols=%d | eligible_symbols=%d | active_live_monitors=%d | errors=%d", total, qualified_cnt, len(self.live_monitors), len([r for r in self.results.values() if r.get("stage") in {"DATA_ERROR", "ANALYSIS_ERROR", "MARKET_DATA_ERROR"}]))
            self._set_progress(
                active=False,
                phase="completed",                message="اكتمل الفحص",
                current_symbol=None,
                scanned_count=total,
                total_count=total,
            )
        return self.results

    def build_card_for_symbol(
        self,
        symbol: str,
        include_waiting: bool = True,
        _allow_saved: bool = True,
    ) -> Optional[Dict[str, Any]]:
        canonical = self._canonical_symbol(symbol)
        if canonical in self._dismissed_symbols:
            return None
        item = self.results.get(canonical)
        if not item:
            if _allow_saved and canonical in self._saved_cards:
                return dict(self._saved_cards[canonical])
            return None
        stage = item.get("stage")
        if stage in {"DATA_ERROR", "MARKET_DATA_ERROR", "ANALYSIS_ERROR"}:
            # A temporary provider/analysis failure is not proof that a
            # previously qualified candidate has failed the strategy. Keep
            # its last known card visible, explicitly marked as stale, until
            # fresh data can confirm or reject it.
            saved = self._saved_cards.get(canonical)
            if saved is None:
                return None
            stale_card = dict(saved)
            stale_card.update({
                "stage": "STALE_DATA",
                "confirmed": False,
                "status_label": "بيانات قديمة",
                "ready_title": "تعذر تحديث البيانات",
                "ready_subtitle": (
                    item.get("reason")
                    or "تعذر تحديث بيانات السهم؛ الحالة السابقة محفوظة مؤقتاً."
                ),
                "data_stale": True,
            })
            return stale_card
        if stage in {"TREND_TEMPLATE_FAILED", "STAGE1_NOT_CONFIRMED"}:
            return None
        if not include_waiting and stage != "READY_FOR_LIVE_MONITORING":
            return None

        df = self._stock_data.get(canonical)
        latest_alert = item.get("latest_alert") or {}
        stage1 = item.get("stage1") or {}
        trend = item.get("trend_template") or {}
        vcp = item.get("vcp") or {}
        pullback = item.get("pullback") or {}
        market = item.get("market_filter") or self.market_status or {}

        price = latest_alert.get("last_price")
        volume = latest_alert.get("last_volume")
        change_text = ""

        if df is not None and not df.empty and "close" in df.columns:
            close_series = pd.to_numeric(df["close"], errors="coerce").dropna()
            if len(close_series) >= 1:
                latest_data_close = float(close_series.iloc[-1])
                if price is None:
                    price = latest_data_close
                ref_c = float(close_series.iloc[-2]) if len(close_series) >= 2 else None
                curr_c = float(price)
                if ref_c is not None and ref_c > 0:
                    diff = curr_c - ref_c
                    pct = diff / ref_c * 100.0
                    sign_arrow = "▲ +" if diff >= 0 else "▼ "
                    sign_pct = "+" if pct >= 0 else ""
                    change_text = f"{sign_arrow}{diff:.2f} ({sign_pct}{pct:.2f}%)"
            if volume is None and "volume" in df.columns:
                vol_series = pd.to_numeric(df["volume"], errors="coerce").dropna()
                if len(vol_series) >= 1:
                    volume = float(vol_series.iloc[-1])

        if price is None and trend.get("price") is not None:
            price = float(trend["price"])

        alert_preview = item.get("entry_preview")
        if (
            df is not None
            and not df.empty
            and not latest_alert
            and not item.get("entry_preview_calculated", False)
        ):
            try:
                entry_kwargs = _build_entry_kwargs(item)
                alert_obj = calculate_entry_alert(
                    df=df,
                    symbol=canonical,
                    exclude_latest_bar_from_stop=False,
                    **entry_kwargs,
                )
                alert_preview = alert_obj.to_dict()
                item["entry_preview"] = alert_preview
            except Exception:
                alert_preview = None
            finally:
                item["entry_preview_calculated"] = True

        alert_data = latest_alert or alert_preview or {}
        market_fav = bool(market.get("market_favorable"))
        trend_ok = bool(trend.get("passed"))
        vcp_ok = item.get("setup_path") == "VCP_PATH" or (vcp.get("pattern_state") in {"VCP_READY", "VCP_BREAKOUT"})
        pullback_confirmed = (
            item.get("setup_path") == "PULLBACK_PATH"
            or bool(pullback.get("resume_signal"))
        )
        pullback_ok = pullback_confirmed
        is_ready = stage == "READY_FOR_LIVE_MONITORING"
        live_monitor_active = bool(item.get("live_monitor_created"))

        card_payload = {
            "symbol": canonical,
            "company_name": canonical,
            "stage": stage,
            "setup_path": item.get("setup_path"),
            "price": price,
            "change_text": change_text,
            "volume": volume,
            "confirmed": bool(is_ready),
            "status_label": (
                "جاهز للمراقبة ✓" if is_ready and live_monitor_active
                else "جاهز للمراقبة — دون سعر حي" if is_ready
                else "متابعة لحظية" if live_monitor_active
                else "متابعة"
            ),
            "live_monitor_active": live_monitor_active,
            "live_monitor_error": item.get("live_monitor_error"),
            "market_favorable": market_fav,
            "market_warning": not market_fav,
            "market_regime": market.get("regime", "UNKNOWN"),
            "market_label": (
                "صاعد ↑" if market_fav
                else "غير معروف" if market.get("regime") == "UNKNOWN"
                else "حذر"
            ),
            "stage1_ok": bool(stage1.get("passed")),
            "stage1_label": "قاعدة Stage 1 سابقة ✓" if stage1.get("passed") else "Stage 1 غير مؤكد",
            "stage1_base_date": stage1.get("base_date"),
            "stage1_bars_ago": stage1.get("bars_ago"),
            "trend_ok": trend_ok,
            "trend_label": "متوافق ✓" if trend_ok else f"{trend.get('score_text') or 'غير مكتمل'}",
            "vcp_ok": vcp_ok,
            "vcp_label": "متوافق ✓" if vcp_ok else "انتظار",
            "pullback_ok": pullback_ok,
            "pullback_label": (
                "متوافق ✓" if pullback_ok
                else "قيد التكوين" if pullback.get("pullback_active")
                else "انتظار"
            ),
            "ready_for_entry": False,
            "ready_title": "جاهز للمراقبة اللحظية" if is_ready else "قيد المتابعة",
            "ready_subtitle": (
                "تم تأكيد مسار الإعداد؛ بانتظار إشارة الاختراق والدخول."
                if is_ready
                else (item.get("reason") or "بانتظار اكتمال شروط النموذج")
            ),
            "stop_loss": alert_data.get("stop_loss"),
            "entry_zone_low": alert_data.get("entry_zone_low"),
            "entry_zone_high": alert_data.get("entry_zone_high"),
            "target": alert_data.get("target"),
        }
        if stage in {"WAITING", "READY_FOR_LIVE_MONITORING"}:
            self._saved_cards[canonical] = dict(card_payload)
        return card_payload

    def to_ui_cards(self, include_waiting: bool = True) -> list[Dict[str, Any]]:
        """Convert scanner results into UI card dictionaries for index.html."""
        cards: list[Dict[str, Any]] = []
        ordered_symbols = [s for s in self._card_order if s not in self._dismissed_symbols]
        for s in list(self._saved_cards.keys()) + list(self.results.keys()):
            if s not in self._dismissed_symbols and s not in ordered_symbols:
                ordered_symbols.append(s)
        for symbol in ordered_symbols:
            card = self.build_card_for_symbol(symbol, include_waiting=include_waiting)
            if card is not None:
                cards.append(card)
        return cards

    def _reconcile_saved_cards(self) -> None:
        """Reconcile confirmed eligibility without deleting cards on transient failures."""
        eligible = set(self.get_watchlist_symbols())
        transient_failures = {
            symbol
            for symbol, result in self.results.items()
            if result.get("stage") in {
                "DATA_ERROR", "MARKET_DATA_ERROR", "ANALYSIS_ERROR"
            }
            and symbol in self._saved_cards
        }
        keep = eligible | transient_failures
        for symbol in list(self._saved_cards):
            if symbol not in keep:
                self._saved_cards.pop(symbol, None)
        self._card_order = [
            symbol for symbol in self._card_order
            if symbol in keep
        ]

    def get_qualified_symbols(self) -> list[str]:
        return self.get_watchlist_symbols()

    def get_watchlist_symbols(self) -> list[str]:
        return [
            symbol for symbol, result in self.results.items()
            if result.get("stage") in {"WAITING", "READY_FOR_LIVE_MONITORING"}
        ]

    def get_active_monitors(self) -> Dict[str, object]:
        return self.live_monitors.copy()

    def get_results(self) -> Dict[str, Dict[str, Any]]:
        return {symbol: result.copy() for symbol, result in self.results.items()}

    def close(self) -> None:
        self.longbridge.close()
        self.live_monitors.clear()


if __name__ == "__main__":
    scanner = MinerviniScanner()
    try:
        results = scanner.scan_all()
        for symbol, result in results.items():
            print(symbol, result["stage"], result["setup_path"])
    finally:
        scanner.close()
