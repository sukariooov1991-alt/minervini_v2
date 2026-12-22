"""Main Minervini scanner integrating historical analysis and live quotes."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
import math
import traceback
import time
from typing import Any, Callable, Dict, Optional

import pandas as pd

from minervini_v2.analysis import (
    evaluate_stock,
    create_live_monitor,
    calculate_entry_alert,
    check_trend_template,
)
from minervini_v2.analysis.minervini.entry_alerts import _merge_live_bar
from minervini_v2.data import (
    sync_symbol,
    LongbridgeLiveProvider,
)
from minervini_v2.data.market_time import session_for_time, next_trading_day
from minervini_v2.data.yahoo_provider import (
    fetch_yahoo_quarterly_fundamentals,
    get_cached_yahoo_quarterly_fundamentals,
)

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




def _data_quality_from_frame(frame: Optional[pd.DataFrame]) -> Dict[str, Any]:
    if frame is None:
        return {}
    attrs = getattr(frame, "attrs", {}) or {}
    try:
        stale_sessions = max(0, int(attrs.get("stale_sessions", 0) or 0))
    except (TypeError, ValueError):
        stale_sessions = 0
    latest_candle = attrs.get("latest_candle_session")
    if latest_candle is None and not frame.empty:
        latest_index = frame.index[-1]
        latest_candle = str(
            latest_index.date() if hasattr(latest_index, "date") else latest_index
        )
    return {
        "data_stale": bool(attrs.get("data_stale", stale_sessions > 0)),
        "stale_sessions": stale_sessions,
        "expected_latest_session": attrs.get("expected_latest_session"),
        "latest_candle_session": latest_candle,
        "history_bars": int(len(frame)),
    }


def _card_status_label(
    stage: str,
    is_ready: bool,
    live_monitor_created: bool,
    live_monitor_active: bool,
    live_quote_received: bool,
    weinstein_stage: Optional[str] = None,
) -> str:
    """Prioritize qualification state over the fact a card has a quote subscription."""
    if is_ready and live_monitor_active and live_quote_received:
        return "جاهز — مراقبة لحظية"
    if is_ready and live_monitor_active:
        return "جاهز — الاشتراك مقبول وبانتظار أول سعر"
    if is_ready and live_monitor_created:
        return "جاهز — اشتراك Longbridge غير نشط"
    if is_ready:
        return "جاهز للمراقبة — دون سعر حي"
    if stage.startswith("WEINSTEIN_STAGE_"):
        return f"تشخيص Weinstein — {stage.replace('WEINSTEIN_STAGE_', 'المرحلة ')}"
    if stage == "WEINSTEIN_UNAVAILABLE":
        return "بيانات Weinstein غير متاحة"
    if stage == "TREND_TEMPLATE_FAILED":
        return "لم يجتز Trend Template"
    if stage == "FUNDAMENTALS_UNAVAILABLE":
        return "تعذر التحقق من بيانات الأساسيات"
    if stage == "FUNDAMENTALS_FAILED":
        return "لم يجتز فلتر الأساسيات"
    if stage == "WAITING" and live_monitor_active:
        return "مراقبة لحظية — بانتظار VCP أو Pullback"
    if stage == "WAITING":
        return "بانتظار VCP أو Pullback"
    if stage == "FUNDAMENTALS_PENDING":
        return "التحقق من الأساسيات"
    if live_monitor_active:
        return "مراقبة لحظية"
    return "نتيجة التحليل"


def _card_trade_plan_fields(alert_data: Dict[str, Any]) -> Dict[str, Any]:
    """Expose trade levels on a card only when the calculated plan is valid."""
    valid_plan = alert_data.get("valid_plan") is True
    return {
        "stop_loss": alert_data.get("stop_loss") if valid_plan else None,
        "entry_zone_low": alert_data.get("entry_zone_low") if valid_plan else None,
        "entry_zone_high": alert_data.get("entry_zone_high") if valid_plan else None,
        "target": alert_data.get("target") if valid_plan else None,
        "target_2": alert_data.get("target_2") if valid_plan else None,
        "target_3": alert_data.get("target_3") if valid_plan else None,
        "valid_plan": alert_data.get("valid_plan"),
        "plan_status": alert_data.get("status"),
        "risk_pct": alert_data.get("stop_distance_pct") if valid_plan else None,
        "trailing_stop_sma50": (
            alert_data.get("trailing_stop_sma50") if valid_plan else None
        ),
    }


def _build_entry_kwargs(result: Dict[str, Any]) -> Dict[str, Any]:
    setup_path = result.get("setup_path")
    if setup_path == "VCP_PATH" or result.get("preview_setup_type") == "VCP":
        vcp = result.get("vcp") or {}
        contractions = vcp.get("contractions") or []
        final_contraction_low = (
            contractions[-1].get("low_price") if contractions else None
        )
        pivot_price = (vcp.get("pivot") or {}).get("price")
        if pivot_price is not None and final_contraction_low is not None:
            return {
                "setup_type": "VCP",
                "vcp_pivot_price": pivot_price,
                "vcp_stop_price": final_contraction_low,
            }
        # A forming VCP without a defined pivot is not a trade-plan input.
        # Keep live quote monitoring active, but do not invoke a calculator
        # that is required to reject an incomplete VCP setup.
        return {}
    if setup_path == "PULLBACK_PATH":
        preview = result.get("entry_preview") or {}
        entry_price = preview.get("pivot_price")
        stop_loss = preview.get("stop_loss")
        if entry_price is not None and stop_loss is not None:
            return {
                "setup_type": "PULLBACK",
                "pullback_entry_price": entry_price,
                "pullback_stop_loss": stop_loss,
            }
        return {"setup_type": "PULLBACK"}
    preview_setup_type = result.get("preview_setup_type")
    if preview_setup_type in {"VCP", "PULLBACK"}:
        return {"setup_type": preview_setup_type}
    return {}



class _QuoteOnlyMonitor:
    """Keep quote delivery available when historical candles cannot be loaded."""

    def __init__(self, symbol: str):
        self.symbol = LongbridgeLiveProvider.canonical_symbol(symbol)
        self.current_df = pd.DataFrame()

    def update_live(
        self,
        timestamp,
        price: float,
        high: float,
        low: float,
        volume: float,
        open_price: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        volume_available = bool(kwargs.get("volume_available", False))
        return {
            "latest_alert": {
                "last_price": float(price),
                "last_volume": float(volume) if volume_available else None,
                "price_is_live": True,
                "volume_is_live": volume_available,
                "updated_at": str(timestamp),
            }
        }


def _restore_confirmed_setup_for_monitoring(
    result: Dict[str, Any],
    confirmed_setup: Optional[Dict[str, Any]],
    market_session: str,
) -> bool:
    """Retain a previously confirmed setup while live price conditions update.

    VCP/Pullback is a one-time daily setup confirmation, not a condition that
    must be rediscovered on every quote. The stored path and its entry/stop
    levels remain monitored until an upstream gate fails for a real reason or
    the live plan reports invalidation.
    """
    if str(result.get("strategy") or "MINERVINI").upper() == "WEINSTEIN":
        return False
    if not confirmed_setup:
        return False

    current_stage = result.get("stage")
    if current_stage == "READY_FOR_LIVE_MONITORING":
        return False

    if current_stage == "FUNDAMENTALS_UNAVAILABLE":
        previous_fundamentals = confirmed_setup.get("fundamentals") or {}
        if previous_fundamentals.get("available") is True and previous_fundamentals.get("passed") is True:
            result["fundamentals"] = previous_fundamentals
            result["fundamentals_gate_passed"] = True
            result["stage"] = "WAITING"
            current_stage = "WAITING"

    if current_stage not in {"WAITING", "TREND_TEMPLATE_FAILED"}:
        return False

    path = confirmed_setup.get("setup_path")
    if path not in {"VCP_PATH", "PULLBACK_PATH"}:
        return False

    result["setup_path"] = path
    result["setup_candidates"] = confirmed_setup.get("setup_candidates") or []
    result["entry_preview"] = confirmed_setup.get("entry_preview")
    if path == "VCP_PATH":
        result["vcp"] = confirmed_setup.get("vcp") or result.get("vcp")
    else:
        result["pullback"] = confirmed_setup.get("pullback") or result.get("pullback")

    if current_stage == "WAITING":
        result["stage"] = "READY_FOR_LIVE_MONITORING"
        result["diagnostic_only"] = False
        result["reason"] = (
            "تم تأكيد مسار الإعداد عند إغلاق شمعة مكتملة سابقاً؛ "
            "تستمر متابعة السعر الحي دون اشتراط إعادة اكتشاف النموذج مع كل تحديث."
        )
    else:
        result["retained_setup_path"] = path
        result["retained_setup_reason"] = (
            "الإعداد المؤكد سابقاً ما زال قيد المراقبة؛ فشل شرط السعر الحالي "
            "ظاهر بصورة مستقلة ولا يمحو مستويات الإعداد الأصلية."
        )
    return True


class _WaitingCandidateMonitor:
    """Monitor every scanned card and refresh setup checks on Longbridge quote pushes."""

    @staticmethod
    def _confirmed_setup_snapshot(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path = result.get("setup_path")
        if (
            result.get("stage") != "READY_FOR_LIVE_MONITORING"
            or path not in {"VCP_PATH", "PULLBACK_PATH"}
        ):
            return None
        return {
            "setup_path": path,
            "vcp": result.get("vcp"),
            "pullback": result.get("pullback"),
            "setup_candidates": result.get("setup_candidates") or [],
            "entry_preview": result.get("entry_preview"),
            "fundamentals": result.get("fundamentals"),
        }

    def __init__(self, scanner: "MinerviniScanner", symbol: str, historical_df: pd.DataFrame):
        self.scanner = scanner
        self.symbol = LongbridgeLiveProvider.canonical_symbol(symbol)
        self.historical_df = historical_df.copy().sort_index()
        self.base_df = self.historical_df.copy()
        self.data_quality = _data_quality_from_frame(self.base_df)
        initial_result = scanner.results.get(self.symbol) or {}
        self.confirmed_setup = self._confirmed_setup_snapshot(initial_result)
        try:
            self.quarterly_fundamentals = get_cached_yahoo_quarterly_fundamentals(self.symbol)
        except Exception:
            logger.exception("LIVE_FUNDAMENTALS_CACHE_LOOKUP_FAILED | symbol=%s", self.symbol)
            self.quarterly_fundamentals = None
        self.fundamentals_future = None
        self.fundamentals_retry_after = 0.0
        self.fundamentals_error = None
        initial_trend = initial_result.get("trend_template")
        self.strategy = str(initial_result.get("strategy") or getattr(scanner, "strategy", "MINERVINI")).upper()
        self.minervini_enabled = self.strategy == "MINERVINI"
        self.trend_template = dict(initial_trend) if initial_trend is not None else None
        if self.trend_template is None and self.minervini_enabled:
            self.trend_template = check_trend_template(self.base_df)
        elif self.trend_template is None:
            self.trend_template = {
                "passed": False,
                "score": None,
                "total_criteria": 7,
                "status": "NOT_APPLICABLE_WEINSTEIN_STRATEGY",
                "criteria": {},
                "conditions": {},
                "metrics": {},
                "reason": "Trend Template لا ينتمي إلى الاستراتيجية المختارة (Weinstein).",
                "qualification_role": "not_reached",
            }
        self.entry_monitor = None
        self.entry_monitor_kwargs = None
        self.daily_refresh_future = None
        self.daily_refresh_session_date = None
        self.current_df = self.base_df

    def _collect_fundamentals_refresh(self) -> None:
        future = self.fundamentals_future
        if future is None or not future.done():
            return
        self.fundamentals_future = None
        try:
            self.quarterly_fundamentals = future.result()
            self.fundamentals_error = None
            self.fundamentals_retry_after = 0.0
            logger.info("LIVE_FUNDAMENTALS_REFRESH_SUCCEEDED | symbol=%s", self.symbol)
        except Exception as exc:
            self.fundamentals_error = str(exc)
            self.fundamentals_retry_after = time.monotonic() + 3600.0
            logger.warning(
                "LIVE_FUNDAMENTALS_REFRESH_FAILED | symbol=%s | retry_after_seconds=3600 | error=%s",
                self.symbol,
                exc,
            )

    def _schedule_fundamentals_refresh(self) -> bool:
        if self.quarterly_fundamentals is not None or self.fundamentals_future is not None:
            return self.fundamentals_future is not None
        if time.monotonic() < self.fundamentals_retry_after:
            return False
        self.fundamentals_future = self.scanner._fundamentals_refresh_executor.submit(
            fetch_yahoo_quarterly_fundamentals,
            self.symbol,
        )
        logger.info("LIVE_FUNDAMENTALS_REFRESH_SCHEDULED | symbol=%s", self.symbol)
        return True

    def _refresh_daily_qualification(self) -> None:
        """Refresh the selected strategy only when a new completed daily base is available."""
        self.strategy = str(getattr(self, "strategy", getattr(self.scanner, "strategy", "MINERVINI"))).upper()
        try:
            daily_result = evaluate_stock(
                symbol=self.symbol,
                stock_df=self.base_df,
                index_df=self.scanner.index_df,
                breadth_pct=self.scanner.breadth_pct,
                market_session="CLOSED",
                allow_completed_signal_confirmation=True,
                quarterly_fundamentals=self.quarterly_fundamentals,
                allow_fundamentals_fetch=False,
                strategy=self.strategy,
                market_context_override=getattr(self.scanner, "market_status", None),
            )
            refreshed_setup = self._confirmed_setup_snapshot(daily_result)
            previous_setup = self.confirmed_setup
            if refreshed_setup is None and previous_setup is not None:
                daily_stage = daily_result.get("stage")
                daily_trend = daily_result.get("trend_template") or {}
                daily_fundamentals = daily_result.get("fundamentals") or {}
                upstream_gates_passed = (
                    (self.strategy == "MINERVINI")
                    and daily_trend.get("passed") is True
                )
                previous_fundamentals = previous_setup.get("fundamentals") or {}
                if (
                    upstream_gates_passed
                    and daily_stage == "FUNDAMENTALS_UNAVAILABLE"
                    and previous_fundamentals.get("available") is True
                    and previous_fundamentals.get("passed") is True
                ):
                    # A transient Yahoo outage must not erase an already-confirmed
                    # setup when the technical gates still passed. Keep the
                    # previously verified entry levels until fundamentals refresh.
                    refreshed_setup = previous_setup
                elif (
                    upstream_gates_passed
                    and daily_stage == "WAITING"
                    and daily_fundamentals.get("available") is True
                    and daily_fundamentals.get("passed") is True
                ):
                    # VCP/Pullback confirmation is a one-time setup event. Once
                    # confirmed, a later completed candle need not reproduce the
                    # original trigger; keep monitoring its stored levels while
                    # all upstream qualification gates remain valid.
                    refreshed_setup = previous_setup
                    logger.info(
                        "LIVE_MONITOR_CONFIRMED_SETUP_PRESERVED_AFTER_DAILY_REFRESH | symbol=%s | path=%s",
                        self.symbol,
                        previous_setup.get("setup_path"),
                    )
            self.confirmed_setup = refreshed_setup
            daily_trend = daily_result.get("trend_template")
            minervini_enabled = self.strategy == "MINERVINI"
            if daily_trend is None and daily_gate_passed:
                daily_trend = check_trend_template(self.base_df)
            self.minervini_enabled = minervini_enabled
            self.trend_template = dict(daily_trend) if daily_trend is not None else None
            self.data_quality = _data_quality_from_frame(self.base_df)
            logger.info(
                "LIVE_MONITOR_DAILY_FILTERS_REFRESHED | symbol=%s | trend_template=%s",
                self.symbol,
                (self.trend_template or {}).get("score_text"),
            )
        except Exception:
            logger.exception(
                "LIVE_MONITOR_DAILY_FILTER_REFRESH_FAILED | symbol=%s",
                self.symbol,
            )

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
        self.strategy = str(getattr(self, "strategy", getattr(self.scanner, "strategy", "MINERVINI"))).upper()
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

        volume_available = bool(kwargs.get("volume_available", False))
        session_date = self._session_date(timestamp)
        if isinstance(timestamp, (int, float)):
            local_stamp = pd.to_datetime(timestamp, unit="s", utc=True)
        else:
            local_stamp = pd.Timestamp(timestamp)
            if local_stamp.tzinfo is None:
                local_stamp = local_stamp.tz_localize("UTC")
        local_stamp = local_stamp.tz_convert("America/New_York")
        market_session = str(
            kwargs.get("session")
            or session_for_time(local_stamp.to_pydatetime())
        ).upper()
        if self.daily_refresh_future is not None and self.daily_refresh_future.done():
            completed_future = self.daily_refresh_future
            self.daily_refresh_future = None
            try:
                refreshed_df = completed_future.result()
                refreshed_quality = _data_quality_from_frame(refreshed_df)
                if (
                    refreshed_df is not None
                    and not refreshed_df.empty
                    and (
                        not refreshed_df.equals(self.base_df)
                        or refreshed_quality != self.data_quality
                    )
                ):
                    candles_changed = not refreshed_df.equals(self.base_df)
                    self.base_df = refreshed_df.copy().sort_index()
                    self.historical_df = self.base_df.copy()
                    self.data_quality = refreshed_quality
                    # Entry models must be rebuilt from the completed daily
                    # candles, never from the previous session's partial live bar.
                    if candles_changed:
                        self.entry_monitor = None
                        self.entry_monitor_kwargs = None
                        self._refresh_daily_qualification()
                    logger.info(
                        "LIVE_MONITOR_COMPLETED_DAILY_CANDLES_APPLIED | symbol=%s | bars=%d | latest=%s",
                        self.symbol, len(self.base_df), self.base_df.index.max(),
                    )
            except Exception:
                logger.exception(
                    "LIVE_MONITOR_COMPLETED_DAILY_REFRESH_FAILED | symbol=%s",
                    self.symbol,
                )

        # Avoid requesting Yahoo's just-finished candle during the overnight
        # window, when its daily bar may not yet be published. Refresh once at
        # the first pre-market/regular quote of the new trading date.
        if (
            market_session in {"PRE_MARKET", "REGULAR"}
            and self.daily_refresh_session_date != session_date
        ):
            self.daily_refresh_session_date = session_date
            self.daily_refresh_future = self.scanner._schedule_daily_refresh(self.symbol)

        open_value = float(open_price) if open_price is not None else float(price)
        high_value = max(float(high), float(price), open_value)
        low_value = min(float(low), float(price), open_value)

        # Trend Template price-dependent rules follow every live price update, but
        # its 52-week high/low must remain based on regular-session daily
        # candles. Longbridge extended-session ranges are not interchangeable
        # with a completed daily candle. Keep today's completed Yahoo bar in
        # history outside regular hours; only use live high/low during REGULAR.
        trend_template_history = self.base_df
        live_bar_in_frame = False
        if (
            not trend_template_history.empty
            and trend_template_history.index[-1].date() == session_date.date()
        ):
            if market_session == "REGULAR":
                # A current regular-session Yahoo row is partial; replace it
                # with the live bar and its live range.
                trend_template_history = trend_template_history.iloc[:-1]
            else:
                # After-hours Yahoo history may already contain today's
                # completed regular candle. Replace its close with the live
                # quote without counting the session twice.
                live_bar_in_frame = True
        if market_session == "REGULAR":
            trend_template_high = high_value
            trend_template_low = low_value
            include_current_range = True
        else:
            # Extended-hours prices update the live price/SMA tests, while
            # the completed regular-session high/low remain the 52-week range.
            trend_template_high = float(price)
            trend_template_low = float(price)
            include_current_range = False
        # Do not run Minervini's daily Trend Template outside Weinstein
        # in Minervini mode, independent of Weinstein
        # used by the historical pipeline.
        # The monitor owns the latest completed-daily gate state. A daily
        # refresh can refresh Minervini qualification before the previous scanner
        # snapshot is replaced; reusing a stale cross-strategy snapshot here would
        # overwrite the refreshed gate and keep Minervini recalculation disabled.
        if self.minervini_enabled:
            try:
                self.trend_template = check_trend_template(
                    trend_template_history,
                    current_price=float(price),
                    current_high=trend_template_high,
                    current_low=trend_template_low,
                    include_current_range=include_current_range,
                    live_bar_in_frame=live_bar_in_frame,
                )
            except Exception:
                logger.exception(
                    "LIVE_TREND_TEMPLATE_RECALCULATION_FAILED | symbol=%s",
                    self.symbol,
                )
        else:
            self.trend_template = {
                "passed": False,
                "score": None,
                "total_criteria": 7,
                "status": "NOT_APPLICABLE_WEINSTEIN_STRATEGY",
                "criteria": {},
                "conditions": {},
                "metrics": {},
                "reason": "Trend Template لا ينتمي إلى الاستراتيجية المختارة (Weinstein).",
                "qualification_role": "not_reached",
            }

        combined = _merge_live_bar(
            self.base_df,
            session_date,
            open_value,
            high_value,
            low_value,
            float(price),
            float(volume),
        )
        self.current_df = combined
        logger.info("LIVE_MONITOR_REEVALUATION_START | symbol=%s | price=%.6f | high=%.6f | low=%.6f | volume=%.0f | quote_time=%s | bars=%d", self.symbol, float(price), float(high), float(low), float(volume), timestamp, len(combined))
        previous_result = self.scanner.results.get(self.symbol) or {}
        self._collect_fundamentals_refresh()
        result = evaluate_stock(
            symbol=self.symbol,
            stock_df=combined,
            index_df=self.scanner.index_df,
            breadth_pct=self.scanner.breadth_pct,
            trend_template_override=self.trend_template,
            market_session=market_session,
            completed_history_df=self.base_df,
            allow_completed_signal_confirmation=False,
            quarterly_fundamentals=self.quarterly_fundamentals,
            allow_fundamentals_fetch=False,
            strategy=self.strategy,
            market_context_override=self.scanner.market_status,
        )
        if result.get("stage") == "FUNDAMENTALS_UNAVAILABLE" and self.quarterly_fundamentals is None:
            result["fundamentals_fetch_pending"] = self._schedule_fundamentals_refresh()
            if self.fundamentals_error:
                result["fundamentals_fetch_error"] = self.fundamentals_error
        # Live re-evaluation replaces the strategy result, so carry forward
        # asynchronous metadata that is not produced by the strategy pipeline.
        if "gemini_audit" in previous_result:
            result["gemini_audit"] = previous_result["gemini_audit"]

        if result.get("stage") == "READY_FOR_LIVE_MONITORING":
            self.confirmed_setup = self._confirmed_setup_snapshot(result)

        retained_setup = _restore_confirmed_setup_for_monitoring(
            result,
            self.confirmed_setup,
            market_session,
        )
        if not retained_setup and result.get("stage") != "READY_FOR_LIVE_MONITORING":
            self.confirmed_setup = None
        if retained_setup:
            logger.info(
                "LIVE_CONFIRMED_SETUP_RETAINED | symbol=%s | path=%s | stage=%s | session=%s",
                self.symbol,
                result.get("setup_path"),
                result.get("stage"),
                market_session,
            )
        result["market_filter"] = dict(self.scanner.market_status)
        result["data_quality"] = dict(self.data_quality)
        # Re-evaluation must not erase the subscription state established
        # when the monitor was first registered with Longbridge.
        result["live_monitor_created"] = bool(
            previous_result.get("live_monitor_created", True)
        )
        result["live_monitor_subscribed"] = bool(
            previous_result.get("live_monitor_subscribed", False)
        )
        if previous_result.get("live_monitor_error"):
            result["live_monitor_error"] = previous_result["live_monitor_error"]
        if self.strategy != getattr(self.scanner, "strategy", self.strategy):
            # A quote callback from the strategy that was just deselected must
            # never overwrite the newly selected strategy's result snapshot.
            return {
                "latest_alert": {
                    "last_price": float(price),
                    "last_volume": float(volume) if volume_available else None,
                    "price_is_live": True,
                    "volume_is_live": volume_available,
                }
            }
        self.scanner.results[self.symbol] = result
        self.scanner._stock_data[self.symbol] = combined
        logger.info("LIVE_MONITOR_REEVALUATION_RESULT | symbol=%s | price=%.6f | stage=%s | setup_path=%s | vcp_state=%s | pullback_active=%s | reason=%s", self.symbol, float(price), result.get("stage"), result.get("setup_path"), (result.get("vcp") or {}).get("pattern_state"), (result.get("pullback") or {}).get("pullback_active"), result.get("reason"))

        if result.get("stage") == "READY_FOR_LIVE_MONITORING" or result.get("retained_setup_path"):
            entry_kwargs = _build_entry_kwargs(result)
            if self.entry_monitor is None or self.entry_monitor_kwargs != entry_kwargs:
                self.entry_monitor = create_live_monitor(
                    symbol=self.symbol,
                    historical_df=self.historical_df,
                    **entry_kwargs,
                )
                self.entry_monitor_kwargs = dict(entry_kwargs)
            result["live_monitor_created"] = True
            # Keep every visible card registered with Longbridge.
            # Recheck price-dependent qualification and setup logic on every
            # quote; the entry monitor is only the trade-plan calculator.
            try:
                alert = self.entry_monitor.update_live(
                    timestamp=timestamp,
                    price=price,
                    high=high_value,
                    low=low_value,
                    volume=volume,
                    open_price=open_value,
                    session=market_session,
                    volume_available=volume_available,
                )
                result["latest_alert"] = alert.to_dict() if hasattr(alert, "to_dict") else alert
                if isinstance(result["latest_alert"], dict):
                    result["latest_alert"]["price_is_live"] = True
            except Exception as exc:
                logger.exception(
                    "LIVE_ENTRY_MODEL_RECALCULATION_FAILED | symbol=%s",
                    self.symbol,
                )
                result["entry_model_error"] = str(exc)
                result["latest_alert"] = {
                    "last_price": float(price),
                    "last_volume": float(volume) if volume_available else None,
                    "price_is_live": True,
                    "volume_is_live": volume_available,
                }
            logger.info("LIVE_ENTRY_MODEL_RECALCULATED | symbol=%s | last_price=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s", self.symbol, (result.get("latest_alert") or {}).get("last_price"), (result.get("latest_alert") or {}).get("stop_loss"), (result.get("latest_alert") or {}).get("entry_zone_low"), (result.get("latest_alert") or {}).get("entry_zone_high"), (result.get("latest_alert") or {}).get("target"))
            return result

        if result.get("stage") == "WAITING":
            self.entry_monitor = None
            self.entry_monitor_kwargs = None
            # Recalculate a trade plan only after a specific VCP/Pullback path
            # has been identified. Before that, publish the live quote without
            # inventing a VCP entry trigger from an unrelated ten-bar high.
            entry_kwargs = _build_entry_kwargs(result)
            if entry_kwargs:
                try:
                    alert = calculate_entry_alert(
                        df=combined,
                        symbol=self.symbol,
                        market_session=market_session,
                        volume_is_live=volume_available,
                        **entry_kwargs,
                    )
                    result["latest_alert"] = alert.to_dict()
                    result["latest_alert"]["price_is_live"] = True
                except Exception as exc:
                    logger.exception(
                        "LIVE_WAITING_ENTRY_MODEL_RECALCULATION_FAILED | symbol=%s",
                        self.symbol,
                    )
                    result["entry_model_error"] = str(exc)
                    result["latest_alert"] = {
                        "last_price": float(price),
                        "last_volume": float(volume) if volume_available else None,
                        "price_is_live": True,
                        "volume_is_live": volume_available,
                    }
                logger.info("LIVE_WAITING_ENTRY_MODEL_RECALCULATED | symbol=%s | last_price=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s", self.symbol, result["latest_alert"].get("last_price"), result["latest_alert"].get("stop_loss"), result["latest_alert"].get("entry_zone_low"), result["latest_alert"].get("entry_zone_high"), result["latest_alert"].get("target"))
            else:
                result["latest_alert"] = {
                    "last_price": float(price),
                    "last_volume": float(volume) if volume_available else None,
                    "price_is_live": True,
                    "volume_is_live": volume_available,
                }
            result["live_monitor_created"] = True
            return result

        self.entry_monitor = None
        self.entry_monitor_kwargs = None
        # Even when an earlier daily gate fails, keep the card price live.
        # The failed gate changes eligibility, never the quote subscription.
        result["latest_alert"] = {
            "last_price": float(price),
            "last_volume": float(volume) if volume_available else None,
            "price_is_live": True,
            "volume_is_live": volume_available,
        }
        result["live_monitor_created"] = True
        return result


class MinerviniScanner:
    def __init__(self, index_symbol: str = "^GSPC", breadth_pct: Optional[float] = None):
        self.index_symbol = index_symbol
        self.strategy = "MINERVINI"
        self._strategy_lock = threading.RLock()
        self.breadth_pct = breadth_pct
        self._explicit_breadth_pct = breadth_pct is not None
        self._explicit_breadth_value = breadth_pct
        self.breadth_status: Dict[str, Any] = {
            "available": breadth_pct is not None,
            "reason": None if breadth_pct is not None else "breadth has not been calculated",
        }
        self.index_df: Optional[pd.DataFrame] = None
        self.market_status: Dict[str, Any] = {
            "market_favorable": None,
            "regime": "UNKNOWN",
            "reasons": ["market data has not been loaded"],
        }
        self.results: Dict[str, Dict[str, Any]] = {}
        self.live_monitors: Dict[str, object] = {}
        self._stock_data: Dict[str, pd.DataFrame] = {}
        self._card_order: list[str] = []
        self._saved_cards: Dict[str, Dict[str, Any]] = {}
        self._dismissed_symbols: set[str] = set()
        self.on_result: Optional[Callable[[str, Dict[str, Any]], None]] = None
        self.on_live_alert: Optional[Callable[[str, object], None]] = None
        self.longbridge = LongbridgeLiveProvider(on_alert=self._handle_live_alert)
        self._daily_refresh_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="daily-candle-refresh"
        )
        self._fundamentals_refresh_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="quarterly-fundamentals-refresh"
        )
    def set_strategy(self, strategy: str) -> list[Dict[str, Any]]:
        """Switch strategy, discard cross-strategy state, and rebuild every live monitor."""
        with self._strategy_lock:
            selected = str(strategy or "").strip().upper()
            if selected not in {"MINERVINI", "WEINSTEIN"}:
                raise ValueError("strategy must be MINERVINI or WEINSTEIN")
            if selected == self.strategy:
                return self.to_ui_cards(include_waiting=True)

            symbols = list(dict.fromkeys([
                *self._card_order,
                *self.results.keys(),
                *self._saved_cards.keys(),
                *self.live_monitors.keys(),
                *self._stock_data.keys(),
            ]))
            frames = dict(self._stock_data)
            self.strategy = selected
            self.results.clear()
            self._saved_cards.clear()
            self._dismissed_symbols.clear()

            for symbol in symbols:
                frame = frames.get(symbol)
                if isinstance(frame, pd.DataFrame) and not frame.empty:
                    self._evaluate_loaded_symbol(symbol, frame)
                    result = self.results.get(symbol) or {}
                    if result.get("stage") in {"DATA_ERROR", "ANALYSIS_ERROR"}:
                        monitor = _QuoteOnlyMonitor(symbol)
                    else:
                        try:
                            monitor = _WaitingCandidateMonitor(self, symbol, frame)
                        except Exception as exc:
                            logger.exception(
                                "STRATEGY_SWITCH_MONITOR_REBUILD_FAILED | symbol=%s | strategy=%s",
                                symbol, selected,
                            )
                            monitor = _QuoteOnlyMonitor(symbol)
                            result["live_monitor_error"] = str(exc)
                else:
                    result = {
                        "symbol": symbol,
                        "strategy": selected,
                        "stage": "DATA_ERROR",
                        "setup_path": None,
                        "trend_template": None,
                        "weinstein": None,
                        "fundamentals": None,
                        "vcp": None,
                        "pullback": None,
                        "market_filter": dict(self.market_status),
                        "live_monitor_created": False,
                        "live_monitor_subscribed": False,
                        "reason": "Historical OHLCV data is unavailable; the selected strategy cannot be re-evaluated.",
                        "data_quality": _data_quality_from_frame(None),
                    }
                    self.results[symbol] = result
                    self._record_card_order(symbol)
                    monitor = _QuoteOnlyMonitor(symbol)

                self.live_monitors[symbol] = monitor
                self.longbridge.register_monitor(symbol, monitor)
                current_result = self.results.get(symbol)
                if current_result is not None:
                    current_result["strategy"] = selected
                    current_result["live_monitor_created"] = True

            subscribe_error = None
            if symbols:
                try:
                    self.longbridge.subscribe_many(symbols)
                except Exception as exc:
                    subscribe_error = str(exc)
                    logger.warning(
                        "STRATEGY_SWITCH_SUBSCRIPTION_RECONCILE_FAILED | strategy=%s | error=%s",
                        selected, exc,
                    )

            active = set(getattr(self.longbridge, "_subscribed_symbols", set()))
            for symbol in symbols:
                current_result = self.results.get(symbol)
                if current_result is None:
                    continue
                normalized = LongbridgeLiveProvider.normalize_symbol(symbol)
                current_result["live_monitor_subscribed"] = normalized in active
                if subscribe_error:
                    current_result["live_monitor_error"] = subscribe_error

            return self.to_ui_cards(include_waiting=True)

    @staticmethod
    def _canonical_symbol(symbol: str) -> str:
        return LongbridgeLiveProvider.canonical_symbol(symbol)

    def _handle_live_alert(self, symbol: str, alert_or_result: object) -> None:
        canonical = self._canonical_symbol(symbol)
        result = self.results.get(canonical)
        if result is None:
            logger.warning("LIVE_ALERT_DROPPED_NO_SCAN_RESULT | symbol=%s | alert_type=%s", canonical, type(alert_or_result).__name__)
            return
        current_strategy = str(result.get("strategy", self.strategy)).upper()
        event_strategy = (
            str(alert_or_result.get("strategy")).upper()
            if isinstance(alert_or_result, dict) and alert_or_result.get("strategy")
            else None
        )
        is_entry_alert = hasattr(alert_or_result, "to_dict")
        if current_strategy != self.strategy or (
            event_strategy is not None and event_strategy != self.strategy
        ) or (is_entry_alert and self.strategy != "MINERVINI"):
            logger.warning(
                "LIVE_ALERT_DROPPED_STALE_STRATEGY | symbol=%s | active=%s | card=%s | event=%s",
                canonical, self.strategy, current_strategy, event_strategy,
            )
            return
        logger.info("LIVE_ALERT_RECEIVED_BY_SCANNER | symbol=%s | alert_type=%s", canonical, type(alert_or_result).__name__)
        # Reaching this callback proves that a subscribed Longbridge quote
        # reached the registered monitor; do not leave the card marked pending
        # merely because the SDK's subscription list lagged the first push.
        result["live_monitor_created"] = True
        result["live_monitor_subscribed"] = True
        result.pop("live_monitor_error", None)
        if hasattr(alert_or_result, "to_dict"):
            result["latest_alert"] = alert_or_result.to_dict()
            result["latest_alert"]["price_is_live"] = True
        elif isinstance(alert_or_result, dict):
            if "stage" in alert_or_result:
                # The waiting monitor returns the complete re-evaluated
                # pipeline result on every quote. Merge it so live Trend Template,
                # Trend Template, VCP/Pullback, and setup-path changes reach
                # the card instead of updating only the quote fields.
                result.update(alert_or_result)
            elif "latest_alert" in alert_or_result:
                # Quote-only fallback has no strategy fields to merge.
                result["latest_alert"] = alert_or_result["latest_alert"]
        monitor = self.live_monitors.get(canonical)
        if monitor is not None and hasattr(monitor, "current_df"):
            self._stock_data[canonical] = monitor.current_df
        logger.info("LIVE_ALERT_STORED_BY_SCANNER | symbol=%s | last_price=%s | last_volume=%s | stop_loss=%s | entry_low=%s | entry_high=%s | target=%s | monitor_type=%s", canonical, (result.get("latest_alert") or {}).get("last_price"), (result.get("latest_alert") or {}).get("last_volume"), (result.get("latest_alert") or {}).get("stop_loss"), (result.get("latest_alert") or {}).get("entry_zone_low"), (result.get("latest_alert") or {}).get("entry_zone_high"), (result.get("latest_alert") or {}).get("target"), type(monitor).__name__ if monitor is not None else None)
        if self.on_live_alert is not None:
            try:
                self.on_live_alert(canonical, alert_or_result)
            except Exception:
                logger.exception("SCANNER_LIVE_ALERT_CALLBACK_FAILED | symbol=%s", canonical)

    def _schedule_daily_refresh(self, symbol: str):
        """Fetch completed daily candles without blocking the quote callback."""
        return self._daily_refresh_executor.submit(sync_symbol, symbol)

    def load_market_data(self) -> pd.DataFrame:
        self.index_df = sync_symbol(self.index_symbol)
        self.refresh_market_filter()
        return self.index_df

    def refresh_market_filter(self) -> Dict[str, Any]:
        from minervini_v2.analysis.market_filter import check_market_regime

        if self.index_df is None:
            self.market_status = {
                "market_favorable": None,
                "regime": "UNKNOWN",
                "breadth_available": False,
                "distribution_days": None,
                "above_50": False,
                "above_200": False,
                "aligned": False,
                "breadth": dict(self.breadth_status),
                "reasons": ["market index data is unavailable; stock setup evaluation continues"],
            }
        else:
            try:
                self.market_status = check_market_regime(
                    self.index_df,
                    breadth_pct=self.breadth_pct,
                )
            except Exception as exc:
                # Market context is warning-only. An unexpected diagnostic
                # failure must never prevent a stock's own strategy analysis.
                logger.exception("MARKET_FILTER_DIAGNOSTIC_FAILED")
                self.market_status = {
                    "market_favorable": None,
                    "regime": "UNKNOWN",
                    "breadth_available": False,
                    "distribution_days": None,
                    "above_50": False,
                    "above_200": False,
                    "aligned": False,
                    "breadth": dict(self.breadth_status),
                    "data_stale": bool(self.index_df.attrs.get("data_stale", False)),
                    "stale_sessions": self.index_df.attrs.get("stale_sessions", 0),
                    "data_error": str(exc),
                    "warning_only": True,
                    "reasons": [
                        "market regime diagnostic failed; stock qualification continues",
                        str(exc),
                    ],
                }
            self.market_status["breadth"] = dict(self.breadth_status)
            index_is_stale = bool(self.index_df.attrs.get("data_stale", False))
            self.market_status["data_stale"] = index_is_stale
            self.market_status["stale_sessions"] = self.index_df.attrs.get("stale_sessions", 0)
            if index_is_stale:
                self.market_status["market_favorable"] = None
                self.market_status["regime"] = "UNKNOWN"
                reasons = list(self.market_status.get("reasons") or [])
                reasons.append(
                    "market index candles are stale; regime is warning-only until fresh data arrives"
                )
                self.market_status["reasons"] = reasons

        for result in self.results.values():
            result["market_filter"] = dict(self.market_status)
        for card in self._saved_cards.values():
            card["market_filter"] = dict(self.market_status)
        return dict(self.market_status)

    def _record_card_order(self, canonical: str) -> None:
        # Diagnostic mode: every manually searched symbol gets a card, even
        # when it fails a strategy gate or its data/analysis is incomplete.
        if canonical not in self._dismissed_symbols and canonical not in self._card_order:
            self._card_order.append(canonical)

    def dismiss_card(self, symbol: str) -> None:
        canonical = self._canonical_symbol(symbol)
        self._dismissed_symbols.add(canonical)
        if canonical in self.live_monitors:
            self.stop_live_monitoring(canonical)
        self._saved_cards.pop(canonical, None)
        self.results.pop(canonical, None)
        self._stock_data.pop(canonical, None)
        if canonical in self._card_order:
            self._card_order.remove(canonical)

    def _evaluate_loaded_symbol(self, symbol: str, stock_df: pd.DataFrame) -> Dict[str, Any]:
        lock = getattr(self, "_strategy_lock", None)
        if lock is None:
            return self._evaluate_loaded_symbol_locked(symbol, stock_df)
        with lock:
            return self._evaluate_loaded_symbol_locked(symbol, stock_df)

    def _evaluate_loaded_symbol_locked(self, symbol: str, stock_df: pd.DataFrame) -> Dict[str, Any]:
        canonical = self._canonical_symbol(symbol)
        self._stock_data[canonical] = stock_df
        started_at = time.perf_counter()
        logger.info("SCAN_SYMBOL_ANALYSIS_START | symbol=%s | bars=%d | first_bar=%s | last_bar=%s", canonical, len(stock_df), stock_df.index.min() if not stock_df.empty else None, stock_df.index.max() if not stock_df.empty else None)
        try:
            result = evaluate_stock(
                symbol=canonical,
                stock_df=stock_df,
                index_df=self.index_df,
                breadth_pct=self.breadth_pct,
                # This input contains completed historical daily candles only.
                # Live-session restrictions are applied later by the quote
                # monitor, which knows when its current bar is partial.
                market_session="CLOSED",
                allow_completed_signal_confirmation=True,
                strategy=self.strategy,
                market_context_override=self.market_status,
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
                "strategy": self.strategy,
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
        result["data_quality"] = _data_quality_from_frame(stock_df)
        self.results[canonical] = result
        self._record_card_order(canonical)
        trend_template_result = result.get("trend_template") or {}
        vcp = result.get("vcp") or {}
        pullback = result.get("pullback") or {}
        logger.info(
            "SCAN_SYMBOL_ANALYSIS_RESULT | symbol=%s | stage=%s | setup_path=%s | trend_template_passed=%s | trend_template_score=%s | vcp_state=%s | vcp_passed=%s | pullback_active=%s | reason=%s | price=%s | bars=%d | elapsed_seconds=%.3f",
            canonical, result.get("stage"), result.get("setup_path"), trend_template_result.get("passed"), trend_template_result.get("score", trend_template_result.get("score_text")),
            vcp.get("pattern_state"), vcp.get("passed"), pullback.get("pullback_active"), result.get("reason"),
            (trend_template_result.get("metrics") or {}).get("price"), len(stock_df), time.perf_counter() - started_at,
        )
        logger.info("SCAN_SYMBOL_ANALYSIS_DETAILS | symbol=%s | trend_template=%s | vcp=%s | pullback=%s | market_filter=%s", canonical, repr(trend_template_result)[:1800], repr(vcp)[:1800], repr(pullback)[:1800], repr(result.get("market_filter"))[:800])
        if self.on_result is not None:
            try:
                self.on_result(canonical, result)
            except Exception:
                logger.exception("SCANNER_RESULT_CALLBACK_FAILED | symbol=%s", canonical)
        return result

    def scan_symbol(self, symbol: str, *, refresh_market: bool = True) -> Dict[str, Any]:
        canonical = self._canonical_symbol(symbol)
        # A fresh manual search is an explicit request to show this symbol
        # again, even if the user dismissed its previous card.
        self._dismissed_symbols.discard(canonical)
        if refresh_market:
            try:
                # CandleStore returns a cache hit when the index is current,
                # and refreshes it when a new completed session is available.
                self.load_market_data()
            except Exception as market_exc:
                # Market context is warning-only; an index-data outage must
                # not block the stock's own analysis. Retain the last snapshot.
                logger.warning(
                    "MARKET_FILTER_DATA_REFRESH_FAILED | symbol=%s | error=%s",
                    canonical,
                    market_exc,
                )
                if self.index_df is None:
                    self.refresh_market_filter()
                else:
                    self.market_status["market_favorable"] = None
                    self.market_status["regime"] = "UNKNOWN"
                    self.market_status["data_stale"] = True
                    reasons = list(self.market_status.get("reasons") or [])
                    reasons.append("market index refresh failed; using the last available snapshot")
                    self.market_status["reasons"] = reasons
        try:
            stock_df = sync_symbol(canonical)
        except Exception as exc:
            # A historical-provider outage does not revoke the user's request
            # for live market data. Keep an existing quote subscription; if
            # there is none, start_live_monitoring will install a quote-only
            # monitor that does not depend on Yahoo candles.
            logger.error(
                "خطأ في جلب بيانات السهم | الموقع: MinerviniScanner.scan_symbol | الرمز: %s | السبب: %s\n%s",
                canonical,
                exc,
                traceback.format_exc(),
            )
            result = {
                "symbol": canonical,
                "strategy": self.strategy,
                "stage": "DATA_ERROR",
                "setup_path": None,
                "trend_template": None,
                "vcp": None,
                "pullback": None,
                "market_filter": dict(self.market_status),
                "live_monitor_created": False,
                "live_monitor_subscribed": (
                    LongbridgeLiveProvider.normalize_symbol(canonical)
                    in self.longbridge._subscribed_symbols
                ),
                "reason": str(exc),
                "data_quality": _data_quality_from_frame(self._stock_data.get(canonical)),
            }
            self.results[canonical] = result
            self._record_card_order(canonical)
            return result
        if self._explicit_breadth_pct:
            self.breadth_pct = self._explicit_breadth_value
            self.breadth_status = {"available": True, "reason": None}
            self.refresh_market_filter()
        elif not self.breadth_status.get("available"):
            self.breadth_status = {"available": False, "reason": "not calculated in manual single-symbol mode"}
            self.breadth_pct = None
            self.refresh_market_filter()
        return self._evaluate_loaded_symbol(canonical, stock_df)

    def start_live_monitoring(self, symbol: str, subscribe: bool = True) -> bool:
        canonical = self._canonical_symbol(symbol)
        result = self.results.get(canonical)
        if result is None:
            raise ValueError(f"{canonical} has not been scanned")

        # Rebuild the model monitor from the newest completed history on every
        # explicit manual search. If Yahoo is unavailable, quote-only monitoring
        # still subscribes and updates the visible diagnostic card.
        stock_df = self._stock_data.get(canonical)
        existing_monitor = self.live_monitors.get(canonical)
        if result.get("stage") in {"DATA_ERROR", "ANALYSIS_ERROR"}:
            # A failed repeat Yahoo fetch must not downgrade an already-running
            # history-backed monitor to quote-only mode. Keep recalculating from
            # its last known completed candles while the live quote stream runs.
            if (
                isinstance(existing_monitor, _WaitingCandidateMonitor)
                and not existing_monitor.base_df.empty
            ):
                monitor = existing_monitor
            else:
                monitor = _QuoteOnlyMonitor(canonical)
        elif stock_df is None:
            try:
                stock_df = sync_symbol(canonical)
                self._stock_data[canonical] = stock_df
            except Exception:
                logger.exception(
                    "SCANNER_QUOTE_ONLY_MONITOR_FALLBACK | symbol=%s",
                    canonical,
                )
                monitor = _QuoteOnlyMonitor(canonical)
            else:
                monitor = _WaitingCandidateMonitor(self, canonical, stock_df)
        else:
            monitor = _WaitingCandidateMonitor(self, canonical, stock_df)

        self.live_monitors[canonical] = monitor
        self.longbridge.register_monitor(canonical, monitor)
        result["live_monitor_created"] = True
        result["live_monitor_subscribed"] = False
        if not subscribe:
            return False

        # Synchronize all currently registered monitors through one shared
        # QuoteContext. subscribe_many sends only newly pending symbols, so
        # already-subscribed cards are never subscribed twice.
        symbols_to_subscribe = list(self.live_monitors.keys())
        logger.info(
            "SCANNER_LONGBRIDGE_BULK_SUBSCRIBE_BEGIN | requested=%d | symbols=%s",
            len(symbols_to_subscribe), ",".join(symbols_to_subscribe),
        )
        accepted = set(self.longbridge.subscribe_many(symbols_to_subscribe))
        for monitored_symbol in symbols_to_subscribe:
            monitored_result = self.results.get(monitored_symbol)
            if monitored_result is None:
                continue
            is_subscribed = monitored_symbol in accepted
            monitored_result["live_monitor_subscribed"] = is_subscribed
            if is_subscribed:
                monitored_result.pop("live_monitor_error", None)
            else:
                monitored_result["live_monitor_error"] = (
                    "Longbridge did not confirm this symbol in the accepted subscription set."
                )
        subscribed = canonical in accepted
        if not subscribed:
            result["live_monitor_error"] = "Longbridge did not accept the symbol subscription."
            logger.error(
                "SCANNER_LONGBRIDGE_SUBSCRIBE_NOT_ACCEPTED | symbol=%s | requested=%s | accepted=%s",
                canonical, ",".join(symbols_to_subscribe), ",".join(sorted(accepted)),
            )
        else:
            result.pop("live_monitor_error", None)
            logger.info(
                "SCANNER_LONGBRIDGE_SUBSCRIBE_CONFIRMED | symbol=%s | accepted_total=%d",
                canonical, len(accepted),
            )
        return subscribed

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
        if stage in {"DATA_ERROR", "ANALYSIS_ERROR"}:
            # Never hide the requested symbol when its provider or analysis
            # fails. Preserve a previous card as stale when possible;
            # otherwise show an explicit diagnostic error card.
            latest_alert = item.get("latest_alert") or {}
            latest_alert_price_is_live = bool(
                latest_alert.get("price_is_live", latest_alert.get("last_price") is not None)
            )
            live_volume_available = bool(
                latest_alert.get("volume_is_live", latest_alert.get("last_volume") is not None)
            ) and latest_alert_price_is_live
            quality = item.get("data_quality") or {}
            data_stale = bool(quality.get("data_stale"))
            stale_sessions = int(quality.get("stale_sessions") or 0)
            freshness_message = (
                f"تحذير: الشموع التاريخية متأخرة {stale_sessions} جلسة تداول."
                if data_stale else None
            )
            saved = self._saved_cards.get(canonical)
            if saved is not None:
                stale_card = dict(saved)
                stale_card.update({
                    "price": (
                        latest_alert.get("last_price")
                        if latest_alert_price_is_live
                        else stale_card.get("reference_price")
                    ),
                    "volume": (
                        latest_alert.get("last_volume")
                        if live_volume_available else stale_card.get("reference_volume")
                    ),
                    "price_is_live": latest_alert_price_is_live,
                    "volume_is_live": live_volume_available and latest_alert.get("last_volume") is not None,
                    "stage": "STALE_DATA",
                    "confirmed": False,
                    "diagnostic_only": True,
                    # Preserve the previous path only as historical context.
                    # A stale/error snapshot must never retain green gate flags.
                    "setup_path": None,
                    "retained_setup_path": (
                        saved.get("setup_path") or saved.get("retained_setup_path")
                    ),
                    "retained_setup_reason": (
                        "هذه نتيجة سابقة محفوظة للرجوع فقط؛ تعذر تحديث البيانات "
                        "ولذلك لا تُعد مؤهلة حالياً."
                    ),
                    "weinstein_evaluated": False,
                    "weinstein_stage": "UNAVAILABLE",
                    "weinstein_label": "غير متاح — تعذر تحديث البيانات",
                    "weinstein_confirmed": False,
                    "weinstein_classification_status": "UNAVAILABLE",
                    "weinstein_results": {},
                    "trend_template_ok": False,
                    "trend_template_evaluated": False,
                    "trend_template_status": "UNAVAILABLE",
                    "trend_template_label": "غير متاح — تعذر تحديث البيانات",
                    "trend_template_conditions": {},
                    "trend_template_metrics": {},
                    "fundamentals_ok": False,
                    "fundamentals_evaluated": False,
                    "fundamentals_conditions": {},
                    "vcp_ok": False,
                    "vcp_evaluated": False,
                    "vcp_label": "نتيجة سابقة محفوظة — غير مؤكدة حالياً",
                    "vcp_conditions": {},
                    "pullback_ok": False,
                    "pullback_evaluated": False,
                    "pullback_label": "نتيجة سابقة محفوظة — غير مؤكدة حالياً",
                    "pullback_diagnostics": {},
                    "valid_plan": False,
                    "stop_loss": None,
                    "entry_zone_low": None,
                    "entry_zone_high": None,
                    "target": None,
                    "target_2": None,
                    "target_3": None,
                    "risk_pct": None,
                    "plan_status": "STALE_DATA",
                    "status_label": "خطأ في البيانات",
                    "ready_title": "تعذر إكمال التحليل",
                    "ready_subtitle": item.get("reason") or "تعذر جلب البيانات أو تحليلها.",
                    "data_stale": data_stale,
                    "data_stale_sessions": stale_sessions,
                    "data_freshness_message": freshness_message,
                    "live_monitor_active": bool(item.get("live_monitor_subscribed")),
                    "live_quote_received": latest_alert_price_is_live,
                    "live_monitor_created": bool(item.get("live_monitor_created")),
                    "live_monitor_subscribed": bool(item.get("live_monitor_subscribed")),
                    "live_monitor_error": item.get("live_monitor_error"),
                })
                return stale_card
            reference_df = self._stock_data.get(canonical)
            reference_price = (
                float(reference_df["close"].iloc[-1])
                if reference_df is not None and not reference_df.empty else None
            )
            reference_volume = (
                float(reference_df["volume"].iloc[-1])
                if reference_df is not None and not reference_df.empty else None
            )
            return {
                "symbol": canonical,
                "strategy": self.strategy,
                "stage": stage,
                "setup_path": None,
                "price": latest_alert.get("last_price") if latest_alert_price_is_live else reference_price,
                "volume": latest_alert.get("last_volume") if live_volume_available else reference_volume,
                "price_is_live": latest_alert_price_is_live,
                "volume_is_live": live_volume_available,
                "live_monitor_created": bool(item.get("live_monitor_created")),
                "live_monitor_subscribed": bool(item.get("live_monitor_subscribed")),
                "live_monitor_active": bool(item.get("live_monitor_subscribed")),
                "live_quote_received": latest_alert_price_is_live,
                "data_stale": data_stale,
                "data_stale_sessions": stale_sessions,
                "data_freshness_message": freshness_message,
                "live_monitor_error": item.get("live_monitor_error"),
                "confirmed": False,
                "diagnostic_only": True,
                "status_label": "خطأ في البيانات",
                "ready_title": "تعذر إكمال التحليل",
                "ready_subtitle": item.get("reason") or "تعذر جلب البيانات أو تحليلها.",
                "trend_template_ok": False,
                "vcp_ok": False,
                "pullback_ok": False,
                "weinstein_evaluated": False,
                "weinstein_stage": "UNAVAILABLE",
                "weinstein_label": "بيانات Weinstein غير متاحة",
                "weinstein_confirmed": False,
                "weinstein_results": {},
                "trend_label": "غير متاح",
                "vcp_label": "غير متاح",
                "pullback_label": "غير متاح",
                "stop_loss": None,
                "entry_zone_low": None,
                "entry_zone_high": None,
                "target": None,
                "target_2": None,
                "target_3": None,
            }
        # Card visibility is independent of qualification. A manually searched
        # symbol remains visible for diagnostics and receives live quote updates
        # even when Weinstein Stage 1, the Trend Template, or later conditions fail.
        if not include_waiting and stage != "READY_FOR_LIVE_MONITORING":
            return None

        df = self._stock_data.get(canonical)
        monitor = self.live_monitors.get(canonical)
        reference_df = getattr(monitor, "historical_df", None) if monitor is not None else None
        if reference_df is None:
            reference_df = df
        latest_alert = item.get("latest_alert") or {}
        latest_alert_price_is_live = bool(
            latest_alert.get("price_is_live", latest_alert.get("last_price") is not None)
        )
        trend_template = item.get("trend_template") or {}
        weinstein = item.get("weinstein") or {}
        vcp = item.get("vcp") or {}
        pullback = item.get("pullback") or {}

        price = latest_alert.get("last_price") if latest_alert_price_is_live else None
        live_volume_available = bool(
            latest_alert.get("volume_is_live", latest_alert.get("last_volume") is not None)
        ) and latest_alert_price_is_live
        volume = latest_alert.get("last_volume") if live_volume_available else None
        reference_price = None
        reference_volume = None

        # Keep the most recent completed daily candle as an explicit fallback.
        # The browser may discard persisted live-quote fields after reload, but
        # it must never lose the last-session close/volume shown while markets
        # are closed or before a fresh Longbridge quote arrives.
        if reference_df is not None and not reference_df.empty and "close" in reference_df.columns:
            close_series = pd.to_numeric(reference_df["close"], errors="coerce").dropna()
            if len(close_series) >= 1:
                reference_price = float(close_series.iloc[-1])
                if price is None:
                    price = reference_price
            if "volume" in reference_df.columns:
                vol_series = pd.to_numeric(reference_df["volume"], errors="coerce").dropna()
                if len(vol_series) >= 1:
                    reference_volume = float(vol_series.iloc[-1])
                    if volume is None:
                        volume = reference_volume

        if price is None and not latest_alert and (trend_template.get("metrics") or {}).get("price") is not None:
            price = float((trend_template.get("metrics") or {})["price"])

        alert_preview = item.get("entry_preview")
        entry_kwargs = _build_entry_kwargs(item)
        if (
            df is not None
            and not df.empty
            and not latest_alert
            and alert_preview is None
            and entry_kwargs
            and not item.get("entry_preview_calculated", False)
        ):
            try:
                alert_obj = calculate_entry_alert(
                    df=df,
                    symbol=canonical,
                    **entry_kwargs,
                )
                alert_preview = alert_obj.to_dict()
                item["entry_preview"] = alert_preview
            except Exception:
                alert_preview = None
            finally:
                item["entry_preview_calculated"] = True

        alert_data = latest_alert or alert_preview or {}
        retained_setup_path = item.get("retained_setup_path")
        setup_gates_passed = bool(
            item.get("strategy", self.strategy) == "MINERVINI"
            and trend_template.get("passed") is True
            and (item.get("fundamentals") or {}).get("passed") is True
        )
        candidate_paths = {
            candidate.get("path")
            for candidate in (item.get("setup_candidates") or [])
            if isinstance(candidate, dict)
        }
        vcp_ok = bool(
            setup_gates_passed
            and (
                item.get("setup_path") == "VCP_PATH"
                or retained_setup_path == "VCP_PATH"
                or "VCP_PATH" in candidate_paths
            )
        )
        pullback_confirmed = bool(
            setup_gates_passed
            and (
                item.get("setup_path") == "PULLBACK_PATH"
                or retained_setup_path == "PULLBACK_PATH"
                or "PULLBACK_PATH" in candidate_paths
            )
        )
        pullback_ok = pullback_confirmed
        is_ready = stage == "READY_FOR_LIVE_MONITORING"
        live_monitor_created = bool(item.get("live_monitor_created"))
        live_monitor_active = bool(item.get("live_monitor_subscribed"))
        live_quote_received = latest_alert_price_is_live
        quality = item.get("data_quality") or {}
        data_stale = bool(quality.get("data_stale"))
        stale_sessions = int(quality.get("stale_sessions") or 0)
        freshness_message = (
            f"تحذير: الشموع التاريخية متأخرة {stale_sessions} جلسة تداول."
            if data_stale else None
        )

        card_payload = {
            "symbol": canonical,
            "stage": stage,
            "strategy": item.get("strategy", self.strategy),
            "setup_path": item.get("setup_path") if is_ready else None,
            "market_filter": dict(item.get("market_filter") or self.market_status),
            # Strategy-specific diagnostics are shown without cross-strategy gating.
            "weinstein_evaluated": bool(weinstein.get("available")),
            "weinstein_stage": weinstein.get("stage", "UNAVAILABLE"),
            "weinstein_label": weinstein.get("label", "بيانات Weinstein غير متاحة"),
            "weinstein_confirmed": bool(weinstein.get("is_confirmed")),
            "weinstein_classification_status": weinstein.get("classification_status", "UNAVAILABLE"),
            "weinstein_top_stage_fit_ratio": weinstein.get("top_stage_fit_ratio_diagnostic_only"),
            "weinstein_reason": weinstein.get("reason"),
            "fundamentals_evaluated": bool((item.get("fundamentals") or {}).get("available")),
            "fundamentals_ok": bool((item.get("fundamentals") or {}).get("passed")),
            "fundamentals_status": (item.get("fundamentals") or {}).get("status"),
            "fundamentals_label": (
                "نمو EPS مؤكد ✓" if (item.get("fundamentals") or {}).get("passed") is True
                else "لم يتم الفحص — المراحل السابقة لم تجتز" if (item.get("fundamentals") or {}).get("status") == "NOT_REACHED"
                else "بيانات الأساسيات غير متاحة" if (item.get("fundamentals") or {}).get("available") is not True
                else "نمو EPS دون العتبة"
            ),
            "fundamentals_reason": (item.get("fundamentals") or {}).get("reason"),
            "fundamentals_conditions": (item.get("fundamentals") or {}).get("conditions") or {},
            "fundamentals_metrics": (item.get("fundamentals") or {}).get("metrics") or {},
            "weinstein_weekly_bars": weinstein.get("completed_weekly_bars"),
            "weinstein_as_of_week": weinstein.get("as_of_week"),
            "weinstein_results": weinstein.get("stage_results") or {},
            "retained_setup_path": retained_setup_path,
            "retained_setup_reason": item.get("retained_setup_reason"),
            "price": price,
            "volume": volume,
            "price_is_live": latest_alert_price_is_live,
            "volume_is_live": live_volume_available,
            "reference_price": reference_price,
            "reference_volume": reference_volume,
            "confirmed": bool(is_ready),
            "diagnostic_only": bool(
                item.get("diagnostic_only")
                or stage in {"TREND_TEMPLATE_FAILED", "FUNDAMENTALS_FAILED", "FUNDAMENTALS_UNAVAILABLE"}
            ),
            "status_label": _card_status_label(
                stage, is_ready, live_monitor_created,
                live_monitor_active, live_quote_received,
                weinstein.get("stage"),
            ),
            "live_monitor_active": live_monitor_active,
            "live_quote_received": live_quote_received,
            "data_stale": data_stale,
            "data_stale_sessions": stale_sessions,
            "data_freshness_message": freshness_message,
            "live_monitor_created": live_monitor_created,
            "live_monitor_subscribed": live_monitor_active,
            "live_monitor_error": item.get("live_monitor_error"),
            "trend_template_status": trend_template.get("status"),
            "trend_template_ok": trend_template.get("passed") is True,
            "trend_template_evaluated": (trend_template.get("score") is not None or trend_template.get("status") == "INSUFFICIENT_DATA"),
            "trend_template_label": (
                "اجتاز Trend Template ✓" if trend_template.get("passed") is True
                else "لم يتم التشغيل" if item.get("strategy", self.strategy) == "WEINSTEIN"
                else "بيانات غير كافية لتصنيف Trend Template" if trend_template.get("status") == "INSUFFICIENT_DATA"
                else "شروط Trend Template السبعة غير مكتملة"
            ),
            "trend_template_reason": trend_template.get("reason"),
            "trend_template_conditions": trend_template.get("conditions") or {},
            "trend_template_metrics": trend_template.get("metrics") or {},
            "trend_template_proxy_thresholds": trend_template.get("proxy_thresholds") or {},
            "trend_template_transition_evidence": trend_template.get("metrics") or {},
            "vcp_ok": vcp_ok,
            "vcp_evaluated": bool(vcp.get("evaluated", vcp.get("pattern_state") != "NOT_REACHED")),
            "vcp_label": (
                "اختراق مؤكد ✓" if vcp_ok else
                "نموذج VCP مرصود — بانتظار اجتياز المراحل السابقة" if vcp.get("is_vcp") else
                (
                    "السعر تجاوز Pivot — بانتظار الجلسة النظامية"
                    if not (vcp.get("breakout") or {}).get("evaluated")
                    else "السعر تجاوز Pivot — بانتظار تأكيد الحجم"
                )
                if (
                    (vcp.get("breakout") or {}).get("close_above_pivot")
                    and not (vcp.get("breakout") or {}).get("confirmed")
                )
                else {
                    "VCP_WAITING_BREAKOUT": "نموذج الانكماش مكتمل — بانتظار الاختراق",
                    "VCP_FORMING": "نموذج الانكماش قيد التكوين",
                    "NO_VCP_DETECTED": "لم يظهر نموذج انكماش مكتمل",
                    "INSUFFICIENT_DATA_OR_INVALID": "بيانات غير كافية",
                }.get(vcp.get("pattern_state"), "تعذر التقييم" if vcp.get("diagnostic_error") else "لم يتحقق")
            ),
            "vcp_reason": vcp.get("reason"),
            "vcp_conditions": vcp.get("conditions") or {},
            "pullback_ok": pullback_ok,
            "pullback_evaluated": bool(pullback.get("evaluated", pullback.get("status") != "NOT_REACHED")),
            "pullback_label": (
                "إشارة ارتداد مؤكدة ✓" if pullback_ok
                else "إشارة ارتداد لحظية — بانتظار إغلاق الشمعة" if pullback.get("resume_candidate")
                else "إشارة Pullback مرصودة — بانتظار اجتياز المراحل السابقة" if pullback.get("resume_signal")
                else "تراجع نشط" if pullback.get("pullback_active")
                else "لم يتم التشغيل — المراحل السابقة لم تجتز" if pullback.get("status") == "NOT_REACHED"
                else "تعذر التقييم" if pullback.get("diagnostic_error")
                else "لم يتحقق"
            ),
            "pullback_reason": pullback.get("resume_reason"),
            "pullback_diagnostics": {
                key: pullback.get(key)
                for key in (
                    "pullback_active",
                    "near_ma",
                    "support_tested",
                    "pullback_volume_contraction",
                    "resume_volume_expansion",
                    "resume_signal",
                )
                if key in pullback
            },
            "ready_for_entry": False,
            "ready_title": (
                "جاهز للمراقبة اللحظية" if is_ready
                else "نتيجة تشخيصية — غير مؤهل حالياً"
                if stage == "TREND_TEMPLATE_FAILED"
                else "التحليل مستمر"
            ),
            "ready_subtitle": (
                "تم تأكيد مسار الإعداد؛ تتم متابعة إشارات الدخول."
                if is_ready
                else (item.get("reason") or "اكتمل التحليل الأولي؛ راجع نتائج الفلاتر.")
            ),
            **_card_trade_plan_fields(alert_data),
        }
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

    def stop_live_monitoring(self, symbol: str) -> bool:
        canonical = self._canonical_symbol(symbol)
        self.longbridge.unregister_monitor(canonical)
        self.live_monitors.pop(canonical, None)
        unsubscribe_error = None
        try:
            self.longbridge.unsubscribe(canonical)
        except Exception as exc:
            unsubscribe_error = str(exc)
            logger.warning(
                "LONGBRIDGE_UNSUBSCRIBE_FAILED | symbol=%s | error=%s",
                canonical,
                exc,
            )

        result = self.results.get(canonical)
        if result is not None:
            result["live_monitor_created"] = False
            still_subscribed = (
                LongbridgeLiveProvider.normalize_symbol(canonical)
                in self.longbridge._subscribed_symbols
            )
            result["live_monitor_subscribed"] = still_subscribed
            if unsubscribe_error:
                result["live_monitor_error"] = unsubscribe_error
            else:
                result.pop("live_monitor_error", None)

        return unsubscribe_error is None

    def close(self) -> None:
        self.longbridge.close()
        self.live_monitors.clear()
        self._daily_refresh_executor.shutdown(wait=False, cancel_futures=True)
        self._fundamentals_refresh_executor.shutdown(wait=False, cancel_futures=True)
