"""
US Market Time & Holiday Reference.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Optional
from zoneinfo import ZoneInfo


ET = ZoneInfo("America/New_York")


def now_et() -> datetime:
    return datetime.now(ET)


def today_et() -> date:
    return now_et().date()


TRADING_WEEKDAYS = frozenset({0, 1, 2, 3, 4})


def is_weekday(value: date) -> bool:
    return value.weekday() in TRADING_WEEKDAYS


HOLIDAYS_2026: dict[date, str] = {
    date(2026, 1, 1): "New Year's Day",
    date(2026, 1, 19): "Martin Luther King, Jr. Day",
    date(2026, 2, 16): "Presidents' Day (Washington's Birthday)",
    date(2026, 4, 3): "Good Friday",
    date(2026, 5, 25): "Memorial Day",
    date(2026, 6, 19): "Juneteenth National Independence Day",
    date(2026, 7, 3): "Independence Day (observed)",
    date(2026, 9, 7): "Labor Day",
    date(2026, 11, 26): "Thanksgiving Day",
    date(2026, 12, 25): "Christmas Day",
}


EARLY_CLOSE_2026: dict[date, time] = {
    date(2026, 11, 27): time(13, 0),
    date(2026, 12, 24): time(13, 0),
}


def is_holiday(value: date) -> bool:
    return value in HOLIDAYS_2026


def is_early_close(value: date) -> bool:
    return value in EARLY_CLOSE_2026


def is_trading_day(value: date) -> bool:
    return is_weekday(value) and not is_holiday(value)


def regular_close_time(value: date) -> time:
    return EARLY_CLOSE_2026.get(value, time(16, 0))


PRE_MARKET_OPEN = time(4, 0)
PRE_MARKET_CLOSE = time(9, 30)
REGULAR_OPEN = time(9, 30)
AFTER_HOURS_CLOSE = time(20, 0)
MAINTENANCE_START = time(20, 0)
MAINTENANCE_END = time(21, 0)
OVERNIGHT_CLOSE = time(4, 0)


def session_for_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=ET)
    else:
        value = value.astimezone(ET)

    current_date = value.date()
    current_time = value.time()

    close_time = regular_close_time(current_date)

    if current_time >= time(20, 0):
        next_day = current_date + timedelta(days=1)
        if is_trading_day(next_day):
            if current_time < MAINTENANCE_END:
                return "MAINTENANCE"
            return "OVERNIGHT"
        return "CLOSED"

    if current_time < OVERNIGHT_CLOSE:
        return "OVERNIGHT" if is_trading_day(current_date) else "CLOSED"

    if not is_trading_day(current_date):
        return "CLOSED"

    if PRE_MARKET_OPEN <= current_time < PRE_MARKET_CLOSE:
        return "PRE_MARKET"

    if REGULAR_OPEN <= current_time < close_time:
        return "REGULAR"

    if close_time <= current_time < AFTER_HOURS_CLOSE:
        return "AFTER_HOURS"

    return "CLOSED"


def is_market_open(value: Optional[datetime] = None) -> bool:
    value = value or now_et()

    if value.tzinfo is None:
        value = value.replace(tzinfo=ET)
    else:
        value = value.astimezone(ET)

    current_date = value.date()

    if not is_trading_day(current_date):
        return False

    current_time = value.time()

    return REGULAR_OPEN <= current_time < regular_close_time(current_date)


def is_extended_session_open(value: Optional[datetime] = None) -> bool:
    value = value or now_et()

    if value.tzinfo is None:
        value = value.replace(tzinfo=ET)
    else:
        value = value.astimezone(ET)

    session = session_for_time(value)

    return session in {
        "PRE_MARKET",
        "AFTER_HOURS",
        "OVERNIGHT",
    }


def next_trading_day(value: date) -> date:
    candidate = value + timedelta(days=1)

    while not is_trading_day(candidate):
        candidate += timedelta(days=1)

    return candidate


def previous_trading_day(value: date) -> date:
    candidate = value - timedelta(days=1)

    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)

    return candidate
