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


def current_trading_week_is_complete(value: Optional[datetime] = None) -> bool:
    """Return whether the current W-FRI bucket contains all trading sessions.

    A week is complete after its final scheduled trading session closes. This
    also handles exchange holidays and early closes, rather than assuming that
    every Friday is a regular 16:00 ET session.
    """
    current = value or now_et()
    if current.tzinfo is None:
        current = current.replace(tzinfo=ET)
    else:
        current = current.astimezone(ET)

    current_date = current.date()
    week_friday = current_date + timedelta(days=4 - current_date.weekday())

    if is_trading_day(current_date) and current.time() < regular_close_time(current_date):
        return False

    next_date = current_date + timedelta(days=1)
    while next_date <= week_friday:
        if is_trading_day(next_date):
            return False
        next_date += timedelta(days=1)
    return True


TRADING_WEEKDAYS = frozenset({0, 1, 2, 3, 4})


def is_weekday(value: date) -> bool:
    return value.weekday() in TRADING_WEEKDAYS


def _observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (occurrence - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    weekday_correction = (32 + 2 * e + 2 * i - h - k) % 7
    correction_factor = (a + 11 * h + 22 * weekday_correction) // 451
    month = (h + weekday_correction - 7 * correction_factor + 114) // 31
    day = ((h + weekday_correction - 7 * correction_factor + 114) % 31) + 1
    return date(year, month, day)


def holidays_for_year(year: int) -> dict[date, str]:
    new_year = date(year, 1, 1)
    if new_year.weekday() == 6:
        new_year += timedelta(days=1)
    elif new_year.weekday() == 5:
        # NYSE does not observe New Year's Day when January 1 falls on
        # Saturday (unless the exchange announces a special exception).
        new_year = None

    independence = _observed(date(year, 7, 4))
    holidays = {
        _nth_weekday(year, 1, 0, 3): "Martin Luther King, Jr. Day",
        _nth_weekday(year, 2, 0, 3): "Presidents' Day (Washington's Birthday)",
        _easter_sunday(year) - timedelta(days=2): "Good Friday",
        _last_weekday(year, 5, 0): "Memorial Day",
        _observed(date(year, 6, 19)): "Juneteenth National Independence Day",
        independence: "Independence Day",
        _nth_weekday(year, 9, 0, 1): "Labor Day",
        _nth_weekday(year, 11, 3, 4): "Thanksgiving Day",
        _observed(date(year, 12, 25)): "Christmas Day",
    }
    if new_year is not None:
        holidays[new_year] = "New Year's Day"
    if year < 2022:
        holidays.pop(_observed(date(year, 6, 19)), None)
    return holidays


def early_closes_for_year(year: int) -> dict[date, time]:
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    july_fourth = date(year, 7, 4)
    # NYSE schedules a July 3 early close only when July 3 is a
    # trading day (July 4 falls Tuesday through Friday). When July 4
    # falls Monday, Saturday, or Sunday, no July 3 early close applies.
    independence_early_close = (
        date(year, 7, 3)
        if july_fourth.weekday() in {1, 2, 3, 4}
        else None
    )

    days = {
        date(year, 12, 24),
        thanksgiving + timedelta(days=1),
    }
    if independence_early_close is not None:
        days.add(independence_early_close)
    return {
        day: time(13, 0)
        for day in days
        if day.weekday() < 5 and day not in holidays_for_year(year)
    }


def is_holiday(value: date) -> bool:
    return value in holidays_for_year(value.year)


def is_early_close(value: date) -> bool:
    return value in early_closes_for_year(value.year)


def is_trading_day(value: date) -> bool:
    return is_weekday(value) and not is_holiday(value)


def regular_close_time(value: date) -> time:
    return early_closes_for_year(value.year).get(value, time(16, 0))


PRE_MARKET_OPEN = time(4, 0)
PRE_MARKET_CLOSE = time(9, 30)
REGULAR_OPEN = time(9, 30)
AFTER_HOURS_CLOSE = time(20, 0)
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

    if current_time >= AFTER_HOURS_CLOSE:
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

    after_hours_close = time(17, 0) if is_early_close(current_date) else AFTER_HOURS_CLOSE
    if close_time <= current_time < after_hours_close:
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


def last_trading_day_of_week(value: date) -> date | None:
    """Return the final scheduled NYSE session in the date's Monday-Friday week."""
    monday = value - timedelta(days=value.weekday())
    for offset in range(4, -1, -1):
        candidate = monday + timedelta(days=offset)
        if is_trading_day(candidate):
            return candidate
    return None


def previous_trading_day(value: date) -> date:
    candidate = value - timedelta(days=1)

    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)

    return candidate
