import unittest
from datetime import date, datetime
from zoneinfo import ZoneInfo

from minervini_v2.data.market_time import (
    early_closes_for_year,
    holidays_for_year,
    is_early_close,
    is_holiday,
    is_trading_day,
    session_for_time,
)


ET = ZoneInfo("America/New_York")


class ObservedNewYearHolidayTests(unittest.TestCase):
    def test_saturday_new_year_is_not_observed_on_prior_friday(self):
        # NYSE's official 2022 and 2028 calendars specify no observed
        # New Year's Day holiday when January 1 falls on Saturday.
        observed = date(2021, 12, 31)
        self.assertIsNone(holidays_for_year(2022).get(observed))
        self.assertFalse(is_holiday(observed))
        self.assertTrue(is_trading_day(observed))

    def test_2028_saturday_new_year_is_not_observed(self):
        observed = date(2027, 12, 31)
        self.assertIsNone(holidays_for_year(2028).get(observed))
        self.assertFalse(is_holiday(observed))
        self.assertTrue(is_trading_day(observed))

    def test_sunday_new_year_is_observed_on_monday(self):
        observed = date(2023, 1, 2)
        self.assertEqual(
            holidays_for_year(2023).get(observed),
            "New Year's Day",
        )
        self.assertTrue(is_holiday(observed))


class EarlyCloseCalendarTests(unittest.TestCase):
    def test_day_after_thanksgiving_is_early_close(self):
        day = date(2026, 11, 27)
        self.assertTrue(is_early_close(day))
        self.assertEqual(early_closes_for_year(2026)[day].isoformat(), "13:00:00")

    def test_independence_day_early_close_when_july_fourth_is_tuesday(self):
        self.assertTrue(is_early_close(date(2028, 7, 3)))

    def test_no_independence_day_early_close_when_july_fourth_is_monday(self):
        self.assertFalse(is_early_close(date(2022, 7, 1)))

    def test_no_independence_day_early_close_when_july_fourth_is_sunday(self):
        self.assertFalse(is_early_close(date(2027, 7, 2)))

    def test_no_early_close_when_july_third_is_observed_holiday(self):
        self.assertTrue(is_holiday(date(2026, 7, 3)))
        self.assertFalse(is_early_close(date(2026, 7, 3)))
        self.assertFalse(is_early_close(date(2026, 7, 2)))


class MarketSessionTests(unittest.TestCase):
    def session(self, year, month, day, hour, minute=0):
        return session_for_time(
            datetime(year, month, day, hour, minute, tzinfo=ET)
        )

    def test_overnight_to_pre_market_transition(self):
        # Sunday evening belongs to Monday's overnight session.
        self.assertEqual(self.session(2026, 12, 6, 21), "OVERNIGHT")
        self.assertEqual(self.session(2026, 12, 7, 3, 59), "OVERNIGHT")
        self.assertEqual(self.session(2026, 12, 7, 4), "PRE_MARKET")

    def test_regular_and_after_hours_boundaries(self):
        self.assertEqual(self.session(2026, 12, 7, 9, 29), "PRE_MARKET")
        self.assertEqual(self.session(2026, 12, 7, 9, 30), "REGULAR")
        self.assertEqual(self.session(2026, 12, 7, 16), "AFTER_HOURS")
        self.assertEqual(self.session(2026, 12, 7, 20), "MAINTENANCE")
        self.assertEqual(self.session(2026, 12, 7, 21), "OVERNIGHT")

    def test_early_close_transitions_to_after_hours_at_one_pm(self):
        self.assertEqual(self.session(2026, 11, 27, 12, 59), "REGULAR")
        self.assertEqual(self.session(2026, 11, 27, 13), "AFTER_HOURS")

    def test_holiday_is_not_misreported_as_pre_market(self):
        self.assertFalse(is_trading_day(date(2026, 12, 25)))
        self.assertEqual(self.session(2026, 12, 25, 8), "CLOSED")


if __name__ == "__main__":
    unittest.main()
