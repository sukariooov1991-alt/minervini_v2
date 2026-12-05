import unittest
from datetime import date

from minervini_v2.data.market_time import (
    early_closes_for_year,
    holidays_for_year,
    is_holiday,
    is_trading_day,
    previous_trading_day,
)


class MarketCalendarTests(unittest.TestCase):
    def test_saturday_new_year_is_not_observed_on_prior_friday(self):
        prior_friday = date(2021, 12, 31)
        self.assertNotIn(prior_friday, holidays_for_year(2022))
        self.assertFalse(is_holiday(prior_friday))
        self.assertTrue(is_trading_day(prior_friday))
        self.assertEqual(previous_trading_day(date(2022, 1, 3)), prior_friday)

    def test_sunday_new_year_is_observed_on_monday(self):
        observed = date(2023, 1, 2)
        self.assertTrue(is_holiday(observed))
        self.assertFalse(is_trading_day(observed))

    def test_early_close_is_not_a_full_holiday(self):
        early_close = date(2026, 11, 27)
        self.assertIn(early_close, early_closes_for_year(2026))
        self.assertFalse(is_holiday(early_close))
        self.assertTrue(is_trading_day(early_close))


if __name__ == "__main__":
    unittest.main()
