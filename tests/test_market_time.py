import unittest
from datetime import date

from minervini_v2.data.market_time import holidays_for_year, is_holiday


class ObservedNewYearHolidayTests(unittest.TestCase):
    def test_saturday_new_year_is_observed_on_prior_friday(self):
        observed = date(2021, 12, 31)
        self.assertEqual(
            holidays_for_year(2022).get(observed),
            "New Year's Day",
        )
        self.assertTrue(is_holiday(observed))

    def test_sunday_new_year_is_observed_on_monday(self):
        observed = date(2023, 1, 2)
        self.assertEqual(
            holidays_for_year(2023).get(observed),
            "New Year's Day",
        )
        self.assertTrue(is_holiday(observed))


if __name__ == "__main__":
    unittest.main()
