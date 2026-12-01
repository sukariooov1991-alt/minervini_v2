import unittest

import pandas as pd

from minervini_v2.analysis.entry_alerts import _detect_nearest_resistance


class NearestResistanceTests(unittest.TestCase):
    def test_lookback_includes_all_prior_bars_but_excludes_current_bar(self):
        # The resistance is on the oldest of the 60 prior bars. It must not
        # be dropped by an off-by-one slice, and today's high is not a
        # historical resistance candidate.
        highs = [15.0] + [9.0] * 59 + [19.0]
        frame = pd.DataFrame({"high": highs})

        resistance = _detect_nearest_resistance(
            df=frame,
            entry_price=10.0,
            target=20.0,
            lookback=60,
        )

        self.assertEqual(resistance, 15.0)


if __name__ == "__main__":
    unittest.main()
