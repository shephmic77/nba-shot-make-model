import unittest

import pandas as pd

from src.features import add_history_features


class HistoryFeatureTests(unittest.TestCase):
    def test_a_game_never_sees_its_own_results(self):
        df = pd.DataFrame({
            "PLAYER_ID": [1, 1, 1],
            "opponent_code": ["AAA", "AAA", "AAA"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "made": [1, 1, 0],
            "is_three": [0, 1, 0],
        })
        result = add_history_features(df, pd.Series([0.5, 0.5, 0.5]))

        # Both shots in the first game have no history, even though they went in.
        self.assertEqual(result.loc[0, "shooter_prior_shots"], 0)
        self.assertEqual(result.loc[1, "shooter_fg_vs_expected"], 0)
        # The next game sees exactly the two earlier shots.
        self.assertEqual(result.loc[2, "shooter_prior_shots"], 2)
        self.assertGreater(result.loc[2, "shooter_fg_vs_expected"], 0)


if __name__ == "__main__":
    unittest.main()
