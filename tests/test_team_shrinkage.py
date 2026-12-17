import unittest
import pandas as pd
from src.team_shrinkage import expanding_team_rates


class TestTeamShrinkage(unittest.TestCase):
    def test_smoothing_and_opponent_prior(self):
        row = {}
        for side in ("home", "away"):
            for kind in ("goals", "corners"):
                row[f"{side}_{kind}_90_prior"] = 2 if side == "home" else 4
                for direction in ("for", "against"):
                    row[f"{side}_{kind}_{direction}_sum"] = 6
                    row[f"{side}_{kind}_{direction}_n"] = 2
        rates = expanding_team_rates(pd.DataFrame([row]), shrinkage=10)
        self.assertAlmostEqual(rates.loc[0, "home_expanding_goals_for"], 26/12)
        self.assertAlmostEqual(rates.loc[0, "home_expanding_goals_against"], 46/12)
        self.assertAlmostEqual(rates.loc[0, "away_expanding_corners_against"], 26/12)
