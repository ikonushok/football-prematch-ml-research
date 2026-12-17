import unittest
import numpy as np
import pandas as pd
from src.structural_poisson import StructuralPoisson, fit_structural_counts, predict_structural_counts


class TestStructuralPoisson(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"match_id": [1,2,3,4], "home_team_id": [1,2,1,3],
            "away_team_id": [2,3,3,1], "league_id": [5]*4, "season_id": [8]*4,
            "home_goals_90": [3,1,2,0], "away_goals_90": [1,0,1,2],
            "home_corners_90": [6,4,5,np.nan], "away_corners_90": [3,5,4,2]})

    def test_fit_predict_unknown_and_missing(self):
        data = self.fixture()
        models = fit_structural_counts(data)
        query = data.iloc[:1].copy()
        query["home_team_id"] = 999
        query["league_id"] = 999
        query["season_id"] = 999
        p = predict_structural_counts(models, query)
        self.assertTrue(np.isfinite(p.to_numpy()).all())
        self.assertTrue((p.to_numpy() > 0).all())
        self.assertEqual(len(p.columns), 4)

    def test_predictions_ignore_query_targets(self):
        data = self.fixture()
        model = StructuralPoisson().fit(data, family="goals")
        a = model.predict(data)
        data["home_goals_90"] = 100
        pd.testing.assert_frame_equal(a, model.predict(data))
