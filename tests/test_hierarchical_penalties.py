import unittest
import numpy as np
import pandas as pd
from src.hierarchical_penalties import estimate_block_ridges
from src.structural_poisson import StructuralPoisson

class HierarchicalPenaltiesTest(unittest.TestCase):
    def test_training_only_and_predictions_ignore_targets(self):
        rng=np.random.default_rng(42);n=100
        d=pd.DataFrame({'match_id':np.arange(n),'home_team_id':np.arange(n)%5,'away_team_id':(np.arange(n)+1)%5,'league_id':np.arange(n)%2,'season_id':np.arange(n)%3,'home_goals_90':rng.poisson(1.5,n),'away_goals_90':rng.poisson(1,n)})
        penalties,meta=estimate_block_ridges(d,'goals')
        self.assertEqual(len(penalties),4);self.assertTrue(all(np.isfinite(v) and v>0 for v in penalties))
        model=StructuralPoisson(block_ridges=penalties).fit(d,family='goals')
        before=model.predict(d);d['home_goals_90']=999
        pd.testing.assert_frame_equal(before,model.predict(d))
        self.assertEqual(len(meta),4)
