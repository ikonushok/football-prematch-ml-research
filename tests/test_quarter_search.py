import unittest
import numpy as np
import pandas as pd

from src.quarter_search import TARGETS, fit_grid, inner_ids, select


class QuarterSearchTest(unittest.TestCase):
    def test_inner_month_release(self):
        dates = pd.to_datetime(["2024-12-01 00:00", "2025-01-02 00:00",
                                "2025-02-28 21:00","2025-02-28 20:59","2025-02-01 00:00"])
        h = pd.DataFrame(dict(kickoff_utc=dates, availability_time=dates+pd.Timedelta(hours=3),
                              is_core_match=[True,True,True,True,False]))
        months = inner_ids(h, pd.Timestamp("2025-03-01"))
        self.assertEqual([list(m) for m in months], [[0],[1],[3]])

    def test_grid_and_refit(self):
        rng = np.random.default_rng(42)
        h = pd.DataFrame(rng.poisson(3,(100,4)), columns=TARGETS)
        h["availability_time"] = pd.date_range("2024-01-01", periods=len(h))
        data = pd.DataFrame(rng.normal(size=(100,4)))
        inputs = dict(goals=data, corners=data)
        cfg = dict(hist=[[4,5,1]],learning_rate=.05,iterations=[5,120],glm=[.01,.1])
        args = (inputs,h,h.availability_time.iloc[70],h.index[70:],cfg,float("inf"))
        grid = fit_grid(*args)
        self.assertEqual(len(grid), 4)
        choice,scores = select(grid,h[list(TARGETS)],[h.index[i:i+10] for i in (70,80,90)])
        self.assertEqual(scores["hist_0_120"],[1,1,1])
        fixed = fit_grid(*args,chosen=choice)
        for n,p in fixed.items():
            np.testing.assert_allclose(grid[n],p)
        with self.assertRaises(TimeoutError):
            fit_grid(*args[:-1],-1)
