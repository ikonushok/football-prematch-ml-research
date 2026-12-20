import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.run import demo
from src.quant import quotes, simulate, summary, load, TARGETS

class Simulation(unittest.TestCase):
    def setUp(self):
        self.d,self.q = demo()

    def play(self,**kwargs):
        return simulate(quotes(self.d,self.q,0,60),**kwargs)

    def test_accounting(self):
        r = self.play(stake=10,fee=.05)
        self.assertEqual(list(r.side),["over","over","under"])
        self.assertEqual(list(r.profit),[9.5,-10,9.5])
        stats = summary(r)
        self.assertEqual(stats["drawdown"],10)
        self.assertAlmostEqual(stats["roi"],.3)
        self.assertEqual(stats["roi_low"],summary(r)["roi_low"])

    def test_missing_outcome(self):
        self.d.loc[1,"away_goals_90"] = np.nan
        stats = summary(self.play())
        self.assertEqual((stats["selected"],stats["unsettled"],stats["turnover"]),(3,1,2))

    def test_no_bets(self):
        self.assertIsNone(summary(self.play(edge=2))["roi"])

    def test_latest_valid_only(self):
        for minutes in [-61,-1,0,1]:
            self.q = pd.concat([self.q,self.q.iloc[:1].assign(
                quote_utc=self.d.kickoff_utc[0]+pd.Timedelta(minutes=minutes),over=3.)])
        r = self.play()
        self.assertEqual(len(r),3)
        self.assertEqual(r.quote_utc.iloc[0],self.d.kickoff_utc[0]-pd.Timedelta(minutes=1))

    def test_duplicates(self):
        self.q = pd.concat([self.q,self.q])
        with self.assertRaises(ValueError):
            self.play()

    def test_half_lines_only(self):
        self.q["line"] = 2.25
        with self.assertRaises(ValueError):
            self.play()

    def test_selection_independent_of_outcome(self):
        self.q = pd.concat([self.q,self.q.assign(line=1.5)])
        r = self.play()
        self.assertEqual(r.selected.sum(),3)
        self.d["home_goals_90"] = 10
        pd.testing.assert_series_equal(r.selected,self.play().selected)

    def test_decision(self):
        with self.assertRaises(ValueError):
            quotes(self.d,self.q,1,60)
        self.d["prediction_utc"] = self.d.kickoff_utc-pd.Timedelta(minutes=1)
        with self.assertRaises(ValueError):
            quotes(self.d,self.q,1,60)

    def test_corners(self):
        self.q["market"] = "home_corners"
        self.d["home_corners"] = 5.
        self.d["home_corners_90"] = 4
        self.assertEqual(summary(self.play())["profit"],3)

    def test_custom(self):
        with TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"pred.csv",Path(tmp)/"truth.csv"
            pred = self.d[["match_id"]].assign(**{t:1 for t in TARGETS})
            pred.to_csv(a,index=False)
            truth = pred.assign(kickoff_utc=self.d.kickoff_utc)
            truth.to_csv(b,index=False)
            self.assertEqual(len(load(str(a),b)),3)
            truth.assign(kickoff_utc="2025-12-01").to_csv(b,index=False)
            with self.assertRaises(ValueError):
                load(str(a),b)
