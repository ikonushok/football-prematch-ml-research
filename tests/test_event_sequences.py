import unittest
import pandas as pd
from src.event_sequences import summarize_sequences, B, select_ngrams


class TestSequences(unittest.TestCase):
    def test_ties_and_boundaries(self):
        t=pd.Timestamp("2025-01-01",tz="UTC")
        d=pd.DataFrame({"event":["event1","event2","event3","event4","event5"],
            "side":["home"]*5,"period":["a","a","a","b","b"],"seq":[None]*5,
            "event_time":[t,t,t+pd.Timedelta(seconds=1),t+pd.Timedelta(seconds=2),t+pd.Timedelta(seconds=3)]})
        mats,s=summarize_sequences(d, __import__('numpy').zeros(5,dtype=int),1)
        self.assertEqual(mats[0].sum(),1)
        self.assertEqual(mats[0][0,4*B+5],1)
        self.assertEqual(mats[1].sum(),0)
        d["seq"]=[1,2,3,4,5]
        mats,s=summarize_sequences(d,__import__('numpy').zeros(5,dtype=int),1)
        self.assertEqual(mats[0].sum(),3)
        self.assertEqual(mats[1].sum(),1)
        self.assertEqual(len(select_ngrams(mats[0],[0],min_support=1)),3)
