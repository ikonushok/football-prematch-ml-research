"""Synthetic employer layout and notebook entrypoint test."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from src.final_solution import OUTPUT, validate_output
from src.count_metrics import TARGETS

ROOT=Path(__file__).resolve().parents[1]


class FinalTest(unittest.TestCase):
    def test_schema(self):
        frame=pd.DataFrame([[1,1.,2.,3.,4.],[2,1.,2.,3.,4.]],columns=OUTPUT)
        ids=frame.match_id.copy()
        validate_output(frame,ids)
        for bad in (frame.iloc[:1],frame.assign(match_id=1),frame.astype({"match_id":"float64"}),
                    frame.assign(home_goals=-1),frame.assign(away_goals=np.inf),frame.assign(home_corners=np.nan)):
            with self.assertRaises(ValueError):
                validate_output(bad,ids)

    def test_pipeline(self):
        rng=np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(ROOT/"src",root/"src",ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(ROOT/"configs",root/"configs")
            for spring,n in [(False,480),(True,12)]:
                folder=root/"data"/("spring" if spring else "")
                folder.mkdir(parents=True,exist_ok=True)
                start="2026-03-01" if spring else "2025-01-01"
                idx=np.arange(n,dtype="int32")
                x=pd.DataFrame(dict(match_id=idx+1000*spring,league_id=1,season_id=1,
                                    home_team_id=idx%8,away_team_id=(idx+3)%8,
                                    kickoff_utc=pd.Timestamp(start)+pd.to_timedelta(idx//2,unit="D")))
                for t in TARGETS:
                    x[t]=rng.poisson(2,n)
                for field in ("xg","shots","sot","poss","bigc"):
                    for side in ("h","a"):
                        x[field+"_"+side]=rng.integers(1,10,n)
                x.to_parquet(folder/"open_matches.parquet",index=False)
                x.iloc[::2].to_parquet(folder/"core_matches.parquet",index=False)
                pd.DataFrame(dict(match_id=x.match_id,event="event1",
                                  event_time=x.kickoff_utc+pd.Timedelta(minutes=30))).to_parquet(folder/"feed1_events.parquet")
            from src.final_solution import solve,write_predictions
            predictions,expected=solve(root)
            write_predictions(predictions,expected,root/"predictions_spring.parquet")
            result=pd.read_parquet(root/"predictions_spring.parquet")
            validate_output(result,x.iloc[::2].match_id)
            # Change both matches in the final simultaneous batch. Their results
            # must not influence their own forecasts or any earlier prediction.
            x.loc[x.kickoff_utc==x.kickoff_utc.max(),[*TARGETS,"xg_a","shots_h"]]=999
            x.to_parquet(folder/"open_matches.parquet",index=False)
            changed,_=solve(root)
            pd.testing.assert_frame_equal(result,changed,check_exact=True)
            (folder/"feed1_events.parquet").unlink()
            absent,_=solve(root)
            validate_output(absent,expected)
            backup,_=solve(root,reserve=True)
            validate_output(backup,expected)

    def test_event_units(self):
        from src.event_inventory import scan_events
        from src.final_solution import event_matrix
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"events.parquet"
            cutoff=pd.Timestamp("2025-01-01 03:00")
            d=pd.DataFrame({"match_id":[5],"availability_time":[cutoff]})
            d["availability_time"]=d.availability_time.astype("datetime64[us]")
            times=pd.date_range(cutoff-pd.Timedelta(milliseconds=1),periods=3,freq="ms",tz="UTC").as_unit("ms")
            pd.DataFrame(dict(match_id=5,event="event7",side="home",seq=1,period=1,
                              zone="zone1",event_time=times,clock_time=times)).to_parquet(path)
            matrix,audit=scan_events(path,d)
            self.assertEqual(audit["after_gate"],2)
            self.assertEqual(matrix.sum(),1)
            self.assertEqual(event_matrix([path],d).sum(),1)
