import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from src.event_spatiotemporal import parse_minute, scan_spatiotemporal, match_blocks, lagged_numeric


class TestEventSpatiotemporal(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse_minute(pd.Series(["01:02","99:59","1:65",None])).tolist(), [62,5999,-1,-1])

    def test_ties_gate_and_chunk_boundary(self):
        t = pd.Timestamp("2025-01-01", tz="UTC")
        m = pd.DataFrame({"match_id":[1,2], "kickoff_utc":[t,t+pd.Timedelta(days=1)],
            "availability_time":[t+pd.Timedelta(hours=3),t+pd.Timedelta(days=1,hours=3)],
            "home_team_id":[10,10],"away_team_id":[20,30]})
        e = pd.DataFrame({"match_id":[1,1,1,1,2], "event":["event1"]*5,
            "minute":["00:00","00:00","00:10","00:20","00:00"],
            "zone":["zone1","zone2","zone2","zone1","zone1"],
            "event_time":[t,t,t+pd.Timedelta(seconds=10),t+pd.Timedelta(hours=3),t+pd.Timedelta(days=1)]})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"events.parquet"
            pq.write_table(pa.Table.from_pandas(e), p)
            mats, s, audit = scan_spatiotemporal(p,m,spatial=True,batch_size=2)
        self.assertEqual(audit["retained"],4)
        self.assertEqual(s[0,6],0)  # tied zone group is ambiguous
        self.assertEqual(s[0,2],1)
        b=match_blocks(mats,s,[1],spatial=True,zones=[1,2],interaction_codes=[1])
        self.assertEqual(b["zone"].shape[1],4)
        lag=lagged_numeric(m,b["time"],[str(i) for i in range(b["time"].shape[1])])
        self.assertTrue(lag.loc[1].isna().all())
        self.assertTrue(lag.loc[2].notna().any())

    def test_partitioned_noncontiguous(self):
        from src.event_spatiotemporal import scan_partitioned
        t = pd.Timestamp("2025-01-01", tz="UTC")
        m = pd.DataFrame({"match_id":[1,2], "kickoff_utc":[t,t], "availability_time":[t+pd.Timedelta(hours=3)]*2})
        e = pd.DataFrame({"match_id":[1,2,1], "event":["event1"]*3, "minute":["00:00"]*3,
            "zone":["zone1"]*3, "event_time":[t,t,t+pd.Timedelta(seconds=10)]})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"events.parquet"
            pq.write_table(pa.Table.from_pandas(e),p)
            mats, s, audit=scan_partitioned(p,m,spatial=True,batch_size=2,buckets=2,temp_dir=tmp)
        self.assertEqual(audit["complete_matches"],2)
        self.assertEqual(s[0,2],1)
        self.assertEqual(mats[0][0,7],2)
