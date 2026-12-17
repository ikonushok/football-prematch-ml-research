import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from src.event_inventory import scan_events, code_totals, lagged_profiles, support, conditional_mi


class TestEventInventory(unittest.TestCase):
    def test_gate_and_side(self):
        t = pd.date_range("2025-01-01", periods=3, tz="UTC")
        matches = pd.DataFrame({"match_id": [1,2,3], "kickoff_utc": t,
            "availability_time": t + pd.Timedelta(hours=3),
            "home_team_id": [10,20,10], "away_team_id": [20,10,30], "league_id": [1]*3})
        for side in ("home", "away"):
            for kind in ("goals", "corners"):
                matches[f"{side}_{kind}_90"] = [1.,2.,3.]
        e = pd.DataFrame({"match_id": [1,1,2,3,99], "event": ["event1"]*5,
            "side": ["home","away","home","home","home"],
            "event_time": [t[0], t[0], t[1]+pd.Timedelta(hours=3), t[2], t[0]],
            "seq": [1,2,3,4,5], "period": [None]*5, "zone": [None]*5})
        e["clock_time"] = e.event_time
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"events.parquet"
            pq.write_table(pa.Table.from_pandas(e), p)
            m, audit = scan_events(p, matches, batch_size=2)
        self.assertEqual(audit["after_gate"], 1)
        self.assertEqual(code_totals(m)[0,1], 2)
        self.assertEqual(support(m, np.array([0,1]))[1], 1)
        f = lagged_profiles(matches, m, [1], side_aware=True)
        self.assertEqual(f.loc[2, "away_own_event1"], 1)
        self.assertEqual(f.loc[2, "away_opp_event1"], 1)
        mi = conditional_mi(m, np.array([0,1]), matches)
        self.assertTrue(np.isfinite(mi).all())
