import unittest
import pandas as pd
from src.availability import released_labels


class ReleaseTest(unittest.TestCase):
    def test_strict_boundary_and_mutation(self):
        cutoff = pd.Timestamp("2025-03-01")
        hour = pd.Timedelta(hours=1)
        history = pd.DataFrame({"kickoff_utc": [cutoff-4*hour]*4,
                                "availability_time": [cutoff-hour, cutoff, cutoff+hour, pd.NaT]})
        labels = pd.DataFrame({"target": [2,3,4,5]}).iloc[::-1]
        before = released_labels(labels, history, cutoff)
        self.assertEqual(list(before.index), [0])
        labels.loc[[1,2,3], "target"] = 999
        pd.testing.assert_frame_equal(before, released_labels(labels, history, cutoff))
