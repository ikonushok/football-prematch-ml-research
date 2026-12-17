import unittest

import pandas as pd

from src.canonical_matches import build_canonical_matches


def open_rows():
    return pd.DataFrame(
        {
            "match_id": [10, 11],
            "kickoff_utc": ["2025-01-01 12:00:00", "2025-01-02 12:00:00"],
            "league_id": [1, 1],
            "season_id": [2.0, 2.0],
            "round": [3.0, 4.0],
            "home_team_id": [100, 101],
            "away_team_id": [200, 201],
            "home_goals_90": [1.0, 2.0],
        }
    )


class TestCanonicalMatches(unittest.TestCase):
    def test_open_is_single_source_and_core_is_membership_only(self):
        core = open_rows().iloc[[0]].copy()
        core.loc[:, "home_goals_90"] = 99.0
        actual = build_canonical_matches(open_rows(), core)
        self.assertEqual(actual.loc[actual.match_id.eq(10), "home_goals_90"].item(), 1.0)
        self.assertEqual(actual["is_core_match"].tolist(), [True, False])

    def test_rejects_unknown_core_id(self):
        core = open_rows().iloc[[0]].copy()
        core.loc[:, "match_id"] = 99
        with self.assertRaises(ValueError):
            build_canonical_matches(open_rows(), core)

    def test_rejects_duplicate_open_id(self):
        duplicate = pd.concat([open_rows(), open_rows().iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            build_canonical_matches(duplicate, open_rows().iloc[[0]])

    def test_rejects_structural_conflict(self):
        core = open_rows().iloc[[0]].copy()
        core.loc[:, "home_team_id"] = 999
        with self.assertRaises(ValueError):
            build_canonical_matches(open_rows(), core)


if __name__ == "__main__":
    unittest.main()
