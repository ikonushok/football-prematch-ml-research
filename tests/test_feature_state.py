import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.availability import attach_fixed_result_availability
from src.feature_state import AvailabilityError, FeatureState
from src.experiment_selection import compare_to_baseline
from src.league_baseline import predict_league_priors, predict_shrunk_team_rates
from src.poisson_glm import default_feature_columns, exponential_time_weights, fit_poisson_models, predict_poisson_models
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.event_profiles import aggregate_completed_events, build_lagged_event_profiles, select_event_codes
from src.negative_binomial import fit_negative_binomial_models, predict_negative_binomial_models
from src.temporal_features import build_frozen_evaluation_features, build_point_in_time_features


def match(match_id, kickoff, home, away, hg=1, ag=0, hc=4, ac=3, available=None):
    return {
        "match_id": match_id,
        "kickoff_utc": kickoff,
        "home_team_id": home,
        "away_team_id": away,
        "home_goals_90": hg,
        "away_goals_90": ag,
        "home_corners_90": hc,
        "away_corners_90": ac,
        "availability_time": available or "2025-01-01 14:00:00",
    }


class TestFeatureState(unittest.TestCase):
    def setUp(self):
        self.first = pd.DataFrame([match(1, "2025-01-01 12:00:00", 10, 20)])
        self.as_of = "2025-01-01 15:00:00"

    def test_current_target_cannot_change_its_snapshot(self):
        state = FeatureState()
        current = pd.DataFrame([match(2, "2025-01-02 12:00:00", 10, 30, hg=0, ag=7)])
        changed = current.copy()
        changed.loc[0, ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]] = [9, 9, 9, 9]
        pd.testing.assert_frame_equal(state.snapshot_batch(current), state.snapshot_batch(changed))

    def test_past_available_result_changes_only_later_snapshot(self):
        state = FeatureState()
        later = pd.DataFrame([match(2, "2025-01-02 12:00:00", 10, 30)])
        before = state.snapshot_batch(later)
        state.update(self.first, as_of=self.as_of)
        after = state.snapshot_batch(later)
        self.assertEqual(before.loc[0, "home_history_matches"], 0)
        self.assertEqual(after.loc[0, "home_history_matches"], 1)
        self.assertEqual(after.loc[0, "home_goals_for_mean"], 1.0)

    def test_equal_kickoff_batch_is_order_invariant_before_update(self):
        state = FeatureState()
        batch = pd.DataFrame([
            match(2, "2025-01-02 12:00:00", 10, 30),
            match(3, "2025-01-02 12:00:00", 30, 40),
        ])
        forward = state.snapshot_batch(batch).sort_values("match_id").reset_index(drop=True)
        reverse = state.snapshot_batch(batch.iloc[::-1]).sort_values("match_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(forward, reverse)
        self.assertTrue((forward["home_history_matches"] == 0).all())
        self.assertTrue((forward["away_history_matches"] == 0).all())

    def test_rejects_result_available_at_or_after_as_of(self):
        state = FeatureState()
        with self.assertRaises(AvailabilityError):
            state.update(self.first, as_of="2025-01-01 14:00:00")

    def test_rejects_result_available_at_kickoff(self):
        state = FeatureState()
        bad = self.first.copy()
        bad.loc[0, "availability_time"] = "2025-01-01 12:00:00"
        with self.assertRaises(AvailabilityError):
            state.update(bad, as_of=self.as_of)

    def test_update_is_row_order_invariant(self):
        rows = pd.DataFrame([
            match(1, "2025-01-01 12:00:00", 10, 20),
            match(2, "2025-01-01 13:00:00", 30, 40, hg=2, ag=2, hc=5, ac=6),
        ])
        first, second = FeatureState(), FeatureState()
        first.update(rows, as_of="2025-01-01 16:00:00")
        second.update(rows.iloc[::-1], as_of="2025-01-01 16:00:00")
        next_batch = pd.DataFrame([match(3, "2025-01-02 12:00:00", 10, 30)])
        pd.testing.assert_frame_equal(first.snapshot_batch(next_batch), second.snapshot_batch(next_batch))

    def test_rejects_duplicate_match_update(self):
        state = FeatureState()
        state.update(self.first, as_of=self.as_of)
        with self.assertRaises(ValueError):
            state.update(self.first, as_of="2025-01-02 15:00:00")

    def test_fixed_3_hour_policy_is_explicit_and_non_overwriting(self):
        source = self.first.drop(columns="availability_time")
        actual = attach_fixed_result_availability(source)
        self.assertEqual(
            actual.loc[0, "availability_time"],
            pd.Timestamp("2025-01-01 15:00:00"),
        )
        with self.assertRaises(ValueError):
            attach_fixed_result_availability(actual)

    def test_chronological_processor_waits_for_strict_availability(self):
        matches = pd.DataFrame([
            match(1, "2025-01-01 12:00:00", 10, 20, available="2025-01-02 12:00:00"),
            match(2, "2025-01-02 12:00:00", 10, 30, available="2025-01-03 12:00:00"),
            match(3, "2025-01-02 12:01:00", 10, 40, available="2025-01-03 12:01:00"),
        ])
        actual = build_point_in_time_features(matches).set_index("match_id")
        self.assertEqual(actual.loc[1, "home_history_matches"], 0)
        self.assertEqual(actual.loc[2, "home_history_matches"], 0)
        self.assertEqual(actual.loc[3, "home_history_matches"], 1)

    def test_chronological_processor_is_input_order_invariant(self):
        matches = pd.DataFrame([
            match(1, "2025-01-01 12:00:00", 10, 20, available="2025-01-01 14:00:00"),
            match(2, "2025-01-01 16:00:00", 10, 30, available="2025-01-01 18:00:00"),
        ])
        forward = build_point_in_time_features(matches)
        reverse = build_point_in_time_features(matches.iloc[::-1])
        pd.testing.assert_frame_equal(forward, reverse)

    def test_league_prior_then_global_cold_start_fallback(self):
        state = FeatureState()
        history = self.first.assign(league_id=7)
        state.update(history, as_of=self.as_of)
        same_league = pd.DataFrame([match(2, "2025-01-02 12:00:00", 30, 40)]).assign(league_id=7)
        new_league = pd.DataFrame([match(3, "2025-01-02 12:00:00", 50, 60)]).assign(league_id=8)
        same = state.snapshot_batch(same_league)
        other = state.snapshot_batch(new_league)
        self.assertEqual(same.loc[0, "home_history_matches"], 0)
        self.assertEqual(same.loc[0, "league_home_goals_90_mean"], 1.0)
        self.assertEqual(same.loc[0, "home_goals_90_prior"], 1.0)
        self.assertTrue(pd.isna(other.loc[0, "league_home_goals_90_mean"]))
        self.assertEqual(other.loc[0, "home_goals_90_prior"], 1.0)

    def test_e001_predictor_uses_only_point_in_time_priors(self):
        state = FeatureState()
        state.update(self.first.assign(league_id=7), as_of=self.as_of)
        future = pd.DataFrame([match(2, "2025-01-02 12:00:00", 30, 40)]).assign(league_id=7)
        features = state.snapshot_batch(future)
        actual = predict_league_priors(features)
        self.assertEqual(actual.loc[2, "home_goals_90"], 1.0)
        self.assertEqual(actual.loc[2, "away_goals_90"], 0.0)
        self.assertEqual(actual.loc[2, "home_corners_90"], 4.0)
        self.assertEqual(actual.loc[2, "away_corners_90"], 3.0)

    def test_missing_target_updates_other_target_states_only(self):
        state = FeatureState()
        partial = self.first.copy()
        partial.loc[0, ["home_corners_90", "away_corners_90"]] = float("nan")
        state.update(partial, as_of=self.as_of)
        next_match = pd.DataFrame([match(2, "2025-01-02 12:00:00", 10, 30)])
        features = state.snapshot_batch(next_match)
        self.assertEqual(features.loc[0, "home_goals_for_n"], 1)
        self.assertEqual(features.loc[0, "home_goals_for_mean"], 1.0)
        self.assertEqual(features.loc[0, "home_corners_for_n"], 0)
        self.assertTrue(pd.isna(features.loc[0, "home_corners_for_mean"]))

    def test_all_missing_targets_do_not_change_state(self):
        state = FeatureState()
        missing = self.first.copy()
        missing.loc[0, ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]] = float("nan")
        state.update(missing, as_of=self.as_of)
        next_match = pd.DataFrame([match(2, "2025-01-02 12:00:00", 10, 30)])
        features = state.snapshot_batch(next_match)
        self.assertEqual(features.loc[0, "home_history_matches"], 0)
        self.assertEqual(features.loc[0, "home_goals_for_n"], 0)

    def test_venue_history_does_not_mix_home_and_away_matches(self):
        state = FeatureState()
        state.update(self.first, as_of=self.as_of)  # team 10 played at home
        future = pd.DataFrame([match(2, "2025-01-02 12:00:00", 30, 10)])
        features = state.snapshot_batch(future)
        self.assertEqual(features.loc[0, "away_goals_for_n"], 1)
        self.assertEqual(features.loc[0, "away_venue_goals_for_n"], 0)
        self.assertTrue(pd.isna(features.loc[0, "away_venue_goals_for_mean"]))

    def test_poisson_glm_accepts_fold_local_time_weights(self):
        columns = default_feature_columns(include_venue=True)
        features = pd.DataFrame({"match_id": range(12)})
        for index, column in enumerate(columns):
            features[column] = np.arange(12, dtype=float) + index + 1
        targets = pd.DataFrame({target: (np.arange(12) + offset) % 4 for offset, target in enumerate(("home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"))}, index=features["match_id"])
        weights = pd.Series(np.linspace(0.5, 1.0, 12), index=features["match_id"])
        models, fitted_columns = fit_poisson_models(features, targets, alpha=0.1, sample_weight=weights)
        prediction = predict_poisson_models(models, features, feature_columns=fitted_columns)
        self.assertTrue(np.isfinite(prediction.to_numpy()).all())

    def test_time_decay_weights_are_fold_local_and_monotonic(self):
        kickoff = pd.Series(pd.to_datetime(["2025-01-01", "2025-02-01"]))
        actual = exponential_time_weights(kickoff, cutoff="2025-03-01", half_life_days=30)
        self.assertTrue((actual > 0).all())
        self.assertLess(actual.iloc[0], actual.iloc[1])

    def test_e002_shrinks_team_attack_and_defence_to_prior(self):
        features = pd.DataFrame({
            "match_id": [1],
            "home_goals_90_prior": [2.0], "away_goals_90_prior": [1.0],
            "home_corners_90_prior": [6.0], "away_corners_90_prior": [4.0],
            "home_goals_for_sum": [10.0], "home_goals_for_n": [2],
            "away_goals_against_sum": [1.0], "away_goals_against_n": [2],
            "away_goals_for_sum": [2.0], "away_goals_for_n": [2],
            "home_goals_against_sum": [8.0], "home_goals_against_n": [2],
            "home_corners_for_sum": [20.0], "home_corners_for_n": [2],
            "away_corners_against_sum": [6.0], "away_corners_against_n": [2],
            "away_corners_for_sum": [10.0], "away_corners_for_n": [2],
            "home_corners_against_sum": [18.0], "home_corners_against_n": [2],
        })
        actual = predict_shrunk_team_rates(features, shrinkage=2.0)
        self.assertEqual(actual.loc[1, "home_goals_90"], 2.375)
        self.assertEqual(actual.loc[1, "away_goals_90"], 1.75)
        self.assertEqual(actual.loc[1, "home_corners_90"], 6.25)
        self.assertEqual(actual.loc[1, "away_corners_90"], 5.5)

    def test_selection_rejects_large_single_metric_regression(self):
        baseline = {"F1": {"MAE_a": {"value": 1.0}}, "F2": {"MAE_a": {"value": 1.0}}, "F3": {"MAE_a": {"value": 1.0}}}
        candidate = {"F1": {"MAE_a": {"value": 0.9}}, "F2": {"MAE_a": {"value": 0.9}}, "F3": {"MAE_a": {"value": 1.2}}}
        actual = compare_to_baseline(candidate, baseline)
        self.assertFalse(actual["accepted"])
        self.assertEqual(len(actual["materially_worse"]), 1)

    def test_poisson_glm_uses_fold_local_features_and_four_targets(self):
        columns = default_feature_columns()
        features = pd.DataFrame({"match_id": range(12)})
        for index, column in enumerate(columns):
            features[column] = np.arange(12, dtype=float) + index + 1
        features.loc[0, "home_goals_for_mean"] = np.nan
        targets = pd.DataFrame({target: (np.arange(12) + offset) % 4 for offset, target in enumerate(("home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"))}, index=features["match_id"])
        models, fitted_columns = fit_poisson_models(features, targets, alpha=0.1)
        prediction = predict_poisson_models(models, features, feature_columns=fitted_columns)
        self.assertEqual(tuple(prediction.columns), ("home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"))
        self.assertTrue(np.isfinite(prediction.to_numpy()).all())
        self.assertTrue((prediction.to_numpy() >= 0).all())

    def test_poisson_gbdt_uses_fold_local_features_and_four_targets(self):
        columns = default_gbdt_feature_columns()
        features = pd.DataFrame({"match_id": range(20)})
        for index, column in enumerate(columns):
            features[column] = np.arange(20, dtype=float) + index + 1
        features.loc[0, "home_goals_for_mean"] = np.nan
        targets = pd.DataFrame({target: (np.arange(20) + offset) % 4 for offset, target in enumerate(("home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"))}, index=features["match_id"])
        models, fitted_columns = fit_poisson_gbdt_models(features, targets, feature_columns=columns, learning_rate=0.1, max_iter=5, max_leaf_nodes=3, min_samples_leaf=2, l2_regularization=1.0)
        prediction = predict_poisson_gbdt_models(models, features, feature_columns=fitted_columns)
        self.assertEqual(tuple(prediction.columns), ("home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"))
        self.assertTrue(np.isfinite(prediction.to_numpy()).all())
        self.assertTrue((prediction.to_numpy() >= 0).all())

    def test_event_profiles_use_only_prior_available_match_events(self):
        matches = pd.DataFrame([
            {"match_id": 1, "kickoff_utc": "2025-01-01 12:00:00", "availability_time": "2025-01-01 15:00:00", "home_team_id": 10, "away_team_id": 20},
            {"match_id": 2, "kickoff_utc": "2025-01-01 12:00:00", "availability_time": "2025-01-01 15:00:00", "home_team_id": 10, "away_team_id": 30},
            {"match_id": 3, "kickoff_utc": "2025-01-02 12:00:00", "availability_time": "2025-01-02 15:00:00", "home_team_id": 10, "away_team_id": 40},
        ])
        counts = pd.DataFrame({"match_id": [1, 1, 2], "event": ["event_a", "event_b", "event_a"], "count": [4, 2, 8]})
        codes = select_event_codes(counts, pd.Index([1]), min_train_matches=1, max_codes=1)
        self.assertEqual(codes, ["event_a"])
        features = build_lagged_event_profiles(matches, counts, codes).set_index("match_id")
        self.assertTrue(pd.isna(features.loc[1, "home_feed1_event_a_prior_mean"]))
        self.assertTrue(pd.isna(features.loc[2, "home_feed1_event_a_prior_mean"]))
        self.assertEqual(features.loc[3, "home_feed1_event_a_prior_mean"], 6.0)

    def test_event_aggregation_filters_after_availability_time(self):
        matches = pd.DataFrame({"match_id": [1, 2], "availability_time": ["2025-01-01 15:00:00+00:00", "2025-01-01 15:00:00+00:00"]})
        events = pa.table({"match_id": [1, 1, 2, 3], "event": ["event_a", "event_a", "event_b", "event_c"], "event_time": pd.to_datetime(["2025-01-01 14:00:00+00:00", "2025-01-01 16:00:00+00:00", "2025-01-01 13:00:00+00:00", "2025-01-01 13:00:00+00:00"], utc=True)})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.parquet"
            pq.write_table(events, path)
            counts, audit = aggregate_completed_events(str(path), matches, batch_size=2)
        self.assertEqual(audit, {"scanned_events": 4, "retained_events": 2})
        self.assertEqual(counts.sort_values(["match_id", "event"]).to_dict("records"), [{"match_id": 1, "event": "event_a", "count": 1}, {"match_id": 2, "event": "event_b", "count": 1}])

    def test_negative_binomial_corner_models_return_valid_predictions(self):
        columns = default_gbdt_feature_columns()
        features = pd.DataFrame({"match_id": range(30)})
        for index, column in enumerate(columns):
            features[column] = np.arange(30, dtype=float) + index + 1
        targets = pd.DataFrame({"home_corners_90": np.arange(30) % 8, "away_corners_90": (np.arange(30) + 2) % 7}, index=features["match_id"])
        bundle, fitted = fit_negative_binomial_models(features, targets, feature_columns=columns, alpha=0.1, l2_regularization=1.0, max_iter=10)
        prediction = predict_negative_binomial_models(bundle, features, feature_columns=fitted)
        self.assertEqual(tuple(prediction.columns), ("home_corners_90", "away_corners_90"))
        self.assertTrue(np.isfinite(prediction.to_numpy()).all())
        self.assertTrue((prediction.to_numpy() >= 0).all())

    def test_frozen_evaluation_features_do_not_update_between_matches(self):
        history = pd.DataFrame([match(1, "2025-01-01 12:00:00", 10, 20, available="2025-01-01 14:00:00")])
        evaluation = pd.DataFrame([match(2, "2025-01-02 12:00:00", 10, 30), match(3, "2025-01-03 12:00:00", 10, 40)])
        frozen = build_frozen_evaluation_features(pd.concat([history, evaluation], ignore_index=True), evaluation, cutoff="2025-01-02 00:00:00")
        self.assertEqual(frozen.loc[frozen["match_id"] == 2, "home_history_matches"].item(), 1)
        self.assertEqual(frozen.loc[frozen["match_id"] == 3, "home_history_matches"].item(), 1)


if __name__ == "__main__":
    unittest.main()
