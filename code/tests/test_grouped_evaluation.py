"""Regression checks for the analytical input and grouped prediction boundary."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ip8.evaluation.grouped import grouped_predictions, losses, split_participants
from ip8.io.tables import write_json
from ip8.provenance.store import sealed_file, sha256


class GroupedEvaluationContracts(unittest.TestCase):
    def test_equal_models_keep_one_pair_of_predictions_per_episode_and_repeat(self):
        people = pd.DataFrame({"person_alias": list("ABCD"), "cohort": [0, 0, 1, 1]})
        data = people.loc[people.index.repeat(2)].reset_index(drop=True)
        data = data.assign(episode=np.arange(8), response=np.arange(8, dtype=float))
        config = dict(seeds=[23, 71], fold_count=2, minimum_people=3, ridge_penalty=1,
                      bootstrap_seed=93, bootstrap_draws=50)
        assignment = split_participants(people, config, "cohort")
        base = np.arange(8, dtype=float).reshape(-1, 1)
        folds = []

        def fold_feature(train, repeat, fold):
            self.assertEqual(train.sum(), 4)
            folds.append((repeat, fold))
            return np.zeros((len(data), 1))

        paired = grouped_predictions(data, assignment, base, None, config, "episode",
                                     "response", ["cohort"], (2, 5), fold_feature)
        self.assertEqual(len(folds), 4)
        self.assertTrue(paired.groupby("episode").size().eq(2).all())
        self.assertTrue(paired.groupby(["repeat", "person_alias"]).fold.nunique().eq(1).all())
        self.assertTrue(paired.baseline.between(2, 5).all())
        self.assertTrue(paired.baseline.equals(paired.with_gaze))
        summary, _ = losses(paired, config, 2, outcome="response")
        self.assertEqual([summary["mae_gain"], summary["lower_95"], summary["upper_95"]],
                         [0.0, 0.0, 0.0])

    def test_sealed_file_rejects_incomplete_and_changed_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "features.csv"
            path.write_bytes(b"feature\n0.4\n")
            digest = sha256(path)
            manifest = folder / "run.json"
            write_json(manifest, {"status": "complete", "outputs": {"features.csv": digest}})
            self.assertEqual(sealed_file(folder, "features.csv"), (path.resolve(), digest))
            write_json(manifest, {"status": "failed", "outputs": {"features.csv": digest}})
            with self.assertRaisesRegex(ValueError, "failed verification"):
                sealed_file(folder, "features.csv")
            write_json(manifest, {"status": "complete", "outputs": {"features.csv": digest}})
            path.write_bytes(b"feature\n0.5\n")
            with self.assertRaisesRegex(ValueError, "failed verification"):
                sealed_file(folder, "features.csv")
            with self.assertRaisesRegex(ValueError, "outside its release"):
                sealed_file(folder, "../features.csv")
