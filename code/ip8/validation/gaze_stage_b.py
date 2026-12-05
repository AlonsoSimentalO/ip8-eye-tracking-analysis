"""Reconcile Stage B cohort keys, blocked validation and training-only K scales."""

import argparse

import numpy as np
import pandas as pd

from ip8.analysis.gaze_metrics_stage_b import BOUNDS, FLAGS, K, KEY, KEYS, base
from ip8.cli import root_path
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import finish_run, new_run, sha256


def verify(root, release):
    run = load_json(release / 'run.json')
    assert run['status'] == 'complete'
    cfg = load_json(release / 'protocol.json')
    sources = load_json(release / 'sources.json')
    for base_path, inventory in [(root, sources), (release, run['outputs'])]:
        for file, digest in inventory.items():
            if sha256(base_path / file) != digest:
                raise ValueError(f'Checksum mismatch: {file}')

    def table(name):
        return pd.read_parquet(release / (name + '.parquet'))

    ledgers = {study: table(study + '_analytical_ledger') for study in ['ismini', 'rebecca']}
    assert all(not frame.duplicated(KEYS).any() for frame in ledgers.values())
    assert all(np.isfinite(frame.loc[frame[flag], feature]).all()
               for study, frame in ledgers.items() for feature, flag in FLAGS.items() if flag in frame)
    assert K not in ledgers['ismini']
    folds = table('fold_assignments')
    scales = table('k_fold_scales')
    scale_cols = ['duration_ms_mean', 'amplitude_deg_mean', 'duration_ms_sd', 'amplitude_deg_sd']
    pairs = pd.read_parquet(root / cfg['rebecca_events'] / 'rebecca_candidate_k_pairs.parquet',
                            columns=['episode', 'policy', 'person_alias', 'duration_ms', 'amplitude_deg'])
    predictions = table('held_out_predictions')
    summary = table('prediction_summary')
    independent_scales = 0
    reproduced_predictions = 0
    for result in summary.itertuples():
        identity = {'study': result.study, 'feature': result.feature, 'policy': result.policy,
                    'endpoint': result.endpoint, 'cohort': result.cohort}
        subset = predictions.loc[(predictions[list(identity)] == pd.Series(identity)).all(axis=1)]
        registry = ledgers[result.study]
        flag = FLAGS[result.feature]
        sample = registry[registry.policy.eq(result.policy) & registry[flag]].copy()
        if result.cohort == 'common_policy':
            other = registry[registry.policy.ne(result.policy) & registry[flag]]
            sample = sample[sample[KEY].isin(other[KEY])]
        sample = sample.sort_values(['person_alias', KEY]).set_index(KEY)
        assert sample.index.is_unique and len(sample) == result.episodes
        assert set(subset[KEY]) == set(sample.index)
        assert not subset.duplicated([KEY, 'repeat']).any()
        assert len(subset) == len(sample) * len(cfg['seeds'])
        np.testing.assert_array_equal(subset[result.endpoint], subset[KEY].map(sample[result.endpoint]))
        fold_table = folds[folds.study.eq(result.study)].drop(columns='study')
        check = subset.merge(fold_table, on=['person_alias', 'repeat'], validate='many_to_one')
        np.testing.assert_array_equal(check.fold_x, check.fold_y)
        diff = subset[['baseline', 'with_gaze']].subtract(subset[result.endpoint], axis=0).abs()
        baseline, gaze = diff.groupby(subset.person_alias).mean().mean()
        np.testing.assert_allclose([baseline, gaze, baseline-gaze], [result.baseline_mae, result.gaze_mae, result.mae_gain],
                                   rtol=0, atol=1e-10)
        if result.feature != K:
            continue
        entries = scales.loc[(scales[list(identity)] == pd.Series(identity)).all(axis=1)]
        for (repeat, fold), test_rows in subset.groupby(['repeat', 'fold']):
            reference = entries[entries.repeat.eq(repeat) & entries.fold.eq(fold)]
            assert len(reference) == 1
            test_people = test_rows.person_alias.unique()
            test = sample.person_alias.isin(test_people).to_numpy()
            # The complement is determined by person, independently of episode order.
            train = sample[~test]
            training_pairs = pairs[pairs.episode.isin(train.index) & pairs.policy.eq(result.policy)]
            values = training_pairs[['duration_ms', 'amplitude_deg']].to_numpy()
            assert len(values) == reference.training_pairs.iloc[0]
            assert not training_pairs.person_alias.isin(test_people).any()
            means, sd = np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
            np.testing.assert_allclose(reference[scale_cols].to_numpy()[0], np.r_[means, sd], rtol=1e-10)
            k = ((sample.mean_paired_fixation_duration_ms - means[0]) / sd[0]
                 - (sample.mean_amplitude_deg - means[1]) / sd[1])
            controls = base(sample, 'rebecca', K, cfg).drop(columns='Intercept').to_numpy()
            x = np.column_stack([controls, k])
            center, scale = x[~test].mean(axis=0), x[~test].std(axis=0)
            keep = scale > 1e-12
            x = (x[:, keep] - center[keep]) / scale[keep]
            y = train[result.endpoint].to_numpy(float)
            # Independent SVD solution to the standardized ridge system.
            u, s, vt = np.linalg.svd(x[~test], full_matrices=False)
            beta = vt.T @ ((s / (s * s + cfg['ridge_penalty'])) * (u.T @ (y - y.mean())))
            values = np.clip(y.mean() + x[test] @ beta, *BOUNDS[result.endpoint])
            np.testing.assert_allclose(pd.Series(values, index=sample.index[test]).reindex(test_rows[KEY]),
                                       test_rows.with_gaze, rtol=0, atol=1e-9)
            independent_scales += 1
            reproduced_predictions += len(test_rows)
    assert independent_scales == len(scales)
    return {'source_files_verified': len(sources), 'output_hashes_verified': len(run['outputs']),
            'prediction_comparisons_reconciled': len(summary), 'training_only_K_scales_reproduced': independent_scales,
            'held_out_K_predictions_reproduced': reproduced_predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = root_path()
    out = new_run(root, 'ismini+rebecca', 'verify-gaze-metrics-stage-b', args.output)
    try:
        result = verify(root, root / args.release)
        write_json(out / 'verification.json', result)
        finish_run(out, result)
    except Exception as exc:
        finish_run(out, {'error': str(exc)}, 'failed')
        raise
    print(result)


if __name__ == '__main__':
    main()
