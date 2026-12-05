"""Reconcile frozen Stage A ledgers and compare policy-sensitive measurements."""

import argparse

import numpy as np
import pandas as pd

from ip8.analysis.rebecca_rq3_phase3 import save_table, sealed
from ip8.cli import root_path
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import finish_run, new_run
from ip8.visualization.phase4 import setup


def policy_difference(frame, key, flag, metric, scale=1):
    selected = frame.loc[frame[flag], [key, 'policy', metric]]
    values = selected.pivot(index=key, columns='policy', values=metric).dropna()
    delta = (values.Flexible - values.Strict).abs() * scale
    return {'common_episodes': len(delta), 'median_absolute_difference': delta.median(),
            'p95_absolute_difference': delta.quantile(.95), 'maximum_absolute_difference': delta.max()}


def run(root, out, pupil, ismini, rebecca):
    sources = {}

    def read(folder, name):
        path, digest = sealed(root / folder, name + '.parquet')
        sources[path.relative_to(root).as_posix()] = digest
        return pd.read_parquet(path)

    shared = []
    for name, expected in [('ismini', 483), ('rebecca', 236)]:
        episodes = read(pupil, f'{name}_pupil_episodes')
        bins = read(pupil, f'{name}_pupil_bins')
        key = ['media_interval_id', 'policy']
        if len(episodes) != 2 * expected or len(bins) != 20 * expected or not bins.groupby(key).size().eq(10).all():
            raise ValueError('Pupil episode and bin counts failed')
        joined = bins.groupby(key).support.agg(['mean','min']).reset_index().merge(episodes, on=key, validate='one_to_one')
        np.testing.assert_allclose(joined['mean'], joined.pupil_support, rtol=0, atol=1e-10)
        np.testing.assert_allclose(joined['min'], joined.minimum_bin_support, rtol=0, atol=1e-10)
        if name == 'ismini':
            assert joined.age_years.isna().all() and joined.turn_recall.notna().all()
            assert bins.frame_brightness_mean.between(0,1).all()
        else:
            assert joined.age_years.notna().all() and joined.recognition_trials.eq(16).all() and joined.jrd_mean_deg.notna().all()
        shared.append({'study': name, 'metric': 'median_pupil_mm',
                       **policy_difference(episodes, 'media_interval_id', 'pupil_eligible', 'median_pupil_mm')})
    reference = read(ismini, 'historical_k_pilot_pairs')
    native = read(ismini, 'native_matched_triplets')
    assert len(reference) == 3204 and reference.person_alias.nunique() == 7
    assert len(native) < len(reference)
    reb = read(rebecca, 'rebecca_candidate_k_episodes')
    reb_pairs = read(rebecca, 'rebecca_candidate_k_pairs')
    assert len(reb) == 472 and reb.episode.nunique() == 236 and reb.age_years.notna().all()
    assert reb.recognition_trials.eq(16).all() and reb.jrd_mean_deg.notna().all()
    counts = reb_pairs.groupby(['episode','policy']).size().rename('count').reset_index().merge(
        reb[['episode','policy','complete_geometry_pairs']], on=['episode','policy'], validate='one_to_one')
    np.testing.assert_array_equal(counts['count'], counts.complete_geometry_pairs)
    for metric in ('median_amplitude_deg', 'mean_k'):
        flag = 'temporal_eligible' if metric == 'mean_k' else 'amplitude_eligible'
        shared.append({'study': 'rebecca', 'metric': metric, **policy_difference(reb, 'episode', flag, metric)})
    save_table(out, 'matched_policy_differences', pd.DataFrame(shared))

    panels = []
    for folder, stem, pairs, name in [(ismini, 'historical_k_pilot', reference, 'Ismini historical Excel pilot'),
                                      (rebecca, 'rebecca_candidate_k', reb_pairs, 'Rebecca centroid-based candidate')]:
        scales = read(folder, stem + '_scaling')
        x = pairs.merge(scales, on='policy', suffixes=('', '_reference'), validate='many_to_one')
        k = (x.duration_ms - x.duration_mean_ms) / x.duration_sd_ms - (x.amplitude_deg - x.amplitude_mean_deg) / x.amplitude_sd_deg
        np.testing.assert_allclose(k, x.k_fixed_pilot_reference, atol=1e-12, rtol=0)
        bins = read(folder, stem + '_bins')
        expected_bins = x.groupby(['episode','policy','bin']).k_fixed_pilot_reference.mean().rename('expected').reset_index()
        verified = bins[bins.pairs > 0].merge(expected_bins, on=['episode','policy','bin'], validate='one_to_one')
        assert len(verified) == len(expected_bins) and bins.pairs.sum() == len(pairs)
        np.testing.assert_allclose(verified.k_fixed, verified.expected, atol=1e-12, rtol=0)
        strict = bins.query('policy == "Strict"')
        candidates = strict.groupby('episode').agg(complete=('minimum_bin_pairs_met','all'), pairs=('pairs','sum'))
        candidates = candidates[candidates.complete]
        alias = (candidates.pairs - candidates.pairs.median()).abs().sort_index().idxmin()
        panels.append((name, alias, strict[strict.episode.eq(alias)].sort_values('bin')))
    plt, save = setup(out)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), sharex=True)
    for (name, alias, data), axes_row in zip(panels, axes):
        axes_row[0].plot(data.bin, data.k_fixed, '-o', ms=4, color='#28658a', label='Fixed technical reference')
        axes_row[0].plot(data.bin, data.k_within_episode, '--o', ms=3, color='#9c5735', label='Within-episode reference')
        axes_row[0].axhline(0, color='#b0b0b0', lw=.7)
        axes_row[0].set(title=f'{name} | K by bin', ylabel='K (standardized units)')
        axes_row[0].legend(fontsize=8)
        axes_row[1].bar(data.bin, data.pairs, color='#647583')
        axes_row[1].set(title='Complete pairs contributing to each bin', ylabel='Pairs')
        for ax in axes_row:
            ax.set(xlabel='Equal-duration bin', xticks=range(1,11))
    fig.suptitle('Stage A | Illustrative eligible sequences, one median-support example per study')
    save(fig, '01_example_k_temporal_profiles')
    write_json(out / 'sources.json', sources)
    result = {'all_pupil_episode_and_bin_counts_reconciled': True, 'K_pair_and_bin_calculations_reproduced': True,
              'figure_examples': {name: alias for name, alias, _ in panels}, 'matched_comparisons': len(shared)}
    write_json(out / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pupil','ismini','rebecca','output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root = root_path()
    out = new_run(root, 'ismini+rebecca', 'verify-gaze-metrics-stage-a', args.output)
    try:
        result = run(root, out, args.pupil, args.ismini, args.rebecca)
        finish_run(out, result)
    except Exception as exc:
        finish_run(out, {'error': str(exc)}, 'failed')
        raise
    print(result)


if __name__ == '__main__':
    main()
