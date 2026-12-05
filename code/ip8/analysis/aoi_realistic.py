"""Paired cross-rendering Ismini AOI dwell and immediate-recall associations."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from ip8.analysis.aoi_realistic_measurement import extract
from ip8.analysis.rebecca_rq3_phase3 import save_table, sealed
from ip8.analysis.rq3_phase3 import analyze, design
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.recall import fractional_logit, interval
from ip8.provenance.store import sha256


PAIR_KEYS = ['policy', 'person_alias', 'age_group', 'route', 'aoi_id', 'aoi_name']
PAIRED_FIELDS = ['media_interval_id', 'phase', 'observed_block_position', 'turn_recall', 'eligible',
                 'dwell_fraction', 'visible_seconds', 'observed_visible_seconds', 'local_coverage']


def paired_estimates(pairs, metadata, cfg):
    n = len(pairs)
    counts = {**metadata, 'pairs': n, 'younger': int(pairs.age_group.eq('Younger').sum()),
              'older': int(pairs.age_group.eq('Older').sum())}
    if n:
        delta = 100 * (pairs.dwell_fraction_R - pairs.dwell_fraction_M)
        counts.update(mixed_mean_dwell_pp=100 * pairs.dwell_fraction_M.mean(),
                      realistic_mean_dwell_pp=100 * pairs.dwell_fraction_R.mean(),
                      observed_dwell_change_pp=delta.mean(),
                      mixed_dwell_iqr_pp=100 * (pairs.dwell_fraction_M.quantile(.75) - pairs.dwell_fraction_M.quantile(.25)),
                      realistic_dwell_iqr_pp=100 * (pairs.dwell_fraction_R.quantile(.75) - pairs.dwell_fraction_R.quantile(.25)))
    if n < cfg['minimum_people']:
        status = 'no_nominal_visibility' if metadata['shared_visibility_seconds'] == 0 else 'insufficient_pairs'
        return [{**counts, 'contrast': contrast, 'status': status} for contrast in ('dwell_change', 'mixed_slope',
                 'realistic_slope', 'slope_change')]

    pair_design = pd.DataFrame({'older': pairs.age_group.eq('Older').astype(float),
                                'phase_change': pairs.phase_R.eq('Part2').astype(float) - pairs.phase_M.eq('Part2'),
                                'position_change': pairs.observed_block_position_R - pairs.observed_block_position_M,
                                'coverage_change': 10 * (pairs.local_coverage_R - pairs.local_coverage_M)})
    centered = pair_design - pair_design.mean()
    # Select linearly independent columns in protocol order when the balanced design aliases them.
    x = np.ones((n, 1))
    used = []
    for name, value in centered.items():
        proposed = np.column_stack([x, value])
        if np.linalg.matrix_rank(proposed) == proposed.shape[1]:
            x = proposed
            used.append(name)
    dwell_fit = sm.OLS(delta, x).fit(cov_type='HC3', use_t=True)
    lower, upper = dwell_fit.conf_int().iloc[0]
    rows = [{**counts, 'contrast': 'dwell_change', 'status': 'estimated', 'effect': dwell_fit.params.iloc[0],
             'lower_95': lower, 'upper_95': upper, 'p_value': dwell_fit.pvalues.iloc[0],
             'terms': ', '.join(used)}]

    repeated = pd.concat([pairs[[*PAIR_KEYS, *[f'{name}_{rendering}' for name in PAIRED_FIELDS]]].rename(
                          columns={f'{col}_{rendering}': col for col in PAIRED_FIELDS}).assign(rendering=rendering)
                          for rendering in ('M', 'R')], ignore_index=True)
    repeated['gaze_scaled'] = (repeated.dwell_fraction - repeated.dwell_fraction.mean()) / cfg['dwell_step']
    base, _, _ = design(repeated, 'primary', global_family=False)
    realistic = repeated.rendering.eq('R').to_numpy()
    base['Realistic'] = realistic.astype(float)
    base['dwell_M'] = repeated.gaze_scaled * ~realistic
    base['dwell_R'] = repeated.gaze_scaled * realistic
    matrix = base.to_numpy(float)
    status = 'unsupported_design'
    result = None
    if (np.linalg.matrix_rank(matrix) == matrix.shape[1] and n > matrix.shape[1] + 4
            and repeated.turn_recall.nunique() >= 3):
        diagnostics, result = fractional_logit(matrix, repeated.turn_recall.to_numpy() / 7,
                                               repeated.person_alias.to_numpy(), clustered=True)
        status = 'unstable_fit'
        counts.update({key: diagnostics[key] for key in ('fisher_condition', 'minimum_weight', 'max_leverage')
                       if key in diagnostics})
    if result is None:
        return rows + [{**counts, 'contrast': key, 'status': status}
                       for key in ('mixed_slope', 'realistic_slope', 'slope_change')]

    beta, mu, covariance, df, _ = result
    statistics = []
    for mask, term in [(~realistic, 'dwell_M'), (realistic, 'dwell_R')]:
        column = base.columns.get_loc(term)
        p = mu[mask]
        w = p * (1 - p)
        effect = 7 * beta[column] * w.mean()
        gradient = 7 * beta[column] * ((w * (1 - 2 * p)) @ matrix[mask]) / mask.sum()
        gradient[column] += 7 * w.mean()
        statistics.append((effect, gradient))
    (m, gm), (r, gr) = statistics
    try:
        estimates = [interval(effect, gradient, covariance, df)
                     for effect, gradient in [(m, gm), (r, gr), (r - m, gr - gm)]]
    except ValueError:
        return rows + [{**counts, 'contrast': key, 'status': 'invalid_contrast_uncertainty'}
                       for key in ('mixed_slope', 'realistic_slope', 'slope_change')]
    return rows + [{**counts, 'contrast': key, 'status': 'estimated', **estimate}
                   for key, estimate in zip(('mixed_slope', 'realistic_slope', 'slope_change'), estimates)]


def analyze_ledgers(ledger, cfg):
    nominal = ledger[ledger.scenario.eq('nominal')]
    coverage = nominal.groupby(['policy', 'aoi_id', 'route', 'aoi_name', 'condition', 'age_group']).agg(
        episode_count=('person_alias', 'size'), visible=('visible_seconds', lambda x: x.gt(0).sum()),
        observed=('dwell_fraction', 'count'), eligible=('eligible', 'sum'), max_visibility_seconds=('visible_seconds', 'max'),
        median_local_coverage=('local_coverage', 'median')).reset_index()
    pairs_results, standalone, all_pairs = [], [], []
    for (policy, aoi_id), group in ledger.groupby(['policy', 'aoi_id'], sort=False):
        m = group[group.condition.eq('M')]
        realistic = group[group.condition.eq('R')]
        r_nominal = realistic[realistic.scenario.eq('nominal')]
        shared_visibility = min(m.visible_seconds.max(), r_nominal.visible_seconds.max())
        metadata = {'policy': policy, 'aoi_id': aoi_id, 'shared_visibility_seconds': shared_visibility}
        for condition, side in [('M', m), ('R', r_nominal)]:
            eligible = side[side.eligible].assign(value=lambda x: x.dwell_fraction)
            rows, _ = analyze(eligible, {**metadata, 'condition': condition, 'family': 'object',
                              'feature': aoi_id, 'specification': 'primary', 'feature_step': cfg['dwell_step']}, cfg)
            standalone.extend(rows)
        measured = realistic.groupby('person_alias').eligible.all()
        for scenario, r in realistic.groupby('scenario', sort=False):
            pairs = m[PAIR_KEYS + PAIRED_FIELDS].merge(r[PAIR_KEYS + PAIRED_FIELDS], on=PAIR_KEYS,
                                                      suffixes=('_M', '_R'), validate='one_to_one')
            if not np.allclose(pairs.visible_seconds_R, pairs.visible_seconds_M, atol=1e-8) and scenario == 'nominal':
                raise ValueError('Nominal pair must have identical geometric exposure time')
            compared = pairs[pairs.eligible_M & pairs.eligible_R]
            common = compared[compared.person_alias.map(measured)]
            all_pairs.append(pairs.assign(scenario=scenario, all_scenario_eligible=pairs.eligible_M & pairs.person_alias.map(measured)))
            if scenario == 'nominal':
                pairs_results.extend(paired_estimates(compared, {**metadata, 'view': 'paired_primary', 'scenario': scenario}, cfg))
                threshold = cfg['higher_coverage_sensitivity']
                high = compared[compared.local_coverage_M.ge(threshold) & compared.local_coverage_R.ge(threshold)]
                pairs_results.extend(paired_estimates(high, {**metadata, 'view': 'high_coverage', 'scenario': scenario}, cfg))
            pairs_results.extend(paired_estimates(common, {**metadata, 'view': 'fixed_perturbation_pairs', 'scenario': scenario}, cfg))
    results = pd.DataFrame(pairs_results)
    for _, index in results[results.view.eq('paired_primary')].groupby(['policy', 'contrast']).groups.items():
        p = results.loc[index, 'p_value']
        for key, method in [('q_BH', 'fdr_bh'), ('q_BY', 'fdr_by')]:
            adjusted = multipletests(p.fillna(1), method=method)[1]
            results.loc[index, key] = np.where(p.notna(), adjusted, np.nan)
    return coverage, results, pd.DataFrame(standalone), pd.concat(all_pairs, ignore_index=True)


def run(root, out, cfg):
    sources = {}

    def track(path):
        relative = path.relative_to(root).as_posix()
        if relative not in sources:
            sources[relative] = sha256(path)
        return path

    def prior(folder, name):
        path, digest = sealed(root / cfg[folder], name)
        sources[path.relative_to(root).as_posix()] = digest
        return pd.read_parquet(path)

    pilot = load_json(track(root / cfg['pilot_config']))
    definitions = {stimulus[:2]: read_studio_aois(track(root / path)) for stimulus, path in pilot['definitions'].items()}
    imagery = root / pilot['imagery']
    links = pd.read_parquet(track(imagery / 'all_movie_interval_linkage.parquet'))
    probes = pd.read_parquet(track(imagery / 'movie_probes.parquet')).rename(
        columns={'source_width': 'width', 'source_height': 'height'})
    probes['duration_us'] = np.rint(probes.source_duration_s * 1e6).astype(int)
    links = links.merge(probes[['file', 'width', 'height', 'duration_us']], left_on='FileName', right_on='file',
                        validate='many_to_one', how='left')
    movies = root / 'Ismini/data/ismini_original_data/Movies'
    review = load_json(track(root / cfg['geometry_visual_review'] / 'video_manifest.json'))
    for route, item in review.items():
        for path, expected in item['source_hashes'].items():
            source = track(root / path)
            if sources[source.relative_to(root).as_posix()] != expected:
                raise ValueError(f'{route} source changed since visual review')
    episodes = prior('prepared', 'learning_episodes.parquet').query('policy == "Strict" and condition in ["M", "R"]')
    registry = prior('native_episode_registry', 'Strict/episode_registry.parquet')
    keys = ['media_interval_id', 'recording_id', 'person_alias', 'age_group', 'stimulus', 'start_us', 'stop_us']
    episodes = episodes.merge(registry[keys + ['samples']], on=keys, how='left', validate='one_to_one')
    if (episodes.samples.isna().any() or episodes.turn_recall.isna().any()
            or episodes.duplicated(['person_alias', 'route', 'condition']).any()
            or not episodes.exact_age_years.isna().all()):
        raise ValueError('Episode, age or score registry differs from the frozen release')
    ledger, mixed_full, windows = extract(root, cfg, episodes, links, definitions, pilot['policies'], track)
    reference = pd.concat([prior('mixed_reference', f'{policy}/dwell.parquet') for policy in pilot['policies']])
    verified = mixed_full.merge(reference, on=['media_interval_id', 'aoi_name', 'policy'], validate='one_to_one')
    if len(verified) != len(reference) or len(verified) != 5474:
        raise ValueError('Mixed full-window reconciliation lost source rows')
    for name in ('dwell_fraction', 'dwell_seconds', 'local_coverage', 'visible_seconds', 'observed_visible_seconds'):
        np.testing.assert_allclose(verified[f'{name}_x'], verified[f'{name}_y'], rtol=0, atol=1e-9, equal_nan=True)
    previous = prior('prior_associations', 'primary_associations.parquet').query('family == "object"')
    coverage, effects, standalone, pairs = analyze_ledgers(ledger, cfg)
    print('Reconciled Mixed reference and completed paired models', flush=True)
    tables = {'measurements': ledger, 'episode_windows': windows, 'coverage': coverage, 'paired_effects': effects,
              'standalone_associations': standalone, 'paired_measurements': pairs, 'prior_mixed_associations': previous}
    if any(sha256(root / source) != digest for source, digest in sources.items()):
        raise ValueError('Frozen source input changed during measurement')
    for name, data in tables.items():
        save_table(out, name, data)
    write_json(out / 'sources.json', sources)
    from ip8.visualization.aoi_realistic import figures
    figures(out, effects, pairs, coverage)
    return {'episodes': len(episodes), 'people': episodes.person_alias.nunique(),
            'person_route_pairs_before_quality': int(episodes.groupby(['person_alias', 'route']).size().eq(2).sum()),
            'mixed_reference_rows_reproduced': len(verified), 'objects': int(ledger.aoi_id.nunique()),
            'measurement_rows': len(ledger), 'contrasts': len(effects)}
