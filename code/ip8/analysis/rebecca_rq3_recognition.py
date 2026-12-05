"""Rebecca scene recognition linked to frozen learning gaze and continuous age."""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from ip8.analysis.rebecca_rq3_age import AGE, continuous_age
from ip8.analysis.rebecca_rq3_phase3 import design, save_table, sealed
from ip8.analysis.rebecca_rq3_prepare import BLOCK, TRIAL
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.association import cluster_ols, collinearity, estimates
from ip8.models.statistical.recall import fraction_effect, fractional_logit, interval
from ip8.provenance.store import sha256
from ip8.visualization.rebecca_recognition import figures


def link_trials(read, routes):
    observed = read('structure', 'behavioural_trials.parquet')
    trials = observed[observed.task.eq('Recall')].copy()
    markers = read('structure', 'behaviour_gaze_linkage.parquet').query('task == "Recall"')
    scenes = read('structure', 'scene_intervals.parquet').query('activity_kind == "recognition"')
    trials = trials.merge(markers[TRIAL + ['scene_interval_id', 'scene_match_count', 'route_matches_scene',
                                           'in_recording_duration']], on=TRIAL, validate='one_to_one')
    trials = trials.merge(scenes[BLOCK + ['scene_interval_id', 'start_local_wall_us', 'stop_local_wall_us']],
                          on=[*TRIAL[:2], 'condition_code', 'route_number', 'scene_interval_id'], validate='many_to_one')
    trials = trials.merge(routes[BLOCK + ['age_years', 'has_gaze', 'recording_alias',
                                           'stop_local_wall_us_learning', 'segment_id']], on=BLOCK,
                          validate='many_to_one', suffixes=('', '_route'))
    if (len(trials) != 3840 or trials.scene_interval_id.nunique() != 240
            or not trials.scene_match_count.eq(1).all() or not trials.route_matches_scene.all()
            or not trials.in_recording_duration.eq(trials.has_gaze).all()
            or not trials.recording_alias.fillna('').eq(trials.recording_alias_route.fillna('')).all()
            or not trials.stop_local_wall_us_learning.le(trials.start_local_wall_us).all()
            or not trials.response_local_wall_us.ge(trials.start_local_wall_us).all()
            or not trials.response_local_wall_us.lt(trials.stop_local_wall_us).all()
            or not trials.correct_answer.isin([0, 1]).all() or not trials.answer_code.isin([0, 1, 2]).all()):
        raise ValueError('Recognition trial linkage or key failed verification')
    trials['foil'] = trials.correct_answer.eq(1)
    trials['timeout'] = trials.answer_code.eq(2)
    trials['correct'] = trials.answer_code.eq(trials.correct_answer)
    if (not trials.groupby(BLOCK + ['foil']).size().eq(8).all()
            or not trials.timeout.eq(trials.missing_response).all()
            or not trials.loc[~trials.timeout, 'correct'].eq(trials.loc[~trials.timeout, 'correct_response']).all()):
        raise ValueError('Trial denominators or reconstructed correctness differ from source')
    totals = trials.groupby(BLOCK).agg(recognition_trials=('correct', 'size'), recognition_correct=('correct', 'sum'),
                                       recognition_missing=('timeout', 'sum')).reset_index()
    check = totals.merge(read('quality', 'behaviour_person_route.csv'),
                         on=['study_alias', 'route_number', 'condition_code'], validate='one_to_one')
    assert len(check) == 240
    for name in ('recognition_trials', 'recognition_correct', 'recognition_missing'):
        np.testing.assert_array_equal(check[f'{name}_x'], check[f'{name}_y'])
    difficulty = observed[observed.task.eq('TaskDifficulty')].groupby(['condition_code', 'answer_raw']).size()
    order = observed[observed.task.eq('Order')]
    inventory = {'behavior_trials': len(trials), 'matched_routes': len(check), 'timeouts': int(trials.timeout.sum()),
                 'behavior_people': trials.study_alias.nunique(), 'gaze_linked_trials': int(trials.has_gaze.sum()),
                 'sequence_valid_permutations': int(order.valid_permutation.eq(True).sum()),
                 'sequence_scored': int(order.ordering_error.notna().sum()),
                 'difficulty_raw_code_counts_by_condition': difficulty.rename('count').reset_index().to_dict('records')}
    return trials, inventory


def fit(data, matrix, rt):
    x = matrix.to_numpy(float)
    groups = data.study_alias.to_numpy()
    people = data.study_alias.nunique()
    if people <= x.shape[1] or not np.isfinite(x).all() or np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError('Recognition model design is unsupported')
    diag = {'max_vif': max(v['VIF'] for v in collinearity(x, matrix.columns))}
    terms = [key for key in (AGE, 'age_squared', 'gaze', 'gaze_within', 'gaze_between') if key in matrix]
    if rt:
        y = np.log(data.reaction_time_ms.to_numpy(float))
        result = cluster_ols(x, y, groups)
        if not result['valid_covariance']:
            raise ValueError('RT covariance is invalid')
        effects = {}
        for term in estimates(result, matrix.columns):
            if term['term'] in terms:
                effects[term['term']] = {**{key: 100 * np.expm1(term[name]) for key, name in
                                           [('effect', 'estimate'), ('lower_95', 'lower_95'), ('upper_95', 'upper_95')]},
                                         'p_value': 2 * t.sf(abs(term['estimate'] / term['standard_error']), people - 1)}
        leverage = np.sum(np.linalg.qr(x, mode='reduced')[0] ** 2, axis=1)
        diag.update(converged=True, max_leverage=leverage.max(), residual_log_sd=np.sqrt(result['residual_variance']))
    else:
        y = data.correct.to_numpy(float)
        checks, result = fractional_logit(x, y, groups, clustered=True)
        if result is None:
            raise ValueError(f'Recognition fit failed: {checks}')
        effects = {key: fraction_effect(x, result, matrix.columns.get_loc(key), scale=100) for key in terms}
        diag.update(checks, fitted_min=result[1].min(), fitted_max=result[1].max())
    return effects, diag, result


def accuracy_curve(data, matrix, result, shape, age_cfg):
    beta, _, covariance, df, _ = result
    for age in np.linspace(data.age_years.min(), data.age_years.max(), 71):
        grid = matrix.copy()
        grid[AGE] = continuous_age(age, age_cfg)
        if 'age_squared' in grid:
            grid['age_squared'] = grid[AGE] ** 2
        x = grid.to_numpy(float)
        mu = expit(x @ beta)
        gradient = 100 * (mu * (1 - mu)) @ x / len(x)
        effect = interval(100 * mu.mean(), gradient, covariance, df)
        yield {'model': shape, 'age_years': age, **effect}


def validate_binomial(data, matrix, result):
    """Reconcile trial fit with grouped binomial likelihood and built-in trial CR1."""
    x = matrix.to_numpy(float)
    y = data.correct.to_numpy(float)
    trial = sm.GLM(y, x, family=sm.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': data.study_alias.to_numpy(), 'use_correction': True})
    grouped = matrix.assign(correct=y).groupby(list(matrix.columns), sort=False).correct.agg(['sum', 'size']).reset_index()
    grouped_response = np.column_stack([grouped['sum'], grouped['size'] - grouped['sum']])
    aggregate = sm.GLM(grouped_response, grouped[matrix.columns].to_numpy(float), family=sm.families.Binomial()).fit()
    for label, value, target in [('trial_coefficients', trial.params, result[0]),
                                 ('trial_covariance', trial.cov_params(), result[2]),
                                 ('grouped_coefficients', aggregate.params, result[0])]:
        np.testing.assert_allclose(value, target, rtol=1e-7, atol=1e-8)
        yield label, float(np.max(np.abs(value - target)))


def primary_checks(data, matrix, feature, step, estimate, tables):
    x = matrix.to_numpy(float)
    gaze_index = matrix.columns.get_loc('gaze')
    groups = data.study_alias.to_numpy()
    y = data.correct.to_numpy(float)
    deleted_estimates = []
    for person in np.unique(groups):
        keep = groups != person
        deleted = sm.GLM(y[keep], x[keep], family=sm.families.Binomial()).fit()
        if not deleted.converged:
            raise ValueError('Exact participant-deletion refit did not converge')
        mu = expit(x @ deleted.params)
        deleted_estimates.append(100 * deleted.params[gaze_index] * (mu * (1 - mu)).mean())
    tables['primary_influence'].append({'feature': feature, 'full_pp': estimate,
                                        'deletion_min_pp': min(deleted_estimates),
                                        'deletion_max_pp': max(deleted_estimates),
                                        'max_abs_change_pp': max(abs(value - estimate) for value in deleted_estimates)})
    person_mean = data.groupby('study_alias')[feature].transform('mean')
    separate = matrix.drop(columns='gaze').assign(gaze_within=(data[feature] - person_mean) / step,
                                                   gaze_between=(person_mean - data[feature].mean()) / step)
    effects, diag, _ = fit(data, separate, rt=False)
    repeated = data[['study_alias', 'segment_id']].drop_duplicates().groupby('study_alias').size().gt(1).sum()
    tables['within_between'].extend({'feature': feature, 'term': term, 'step': step,
                                     'people': len(deleted_estimates), 'people_with_repeated_routes': repeated,
                                     'routes': data.segment_id.nunique(), 'max_vif': diag['max_vif'], **effects[term]}
                                    for term in ('gaze_within', 'gaze_between'))


def analyze(data, steps, age_cfg, tables):
    variants = [
        ('accuracy', 'scheduled', data),
        ('hit_rate', 'scheduled', data[~data.foil]),
        ('correct_rejection', 'scheduled', data[data.foil]),
        ('rt_originals', 'answered_originals', data[~data.foil & ~data.timeout]),
    ]
    variants.extend([
        ('accuracy', 'answered_only', data[data.policy.eq('Strict') & ~data.timeout]),
        ('rt_originals', 'hits_only', data[data.policy.eq('Strict') & ~data.foil & data.correct]),
    ])
    verification = {}
    for endpoint, denominator, sample in variants:
        rt = endpoint == 'rt_originals'
        for policy, view in sample.groupby('policy', sort=False):
            primary = endpoint == 'accuracy' and denominator == 'scheduled' and policy == 'Strict'
            tags = dict(endpoint=endpoint, denominator=denominator, policy=policy,
                        unit='percent geometric-mean RT' if rt else 'percentage points')
            for feature, eligibility in [('baseline', 'eligible'), *age_cfg['feature_eligibility'].items()]:
                chosen = view[view[eligibility]].reset_index(drop=True)
                counts = dict(trials=len(chosen), routes=chosen.segment_id.nunique(), people=chosen.study_alias.nunique(),
                              timeouts=int(chosen.timeout.sum()), correct_trials=int(chosen.correct.sum()),
                              observed_accuracy=chosen.correct.mean(), median_rt_ms=chosen.reaction_time_ms.median(),
                              min_age=chosen.age_years.min(), max_age=chosen.age_years.max())
                meta = {**tags, **counts, 'feature': feature}
                tables['coverage'].append(meta)
                base = design(chosen)
                if endpoint == 'accuracy':
                    base['foil'] = chosen.foil.astype(float)
                if feature != 'baseline':
                    base['gaze'] = (chosen[feature] - chosen[feature].mean()) / steps[feature]
                age = continuous_age(chosen.age_years, age_cfg)
                with_age = base.assign(**{AGE: age})
                models = [('with_age', with_age)]
                if feature != 'baseline':
                    models.insert(0, ('without_age', base))
                elif primary:
                    models.append(('quadratic_age', with_age.assign(age_squared=age ** 2)))
                for label, matrix in models:
                    effects, diagnostics, fitted = fit(chosen, matrix, rt)
                    model = {**meta, 'model': label}
                    tables['diagnostics'].append({**model, **diagnostics})
                    tables['effects'].extend({**model, 'term': key,
                                              'increment': age_cfg['age_step_years'] if key == AGE else steps.get(feature),
                                              **effect} for key, effect in effects.items())
                    if primary and feature == 'baseline':
                        tables['age_curve'].extend(accuracy_curve(chosen, matrix, fitted, label, age_cfg))
                        if label == 'with_age':
                            verification = dict(validate_binomial(chosen, matrix, fitted))
                    elif primary and label == 'with_age':
                        primary_checks(chosen, matrix, feature, steps[feature], effects['gaze']['effect'], tables)
    return verification


def run(root, out, cfg):
    sources = {}

    def read(group, name):
        folder = root / cfg[group]
        manifest = folder / 'manifest.json'
        sources[manifest.relative_to(root).as_posix()] = sha256(manifest)
        expected = load_json(manifest)['outputs' if group == 'structure' else 'files'][name]['sha256']
        path = folder / name
        digest = sha256(path)
        if digest != expected:
            raise ValueError(f'Released input failed verification: {path}')
        sources[path.relative_to(root).as_posix()] = digest
        return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)

    def prior(folder, name):
        path, digest = sealed(root / folder, name)
        sources[path.relative_to(root).as_posix()] = digest
        return load_json(path) if path.suffix == '.json' else pd.read_parquet(path)

    age_cfg = prior(cfg['age_release'], 'protocol.json')
    spatial = prior(age_cfg['prepared'], 'route_features.parquet')
    extension = prior(age_cfg['validated'], 'extension_features.parquet')
    if not all(prior(age_cfg['validated'], 'admission.json')['admission'].values()):
        raise ValueError('Original feature admission failed')
    routes = prior(age_cfg['prepared'], 'route_outcomes.parquet')
    steps = prior(age_cfg['previous_models'], 'consolidated_effects.parquet').drop_duplicates('feature').set_index('feature').step
    trials, inventory = link_trials(read, routes)
    eligible_rt = trials[~trials.foil & ~trials.timeout].reaction_time_ms
    if not (eligible_rt.gt(0) & eligible_rt.le(cfg['maximum_answered_rt_ms'])).all():
        raise ValueError('An answered original RT violates the documented timing bounds')
    keys = ['segment_id', 'policy', 'study_alias', 'recording_alias', 'condition_code', 'route_number']
    features = spatial.merge(extension, on=keys, validate='one_to_one')
    cols = [*BLOCK, 'segment_id', 'age_years', 'policy', 'overall_support_fraction', *steps.index,
            'eligible', 'temporal_eligible', 'fixation_eligible']
    data = pd.concat([trials[trials.has_gaze].merge(features[features.policy.eq(policy)][cols],
                      on=BLOCK + ['segment_id', 'age_years'], validate='many_to_one')
                      for policy in ('Strict', 'Flexible')], ignore_index=True)
    if len(features) != 472 or len(data) != 7552 or not data.groupby(['segment_id', 'policy']).size().eq(16).all():
        raise ValueError('Recognition and feature cohort reconciliation failed')
    tables = {k: [] for k in ('effects', 'coverage', 'diagnostics', 'age_curve', 'primary_influence', 'within_between')}
    verification = analyze(data, steps, age_cfg, tables)
    tables = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    effects = tables['effects']
    primary = effects.policy.eq('Strict') & effects.term.eq('gaze') & effects.model.eq('with_age')
    accuracy = effects.endpoint.eq('accuracy') & effects.denominator.eq('scheduled')
    secondary = effects.endpoint.isin(['hit_rate', 'correct_rejection']) | effects.denominator.eq('answered_originals')
    for label, mask in [('accuracy_gaze_4', primary & accuracy), ('secondary_gaze_12', primary & secondary)]:
        effects.loc[mask, 'holm_family'] = label
        effects.loc[mask, 'p_holm'] = multipletests(effects.loc[mask, 'p_value'], method='holm')[1]
    decomposition = tables['within_between']
    decomposition['p_holm_eight'] = multipletests(decomposition.p_value, method='holm')[1]
    pairs = effects[effects.term.eq('gaze')].pivot(index=['endpoint', 'denominator', 'policy', 'feature', 'unit'],
                                                   columns='model', values=['effect', 'lower_95', 'upper_95'])
    pairs.columns = [f'{model}_{field}' for field, model in pairs.columns]
    pairs['change_after_age'] = pairs.with_age_effect - pairs.without_age_effect
    tables['matched_age_comparisons'] = pairs.reset_index()
    for name, data_table in tables.items():
        save_table(out, name, data_table)
    figures(out, tables, data)
    if any(sha256(root / name) != digest for name, digest in sources.items()):
        raise ValueError('Frozen input changed during analysis')
    write_json(out / 'sources.json', sources)
    write_json(out / 'linkage_audit.json', inventory)
    write_json(out / 'model_verification.json', verification)
    return {'recognition_trials': inventory['behavior_trials'], 'recognition_routes': inventory['matched_routes'],
            'linked_gaze_trials': inventory['gaze_linked_trials'], 'fits': len(tables['diagnostics']),
            'exploratory_within_between_fits': len(decomposition) // 2,
            'age_encoded_from': cfg['age_release']}
