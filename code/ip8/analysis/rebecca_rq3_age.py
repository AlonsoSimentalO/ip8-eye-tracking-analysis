"""Continuous-age extension of the frozen Rebecca RQ3 associations."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ip8.analysis.rebecca_rq3_phase3 import design, save_table, sealed
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.association import cluster_ols, collinearity, estimates
from ip8.provenance.store import sha256
from ip8.visualization.rebecca_age import figures


AGE = 'age_per_5_years'
JRD = 'jrd_mean_deg'
STRICT = 'Strict primary'
FLEXIBLE = 'Flexible sensitivity'
RECOGNITION = 'Strict recognition restriction'
FIT_FIELDS = ('estimate', 'standard_error', 'lower_95', 'upper_95')


def continuous_age(years, cfg):
    """Encode age for JRD and subsequent Rebecca outcome analyses."""
    return (years - cfg['age_center_years']) / cfg['age_step_years']


def fit_model(data, matrix, outcome, tags, tables):
    x = matrix.to_numpy(float)
    y = data[outcome].to_numpy(float)
    groups = data.study_alias.to_numpy()
    people = np.unique(groups)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError(f'Missing values or unsupported design in {tags}')
    fit = cluster_ols(x, y, groups)
    if not fit['valid_covariance']:
        raise ValueError(f'Invalid participant-cluster covariance in {tags}')
    counts = {'episodes': len(data), 'people': len(people), 'minimum_age': data.age_years.min(),
              'maximum_age': data.age_years.max(), 'distinct_ages': data.age_years.nunique()}
    terms = {}
    for term in estimates(fit, list(matrix.columns)):
        p = 2 * stats.t.sf(abs(term['estimate'] / term['standard_error']), len(people) - 1)
        terms[term['term']] = {**tags, **counts, **term, 'p_value': p}
    # Independent cluster sandwich and OLS normal-equation check.
    bread = np.linalg.inv(x.T @ x)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ beta
    scores = np.array([x[groups == p].T @ residuals[groups == p] for p in people])
    multiplier = len(people) / (len(people) - 1) * (len(data) - 1) / (len(data) - x.shape[1])
    cov = multiplier * bread @ scores.T @ scores @ bread
    np.testing.assert_allclose(beta, fit['beta'], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(cov, fit['cov'], rtol=1e-8, atol=1e-10)
    hat = np.sum(np.linalg.qr(x, mode='reduced')[0] ** 2, axis=1)
    tables['diagnostics'].append({**tags, **counts, 'rank': x.shape[1], 'max_leverage': hat.max(),
                                  'max_vif': max(v['VIF'] for v in collinearity(x, matrix.columns)),
                                  'max_coefficient_check_difference': np.max(abs(beta - fit['beta'])),
                                  'max_covariance_check_difference': np.max(abs(cov - fit['cov']))})
    for name in (AGE, 'age_squared', 'gaze'):
        if name in terms:
            i = matrix.columns.get_loc(name)
            leave_one_out = [np.linalg.lstsq(x[groups != p], y[groups != p], rcond=None)[0][i]
                             for p in people]
            tables['influence'].append({**terms[name], 'leave_one_out_min': min(leave_one_out),
                                        'leave_one_out_max': max(leave_one_out)})
    return terms, fit


def age_pattern(data, outcome, cohort, cfg, tables):
    tags = {'cohort': cohort, 'outcome': outcome, 'feature': 'none'}
    matrix = design(data).assign(**{AGE: continuous_age(data.age_years, cfg)})
    terms, fit = fit_model(data, matrix, outcome, {**tags, 'model': 'linear_age'}, tables)
    tables['age_effects'].append(terms[AGE])
    if cohort != STRICT:
        return
    quadratic = matrix.assign(age_squared=matrix[AGE] ** 2)
    qterms, qfit = fit_model(data, quadratic, outcome, {**tags, 'model': 'quadratic_age'}, tables)
    tables['age_effects'].extend([qterms[AGE], qterms['age_squared']])
    for label, mat, result in [('linear_age', matrix, fit), ('quadratic_age', quadratic, qfit)]:
        ages = np.linspace(data.age_years.min(), data.age_years.max(), 71)
        grid = pd.DataFrame(np.tile(mat.mean(), (len(ages), 1)), columns=mat.columns)
        grid[AGE] = continuous_age(ages, cfg)
        if label == 'quadratic_age':
            grid['age_squared'] = grid[AGE] ** 2
        values = grid.to_numpy()
        mean = values @ result['beta']
        half_width = result['critical'] * np.sqrt(np.einsum('ij,jk,ik->i', values, result['cov'], values))
        tables['age_curves'].extend(dict(outcome=outcome, model=label, age_years=age,
                                         estimate=y, lower_95=y-w, upper_95=y+w)
                                    for age, y, w in zip(ages, mean, half_width))


def jrd_comparison(data, label, feature, step, cfg, tables):
    base = design(data)
    base['gaze'] = (data[feature] - data[feature].mean()) / step
    tags = {'cohort': label, 'outcome': JRD, 'feature': feature}
    before, _ = fit_model(data, base, JRD, {**tags, 'model': 'original'}, tables)
    after, _ = fit_model(data, base.assign(**{AGE: continuous_age(data.age_years, cfg)}), JRD,
                         {**tags, 'model': 'age_adjusted'}, tables)
    tables['jrd_comparisons'].append({**tags, 'step': step, 'episodes': len(data),
                                      'people': data.study_alias.nunique(),
                                      **{f'{label}_{field}': terms[key][field]
                                         for label, key, terms in [('original', 'gaze', before),
                                                                   ('adjusted', 'gaze', after),
                                                                   ('age', AGE, after)]
                                         for field in (*FIT_FIELDS, 'p_value')},
                                      'gaze_estimate_change': after['gaze']['estimate'] - before['gaze']['estimate']})


def run(root, out, cfg):
    files = {}
    for group, name in [('prepared', 'route_features.parquet'), ('prepared', 'route_outcomes.parquet'),
                        ('validated', 'extension_features.parquet'), ('validated', 'admission.json'),
                        ('previous_models', 'consolidated_effects.parquet')]:
        files[name] = sealed(root / cfg[group], name)
    if not all(load_json(files['admission.json'][0])['admission'].values()):
        raise ValueError('Extension metrics must pass their original admission gates')
    keys = ['segment_id', 'policy', 'study_alias', 'recording_alias', 'condition_code', 'route_number']
    data = pd.read_parquet(files['route_features.parquet'][0]).merge(
        pd.read_parquet(files['extension_features.parquet'][0]), on=keys, validate='one_to_one')
    people = pd.read_parquet(files['route_outcomes.parquet'][0], columns=['study_alias', 'age_years']).drop_duplicates()
    if (len(data) != 472 or data.segment_id.nunique() != 236 or len(people) != 60
            or not data.age_years.eq(data.study_alias.map(people.set_index('study_alias').age_years)).all()):
        raise ValueError('Incomplete registry or inconsistent participant age')
    previous = pd.read_parquet(files['consolidated_effects.parquet'][0])
    steps = previous.drop_duplicates('feature').set_index('feature').step
    tables = {name: [] for name in ('coverage_by_age', 'age_effects', 'age_curves', 'jrd_comparisons',
                                   'diagnostics', 'influence')}
    participants_for_figure = []
    for feature, flag in cfg['feature_eligibility'].items():
        for policy, label in [('Strict', STRICT), ('Flexible', FLEXIBLE)]:
            linked = data[data.policy.eq(policy)]
            eligible = linked[linked[flag]]
            for age, group in linked.groupby('age_years'):
                kept = group[group[flag]]
                tables['coverage_by_age'].append(dict(feature=feature, policy=policy, age_years=age,
                                                       linked_routes=len(group), eligible_routes=len(kept),
                                                       linked_people=group.study_alias.nunique(),
                                                       eligible_people=kept.study_alias.nunique()))
            age_pattern(eligible, feature, label, cfg, tables)
            jrd_comparison(eligible, label, feature, steps[feature], cfg, tables)
            if policy == 'Strict':
                jrd_comparison(eligible[eligible.recognition_hr_gt_half], RECOGNITION,
                               feature, steps[feature], cfg, tables)
                participants_for_figure.append((feature, eligible.groupby(['study_alias', 'age_years'])[feature]
                                                .mean().reset_index(name='mean')))
    for policy, label in [('Strict', STRICT), ('Flexible', FLEXIBLE)]:
        eligible = data[data.policy.eq(policy) & data.eligible]
        age_pattern(eligible, JRD, label, cfg, tables)
        if policy == 'Strict':
            participants_for_figure.append((JRD, eligible.groupby(['study_alias', 'age_years'])[JRD]
                                            .mean().reset_index(name='mean')))

    tables = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    jrd = tables['jrd_comparisons']
    check = jrd.merge(previous, on=['cohort', 'feature'], validate='one_to_one')
    if len(check) != len(jrd) or len(check) != len(previous):
        raise ValueError('Missing reference JRD fit')
    for field in ('episodes', 'people'):
        np.testing.assert_array_equal(check[f'{field}_x'], check[f'{field}_y'])
    for field in FIT_FIELDS:
        np.testing.assert_allclose(check[f'original_{field}'], check[field], rtol=0, atol=1e-9)
    effects = tables['age_effects']
    gaze = effects.cohort.eq(STRICT) & effects.outcome.ne(JRD)
    for term, model in [(AGE, 'linear_age'), ('age_squared', 'quadratic_age')]:
        mask = gaze & effects.term.eq(term) & effects.model.eq(model)
        effects.loc[mask, 'p_holm_four_gaze'] = multipletests(effects.loc[mask, 'p_value'], method='holm')[1]
    primary = jrd.cohort.eq(STRICT)
    jrd.loc[primary, 'adjusted_gaze_p_holm'] = multipletests(jrd.loc[primary, 'adjusted_p_value'], method='holm')[1]
    for name, frame in tables.items():
        save_table(out, name, frame)
    figures(out, tables, participants_for_figure, people)
    sources = {path.relative_to(root).as_posix(): digest for path, digest in files.values()}
    if any(sha256(root / name) != digest for name, digest in sources.items()):
        raise ValueError('Frozen input changed during analysis')
    write_json(out / 'sources.json', sources)
    return {'linked_routes': 236, 'linked_people': data.study_alias.nunique(),
            'behavior_people': len(people), 'reproduced_original_jrd_fits': len(check),
            'independently_checked_fits': len(tables['diagnostics']), 'recognition_as_outcome_fitted': False}
