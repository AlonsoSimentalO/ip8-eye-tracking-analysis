"""Within-study associations and participant-held-out tests of Stage A measures."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ip8.analysis.rebecca_rq3_age import AGE, continuous_age
from ip8.analysis.rebecca_rq3_phase3 import design as rebecca_design, save_table
from ip8.analysis.rebecca_rq3_prepare import BLOCK
from ip8.analysis.rebecca_rq3_recognition import link_trials
from ip8.analysis.rq3_phase3 import design as ismini_design
from ip8.evaluation.grouped import grouped_predictions, losses, split_participants
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.association import cluster_ols, collinearity, influence
from ip8.models.statistical.recall import fraction_effect, fractional_logit, interval
from ip8.provenance.store import sealed_file as sealed
from ip8.provenance.store import sha256
from ip8.visualization.gaze_metrics_stage_b import draw


KEY = 'media_interval_id'
KEYS = [KEY, 'policy']
PUPIL = 'median_pupil_mm'
AMPLITUDE = 'median_amplitude_deg'
K = 'mean_k'
FLAGS = {PUPIL: 'pupil_eligible', AMPLITUDE: 'amplitude_eligible', K: 'temporal_eligible'}
CONTEXT = {'ismini': ['age_group', 'stimulus'], 'rebecca': ['age_years', 'condition', 'route']}
BOUNDS = {'turn_recall': (0, 7), 'jrd_mean_deg': (0, 180), 'recognition_pp': (0, 100)}
SECONDARY = {'hit_rate_pp': (0, 100), 'correct_rejection_pp': (0, 100), 'log_rt': None}
POLICIES = ('Strict', 'Flexible')


def load(root, cfg, sources):
    def prior(group, name):
        path, digest = sealed(root / cfg[group], name)
        sources[path.relative_to(root).as_posix()] = digest
        return load_json(path) if path.suffix == '.json' else pd.read_parquet(path)

    gate = prior('stage_a_verification', 'verification.json')
    event = prior('rebecca_events', 'admission.json')
    pupil = prior('pupil', 'admission.json')
    dynamic = prior('ismini_dynamic_check', 'admission.json')
    if not (gate['all_pupil_episode_and_bin_counts_reconciled']
            and gate['K_pair_and_bin_calculations_reproduced']
            and event['centroid_gate_passed'] and event['exploratory_K_shape_gate_passed']
            and pupil['pupil_diameter_candidate_admitted']):
        raise ValueError('Stage A admission is incomplete')
    if dynamic['advance_native_Ismini_amplitude_and_K']:
        raise ValueError('Ismini native event eligibility no longer matches this analysis protocol')

    i = prior('pupil', 'ismini_pupil_episodes.parquet')
    ibin = prior('pupil', 'ismini_pupil_bins.parquet')
    rbins = prior('pupil', 'rebecca_pupil_bins.parquet')
    original = prior('ismini_prepared', 'learning_episodes.parquet')
    match = i.merge(original[KEYS + ['turn_recall', 'person_alias', 'stimulus', 'overall_support_percent']],
                    on=KEYS, validate='one_to_one', suffixes=('', '_released'))
    if len(match) != len(original) or len(match) != len(i) or len(i) != 966:
        raise ValueError('Incomplete Ismini analytical registry')
    for field in ('turn_recall', 'person_alias', 'stimulus'):
        if not match[field].eq(match.pop(field + '_released')).all():
            raise ValueError(f'Ismini linkage mismatch: {field}')
    local = ibin.assign(weighted_proxy=ibin.gaze_local_brightness_mean * ibin.gaze_local_brightness_supported_seconds)
    total = local.groupby(KEYS)[['weighted_proxy', 'gaze_local_brightness_supported_seconds']].sum()
    match = match.join((total.weighted_proxy / total.gaze_local_brightness_supported_seconds).rename('local_brightness'),
                       on=KEYS, validate='one_to_one')

    r = prior('pupil', 'rebecca_pupil_episodes.parquet')
    e = prior('rebecca_events', 'rebecca_candidate_k_episodes.parquet').rename(columns={'episode': KEY, 'block': 'block_number'})
    rc = ['person_alias', 'age_years', 'condition', 'route', 'block_number', 'jrd_mean_deg',
          'recognition_trials', 'recognition_correct', 'recognition_missing', 'original_trials', 'original_correct',
          'foil_trials', 'foil_correct']
    data = r.merge(e, on=[*KEYS, *rc], validate='one_to_one')
    if len(data) != len(r) or len(r) != len(e) or len(e) != 472:
        raise ValueError('Rebecca pupil and event metadata disagree')
    released = prior('rebecca_prepared', 'route_features.parquet')
    compare = released.rename(columns={'segment_id': KEY, 'study_alias': 'person_alias',
                                       'condition_code': 'condition', 'route_number': 'route'})
    data = data.merge(compare[KEYS + ['person_alias', 'age_years', 'condition', 'route', 'block_number', 'jrd_mean_deg',
                                     'recognition_hr_gt_half', 'overall_support_fraction']],
                      on=KEYS + rc[:6], validate='one_to_one')
    if len(data) != len(released) or not data.recognition_trials.eq(16).all():
        raise ValueError('Rebecca route or performance counts did not reconcile')
    data['recognition_pp'] = 100 * data.recognition_correct / data.recognition_trials
    data['hit_rate_pp'] = 100 * data.original_correct / data.original_trials
    data['correct_rejection_pp'] = 100 * data.foil_correct / data.foil_trials

    # Read exactly the behavioral release used in the earlier verified recognition fit.
    recognition_protocol = prior('rebecca_recognition', 'protocol.json')
    recognition_sources = prior('rebecca_recognition', 'sources.json')

    def released_table(group, name):
        rel = (root / recognition_protocol[group] / name).relative_to(root).as_posix()
        digest = sha256(root / rel)
        if digest != recognition_sources[rel]:
            raise ValueError(f'Recognition source changed: {rel}')
        sources[rel] = digest
        return pd.read_parquet(root / rel) if rel.endswith('.parquet') else pd.read_csv(root / rel)

    trials, trial_audit = link_trials(released_table, prior('rebecca_prepared', 'route_outcomes.parquet'))
    counts = trials[trials.has_gaze].groupby('segment_id').agg(
        recognition_correct=('correct', 'sum'), recognition_missing=('timeout', 'sum'),
        recognition_trials=('correct', 'size'))
    for name in counts:
        np.testing.assert_array_equal(data[KEY].map(counts[name]), data[name])
    answered = trials.query('has_gaze and not foil and not timeout').copy()
    if not answered.reaction_time_ms.between(1, recognition_protocol['maximum_answered_rt_ms']).all():
        raise ValueError('Answered original RT is out of bounds')
    rt = answered.groupby('segment_id').reaction_time_ms.agg(
        log_rt=lambda x: np.log(x).mean(), answered_originals='size')
    data = data.join(rt, on=KEY, validate='many_to_one')
    pairs = prior('rebecca_events', 'rebecca_candidate_k_pairs.parquet')
    kbins = prior('rebecca_events', 'rebecca_candidate_k_bins.parquet')
    halves = (kbins[kbins.minimum_bin_pairs_met].assign(late=lambda x: x.bin.gt(5))
              .groupby(['episode', 'policy', 'late']).k_within_episode.mean().unstack('late'))
    change = (halves[True] - halves[False]).rename('k_late_minus_early')
    data = data.join(change, on=KEYS, validate='one_to_one')
    if data.loc[data.temporal_eligible, 'k_late_minus_early'].isna().any():
        raise ValueError('A K-eligible route has an undefined within-episode trajectory')
    return {'ismini': match, 'rebecca': data}, ibin, rbins, kbins, pairs, trial_audit


def base(data, study, feature, cfg, context=False, ability=False):
    quality = data.pupil_support if feature == PUPIL else data.overall_support_fraction
    if study == 'rebecca':
        matrix = rebecca_design(data.assign(condition_code=data.condition, route_number=data.route,
                                           overall_support_fraction=quality))
        return matrix.assign(**{AGE: continuous_age(data.age_years, cfg)})
    if not context:
        return ismini_design(data.assign(overall_support_percent=100 * quality, gaze_scaled=0.),
                             'ability' if ability else 'primary', global_family=True)[0]
    matrix = pd.DataFrame({'Intercept': 1., 'Older': data.age_group.eq('Older').astype(float),
                           'Mixed': data.condition.eq('M').astype(float),
                           'Realistic': data.condition.eq('R').astype(float),
                           'P2': data.route.eq('P2').astype(float),
                           'Part2': data.phase.eq('Part2').astype(float),
                           'position': data.observed_block_position - 2, 'support_10pp': (quality - .8) / .1})
    if ability:
        matrix = matrix.assign(MRT_per10=(data.MRT40 - 20) / 10, VSM_per10=(data.VSM24 - 12) / 10)
    return matrix.loc[:, matrix.nunique().gt(1) | matrix.columns.isin(['Intercept'])]


def fit(data, matrix, y, mode, scale, terms, tags, tables, residuals=False):
    x = matrix.to_numpy(float)
    y = np.asarray(y, float)
    g = data.person_alias.to_numpy()
    people = data.person_alias.nunique()
    info = {**tags, 'fit': 'clustered_fractional_logit' if mode == 'bounded' else 'clustered_OLS',
            'rows': len(data), 'episodes': data[KEY].nunique(), 'people': people,
            'repeated_people': int(data.groupby('person_alias')[KEY].nunique().gt(1).sum()),
            'outcome_mean': y.mean() if len(y) else np.nan, 'outcome_sd': y.std() if len(y) else np.nan,
            'outcome_min': y.min() if len(y) else np.nan, 'outcome_max': y.max() if len(y) else np.nan,
            'ceiling_rows': int((y == scale).sum()) if mode == 'bounded' else None}
    if (people < 20 or people <= x.shape[1] + 4 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.linalg.matrix_rank(x) < x.shape[1] or len(np.unique(y)) < 2):
        tables['diagnostics'].append({**info, 'status': 'unsupported_design'})
        return
    vif = collinearity(x, matrix.columns)
    hat = np.sum(np.linalg.qr(x, mode='reduced')[0] ** 2, axis=1)
    diagnostic = {**info, 'rank': x.shape[1], 'design_condition': np.linalg.cond(x),
                  'max_vif': max(v['VIF'] for v in vif), 'max_leverage': hat.max()}
    if mode == 'bounded':
        checks, model = fractional_logit(x, y / scale, g, True)
        diagnostic.update(checks)
        if model is None:
            tables['diagnostics'].append({**diagnostic, 'status': 'unstable_fit'})
            return
        prediction = model[1] * scale
        effects = {term: fraction_effect(x, model, matrix.columns.get_loc(term), scale) for term in terms}
    else:
        model = cluster_ols(x, y, g)
        if not model['valid_covariance']:
            tables['diagnostics'].append({**diagnostic, 'status': 'invalid_covariance'})
            return
        prediction = model['marginal']
        effects = {}
        for term in terms:
            index = matrix.columns.get_loc(term)
            effects[term] = interval(model['beta'][index], np.eye(x.shape[1])[index], model['cov'], people - 1)
        if residuals and terms:
            deleted = pd.DataFrame(influence(model, x, y, g, list(matrix.columns)))
            for term, result in effects.items():
                values = deleted.loc[deleted.term.eq(term), 'estimate_deleted'].dropna()
                result['max_exact_OLS_deletion_change'] = (values - result['effect']).abs().max()
    error = y - prediction
    tables['diagnostics'].append({**diagnostic, 'status': 'estimated', 'min_fitted': prediction.min(),
                                  'max_fitted': prediction.max(), 'mae': abs(error).mean(),
                                  'rmse': np.sqrt(np.mean(error ** 2)), 'residual_skew': stats.skew(error)})
    if residuals:
        tables['residuals'].append(data[[KEY, 'person_alias']].assign(observed=y, fitted=prediction, residual=error, **tags))
    tables['effects'].extend({**info, 'term': term, **result} for term, result in effects.items())


def contextual(data, study, feature, tags, cfg, tables):
    x = base(data, study, feature, cfg, context=True)
    terms = ['Older', 'Mixed', 'Realistic'] if study == 'ismini' else [AGE, 'condition_B']
    for label, group, matrix, focal, variant in [
        ('primary', data, x, terms, feature),
        ('age_shape_or_interaction', data,
         x.assign(**({'Older_x_Mixed': x.Older * x.Mixed, 'Older_x_Realistic': x.Older * x.Realistic}
                     if study == 'ismini' else {'age_squared': x[AGE] ** 2})),
         ['Older_x_Mixed', 'Older_x_Realistic'] if study == 'ismini' else [AGE, 'age_squared'], feature),
    ]:
        fit(group, matrix, group[variant], 'OLS', None, focal,
            {**tags, 'domain': 'context', 'endpoint': feature, 'specification': label, 'unit': 'feature units'},
            tables, residuals=label == 'primary')
    sensitivity = ({'binocular': 'median_binocular_pupil_mm', 'trim_loss_edges': 'median_trim_near_losses_mm'}
                   if feature == PUPIL else {'boundary_local': 'median_boundary_local_amplitude_deg'} if feature == AMPLITUDE
                   else {'boundary_local': 'mean_boundary_local_k', 'temporal_shape': 'k_late_minus_early'})
    for label, variant in sensitivity.items():
        keep = data[variant].notna()
        for name, values in [(label, data[variant]), (label + '_matched_original', data[feature])]:
            fit(data[keep], x.loc[keep], values[keep], 'OLS', None, terms,
                {**tags, 'domain': 'context', 'endpoint': feature, 'specification': name, 'unit': 'feature units'}, tables)
    if study == 'ismini':
        for label, subset in [('abilities', data.dropna(subset=['MRT40', 'VSM24'])),
                              ('without_realistic', data[data.condition.ne('R')])]:
            matrix = base(subset, study, feature, cfg, context=True, ability=label == 'abilities')
            selected = [term for term in [*terms, 'MRT_per10', 'VSM_per10'] if term in matrix]
            fit(subset, matrix, subset[feature], 'OLS', None, selected,
                {**tags, 'domain': 'context', 'endpoint': feature, 'specification': label, 'unit': 'mm'}, tables)


def brightness(data, bins, tags, tables):
    joined = bins.merge(data[KEYS + ['stimulus', 'phase', 'observed_block_position']],
                        on=KEYS, validate='many_to_one')
    joined = joined[joined.eligible_bin_support & joined.median_pupil_mm.notna()].copy()
    for proxy in ['frame_brightness_mean', 'frame_brightness_lag_500ms_mean', 'gaze_local_brightness_mean']:
        sample = joined.dropna(subset=[proxy])
        matrix = pd.DataFrame({'Intercept': 1., 'Older': sample.age_group.eq('Older').astype(float),
                               'Part2': sample.phase.eq('Part2').astype(float),
                               'position': sample.observed_block_position - 2, 'support_10pp': (sample.support - .8) / .1,
                               'brightness_per_0_1': (sample[proxy] - .5) / .1})
        for field in ['stimulus', 'bin']:
            matrix = matrix.join(pd.get_dummies(sample[field], prefix=field, drop_first=True, dtype=float))
        fit(sample, matrix, sample.median_pupil_mm, 'OLS', None, ['Older', 'brightness_per_0_1'],
            {**tags, 'domain': 'brightness', 'endpoint': PUPIL, 'specification': proxy,
             'unit': 'mm'}, tables)


def performance(data, study, feature, endpoint, tags, cfg, tables):
    specification = tags['specification']
    sample = data.dropna(subset=[endpoint]).reset_index(drop=True)
    x = base(sample, study, feature, cfg, ability=specification == 'abilities')
    step = cfg['steps'][feature]
    gaze = (sample[feature] - sample[feature].mean()) / step
    if specification == 'local_brightness':
        x['local_brightness_per_0_1'] = (sample.local_brightness - .5) / .1
    if specification == 'legacy_gaze_support':
        quality = sample.overall_support_percent / 100 if study == 'ismini' else sample.overall_support_fraction
        x = base(sample.assign(pupil_support=quality), study, feature, cfg)
    if specification in ('within_between', 'secondary_within_between'):
        person_mean = gaze.groupby(sample.person_alias).transform('mean')
        full = x.assign(gaze_within=gaze - person_mean, gaze_between=person_mean)
        terms = ['gaze_within', 'gaze_between']
    else:
        full = x.assign(gaze=gaze)
        terms = ['gaze']
    y = sample[endpoint]
    scale = {**BOUNDS, **SECONDARY}[endpoint]
    diagnostic = specification == 'primary'
    mode = 'bounded' if scale and endpoint != 'jrd_mean_deg' and specification != 'identity' else 'OLS'
    scale = None if scale is None else scale[1]
    unit = {'turn_recall': 'recall points', 'jrd_mean_deg': 'degrees', 'log_rt': 'log milliseconds'}.get(
        endpoint, 'percentage points')
    if specification == 'ceiling':
        y, scale, unit = 100 * y.eq(7), 100, 'ceiling probability points'
    meta = {**tags, 'domain': 'performance', 'endpoint': endpoint, 'step': step, 'unit': unit}
    for label, design, selected in [('baseline', x, []), ('with_gaze', full, terms)]:
        fit(sample, design, y, mode, scale, selected, {**meta, 'model': label}, tables, residuals=diagnostic)


def measurement_views(data, feature):
    if feature == PUPIL:
        fields = {'loss_trimmed_feature': 'median_trim_near_losses_mm', 'binocular_feature': 'median_binocular_pupil_mm'}
    elif feature == AMPLITUDE:
        fields = {'boundary_local_feature': 'median_boundary_local_amplitude_deg'}
    else:
        fields = {'boundary_local_feature': 'mean_boundary_local_k', 'temporal_shape_feature': 'k_late_minus_early'}
    for name, field in fields.items():
        sample = data.dropna(subset=[field])
        yield (name, sample.assign(**{feature: sample[field]}))
        yield (name + '_matched_original', sample)


def k_fold_transform(data, pairs, tags, tables):
    def transform(train, repeat, fold):
        people = set(data.person_alias[train])
        train_rows = pairs[pairs.episode.isin(set(data.loc[train, KEY]))]
        if set(train_rows.person_alias) != people or train_rows.person_alias.isin(data.person_alias[~train]).any():
            raise ValueError('K scaling violates participant separation')
        fields = ['duration_ms', 'amplitude_deg']
        means, sds = train_rows[fields].mean(), train_rows[fields].std(ddof=1)
        if not sds.gt(0).all():
            raise ValueError('K training fold has zero scale')
        tables['k_fold_scales'].append({**tags, 'repeat': repeat, 'fold': fold, 'training_people': len(people),
                                        'training_pairs': len(train_rows), **means.add_suffix('_mean').to_dict(),
                                        **sds.add_suffix('_sd').to_dict()})
        d = (data.mean_paired_fixation_duration_ms - means.duration_ms) / sds.duration_ms
        a = (data.mean_amplitude_deg - means.amplitude_deg) / sds.amplitude_deg
        return (d - a).to_numpy()[:, None]
    return transform


def predict(data, study, feature, endpoint, tags, pairs, folds, cfg, tables):
    bounds = BOUNDS[endpoint]
    base_array = base(data, study, feature, cfg).drop(columns='Intercept').to_numpy(float)
    recalc = k_fold_transform(data, pairs[pairs.policy.eq(tags['policy'])], tags, tables) if feature == K else None
    gaze = data[[feature]].to_numpy(float) if recalc is None else None
    predictions = grouped_predictions(data, folds, base_array, gaze, cfg, KEY, endpoint,
                                      CONTEXT[study], bounds, fold_gaze=recalc)
    result, repeats = losses(predictions, cfg, 3 if study == 'rebecca' else 1, outcome=endpoint,
                             ceiling=7 if study == 'ismini' else None)
    tables['prediction_summary'].append({**tags, 'episodes': len(data), 'people': data.person_alias.nunique(), **result})
    tables['held_out_predictions'].append(predictions.assign(**tags))
    tables['prediction_repeats'].append(repeats.rename('mae_gain').reset_index().assign(**tags))


def describe(data, study, feature, tables):
    flag = FLAGS[feature]
    for policy, view in data.groupby('policy'):
        group_cols = ['age_group', 'stimulus'] if study == 'ismini' else ['condition', 'route']
        for group, subset in view.groupby(group_cols):
            keep = subset[subset[flag]]
            tables['coverage'].append({'study': study, 'policy': policy, 'feature': feature,
                                       **dict(zip(group_cols, group)), 'all_episodes': len(subset),
                                       'eligible_episodes': len(keep), 'people': keep.person_alias.nunique(),
                                       'median': keep[feature].median(), 'q25': keep[feature].quantile(.25),
                                       'q75': keep[feature].quantile(.75)})
    wide = data.pivot(index=KEY, columns='policy', values=[flag, feature])
    common = wide[wide[(flag, 'Strict')] & wide[(flag, 'Flexible')]]
    delta = (common[(feature, 'Strict')] - common[(feature, 'Flexible')]).abs()
    tables['measurement_policy_overlap'].append(dict(study=study, feature=feature, episodes=len(common),
                                                      median_abs_difference=delta.median(), p95_abs_difference=delta.quantile(.95)))


def measure(data, study, feature, ibins, pairs, folds, cfg, tables):
    describe(data, study, feature, tables)
    eligible = data[data[FLAGS[feature]]]
    strict, flexible = [eligible[eligible.policy.eq(policy)] for policy in POLICIES]
    shared = set(strict[KEY]) & set(flexible[KEY])
    for policy, sample in zip(POLICIES, [strict, flexible]):
        tags = {'study': study, 'feature': feature, 'policy': policy}
        same = sample[sample[KEY].isin(shared)]
        contextual(sample, study, feature, tags, cfg, tables)
        if study == 'ismini':
            brightness(sample, ibins, tags, tables)
        x = base(same, study, feature, cfg, context=True)
        fit(same, x, same[feature], 'OLS', None, ['Older', 'Mixed', 'Realistic'] if study == 'ismini' else [AGE, 'condition_B'],
            {**tags, 'domain': 'context', 'endpoint': feature, 'specification': 'common_policy', 'unit': 'feature units'}, tables)
        endpoints = ['turn_recall'] if study == 'ismini' else ['jrd_mean_deg', 'recognition_pp']
        for endpoint in endpoints:
            checks = [('primary', sample), ('common_policy', same), ('within_between', sample)]
            if study == 'ismini':
                checks += [('abilities', sample.dropna(subset=['MRT40', 'VSM24'])),
                           ('identity', sample), ('ceiling', sample), ('no_realistic', sample[sample.condition.ne('R')]),
                           ('local_brightness', sample.dropna(subset=['local_brightness']))]
            elif endpoint == 'jrd_mean_deg':
                checks.append(('recognition_restriction', sample[sample.recognition_hr_gt_half]))
            else:
                answered = sample[sample.recognition_trials.gt(sample.recognition_missing)].copy()
                answered[endpoint] = 100 * answered.recognition_correct / (answered.recognition_trials - answered.recognition_missing)
                checks.append(('answered_only', answered))
            checks.extend(measurement_views(sample, feature))
            if feature == PUPIL:
                checks.append(('legacy_gaze_support', sample))
            for label, subset in checks:
                performance(subset, study, feature, endpoint, {**tags, 'specification': label}, cfg, tables)
            for cohort, subset in [('policy_eligible', sample), ('common_policy', same)]:
                ordered = subset.sort_values(['person_alias', KEY]).reset_index(drop=True)
                predict(ordered, study, feature, endpoint, {**tags, 'endpoint': endpoint, 'cohort': cohort},
                        pairs, folds, cfg, tables)
        if study == 'rebecca':
            for endpoint in SECONDARY:
                checks = [('secondary', sample), ('secondary_common_policy', same),
                          ('secondary_within_between', sample)]
                checks.extend(measurement_views(sample, feature))
                for label, subset in checks:
                    performance(subset, study, feature, endpoint, {**tags, 'specification': label}, cfg, tables)


def run(root, out, cfg):
    sources = {}
    data, ibins, rbins, kbins, pairs, trial_audit = load(root, cfg, sources)
    tables = defaultdict(list)
    for study, frame in data.items():
        strata = 'age_group' if study == 'ismini' else 'condition'
        people = frame[['person_alias', strata]].drop_duplicates()
        if len(people) != (81 if study == 'ismini' else 59) or not people.person_alias.is_unique:
            raise ValueError('Participant registry has inconsistent strata')
        folds = split_participants(people, cfg, strata)
        tables['fold_assignments'].append(folds.assign(study=study))
        for feature in ([PUPIL] if study == 'ismini' else FLAGS):
            measure(frame, study, feature, ibins, pairs, folds, cfg, tables)
        save_table(out, study + '_analytical_ledger', frame)
    tables = {name: pd.concat(rows, ignore_index=True) if isinstance(rows[0], pd.DataFrame)
              else pd.DataFrame(rows) for name, rows in tables.items()}
    effects = tables['effects']
    for family, mask in {
        'context_main': effects.domain.eq('context') & effects.specification.eq('primary'),
        'context_shape': effects.domain.eq('context') & effects.specification.eq('age_shape_or_interaction') & effects.term.ne(AGE),
        'primary_performance': effects.domain.eq('performance') & effects.specification.eq('primary'),
        'secondary_performance': effects.domain.eq('performance') & effects.specification.eq('secondary'),
    }.items():
        for _, group in effects[mask & effects.policy.eq('Strict')].groupby('study'):
            effects.loc[group.index, 'holm_family'] = family
            effects.loc[group.index, 'p_holm'] = multipletests(group.p_value, method='holm')[1]
    for name, table in tables.items():
        save_table(out, name, table)
    draw(out, data, tables, ibins, rbins, kbins)
    if any(sha256(root / rel) != digest for rel, digest in sources.items()):
        raise ValueError('A frozen Stage B input changed')
    write_json(out / 'sources.json', sources)
    write_json(out / 'linkage_audit.json', trial_audit)
    failed = tables['diagnostics'].status.ne('estimated')
    return {'studies': list(data), 'eligible_measure_study_pairs': 4, 'association_effects': len(effects),
            'unsupported_fits': int(failed.sum()), 'prediction_comparisons': len(tables['prediction_summary']),
            'ismini_native_k_or_amplitude_analyzed': False}
