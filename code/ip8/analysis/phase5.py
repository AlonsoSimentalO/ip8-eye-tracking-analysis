"""Frozen-feature Phase 5 association analysis; no gaze extraction or score repair."""
from pathlib import Path
import collections
import importlib.metadata
import sys
import numpy as np
import pyarrow.parquet as pq
from scipy import stats
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import sha256, fingerprint
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import write_table, descriptive
from ip8.models.statistical.association import (
    design, collinearity, fit_association, estimates, contrast, cluster_ols,
    gls_equations, influence)


def prepare(rows, scaling, cfg):
    """Fixed person-score scaling and subset-specific between/within support."""
    by_person = collections.defaultdict(list)
    for row in rows: by_person[row['person_alias']].append(row['overall_support_percent'])
    means = {p: float(np.mean(v)) for p, v in by_person.items()}
    prepared = []
    for row in rows:
        result = dict(row)
        for field, term in [('MRT40', 'MRT_z'), ('VSM24', 'VSM_z')]:
            result[term] = (float(row[field])-scaling[field]['mean'])/scaling[field]['sample_sd']
        support = float(row['overall_support_percent']); mean = means[row['person_alias']]
        result['Support_between_10pp'] = (mean-cfg['quality_reference_percent'])/cfg['quality_unit_percentage_points']
        result['Support_within_10pp'] = (support-mean)/cfg['quality_unit_percentage_points']
        prepared.append(result)
    return prepared


def summarize_support(rows, model):
    result = []
    for age in ['Younger', 'Older']:
        for style in ['A', 'M', 'R']:
            group = [r for r in rows if r['age_group'] == age and r['condition'] == style]
            result.append({'model': model, 'age_group': age, 'condition': style,
                           'episodes': len(group), 'participants': len({r['person_alias'] for r in group}),
                           'people_one_episode_total': len({r['person_alias'] for r in group
                               if sum(x['person_alias'] == r['person_alias'] for x in rows) == 1})})
    return result


def derived_contrasts(fit, names, model):
    output = []
    for ability in ['MRT', 'VSM']:
        if ability+'_z' not in names: continue
        for age in ['Younger', 'Older']:
            vector = np.zeros(len(names)); vector[names.index(ability+'_z')] = 1
            if age == 'Older' and 'Older_x_'+ability in names:
                vector[names.index('Older_x_'+ability)] = 1
            output.append(contrast(fit, vector, age+'_'+ability+'_slope_per_SD'))
    if model == 'M6_age_rendering':
        for style, interaction in [('Abstract', None), ('Mixed', 'Older_x_Mixed'), ('Realistic', 'Older_x_Realistic')]:
            vector = np.zeros(len(names)); vector[names.index('Older')] = 1
            if interaction: vector[names.index(interaction)] = 1
            output.append(contrast(fit, vector, 'Older_minus_Younger_'+style+'_at_mean_abilities'))
    return output


def diagnostic_rows(fit, x, y, data, model, feature):
    records = []
    for i, row in enumerate(data):
        records.append({'model': model, 'feature': feature, 'media_interval_id': row['media_interval_id'],
                        'person_alias': row['person_alias'], 'age_group': row['age_group'],
                        'condition': row['condition'], 'observed': float(y[i]),
                        'marginal_fitted': float(fit['marginal'][i]),
                        'conditional_fitted': float(fit['conditional'][i]),
                        'conditional_residual': float(fit['residual'][i]),
                        'support_percent': row['overall_support_percent'],
                        'standardized_residual': float(fit['residual'][i]/np.sqrt(fit['residual_variance']))})
    summary = []
    for age in ['Younger', 'Older']:
        for style in ['A', 'M', 'R']:
            group = [r for r in records if r['age_group'] == age and r['condition'] == style]
            if not group: continue
            residual = np.array([r['conditional_residual'] for r in group])
            summary.append({'model': model, 'feature': feature, 'age_group': age, 'condition': style,
                            'episodes': len(group), 'residual_mean': float(residual.mean()),
                            'residual_SD': float(residual.std(ddof=1)) if len(group) > 1 else None,
                            'conditional_RMSE': float(np.sqrt(np.mean(residual**2))),
                            'absolute_standardized_above_3': sum(abs(r['standardized_residual']) > 3 for r in group)})
    return records, summary


def run_version(out, version, rows, scaling, common, cfg, extra_model_data=None):
    out.mkdir(parents=True)
    eligible = [r for r in rows if r['eligible']]
    source_registry = [{**r, 'phase5_registered': True,
                        'phase5_model_eligible': bool(r['eligible']),
                        'phase5_reason': cfg.get('eligibility_label','Phase4_eligible') if r['eligible'] else r['eligibility_reason']} for r in rows]
    write_table(out/'episode_registry', source_registry)
    tables = {name: [] for name in ['coefficients', 'contrasts', 'model_diagnostics', 'design_collinearity',
        'model_coverage', 'residuals', 'residual_by_age_style', 'random_intercepts',
        'primary_cluster_OLS', 'primary_influence', 'model_membership', 'ability_overlap']}
    attempts = {}; fitted = {}
    for model in cfg['models']:
        subset = eligible
        if model == 'S_common_M3': subset = [r for r in rows if r['media_interval_id'] in common]
        if model == 'S_no_realistic_M3': subset = [r for r in eligible if r['condition'] != 'R']
        if extra_model_data and model in extra_model_data: subset = extra_model_data[model]
        data = prepare(subset, scaling, cfg)
        x, names = design(data, model); groups = np.array([r['person_alias'] for r in data])
        if not np.isfinite(x).all(): raise ValueError('Nonfinite design; no silent row deletion')
        tables['model_coverage'] += summarize_support(data, model)
        tables['model_membership'] += [{'model': model, 'media_interval_id': r['media_interval_id'],
                                        'person_alias': r['person_alias'], 'MRT_z': r['MRT_z'], 'VSM_z': r['VSM_z'],
                                        'Support_between_10pp': r['Support_between_10pp'],
                                        'Support_within_10pp': r['Support_within_10pp'],
                                        **{field:r[field] for field in cfg['features']}} for r in data]
        tables['design_collinearity'] += [{'model': model, **r} for r in collinearity(x, names)]
        for feature in cfg['features']:
            y = np.array([r[feature] for r in data], dtype=float)
            if not np.isfinite(y).all(): raise ValueError('Nonfinite feature; no silent row deletion')
            fit, log = fit_association(x, y, groups, cfg)
            attempts[model+'/'+feature] = log
            record = {'model': model, 'feature': feature, 'episodes': len(y),
                      'participants': len(set(groups)), 'fixed_parameters': len(names),
                      'design_rank': int(np.linalg.matrix_rank(x)),
                      'design_condition_number': float(np.linalg.cond(x)),
                      'status': 'estimated' if fit else 'unsupported',
                      'estimator': fit['method'] if fit else 'none',
                      'attempts': len(log)}
            if fit:
                fitted[(model, feature)] = (fit, x, y, groups, names, data)
                tables['coefficients'] += [{'model': model, 'feature': feature, **r} for r in estimates(fit, names)]
                tables['contrasts'] += [{'model': model, 'feature': feature, **r} for r in derived_contrasts(fit, names, model)]
                residuals, by_group = diagnostic_rows(fit, x, y, data, model, feature)
                tables['residuals'] += residuals; tables['residual_by_age_style'] += by_group
                bounds=cfg.get('feature_bounds',{}).get(feature,[0,1])
                outside=None if model in cfg.get('unbounded_models',[]) else int(((fit['marginal']<bounds[0])|(fit['marginal']>bounds[1])).sum())
                record.update(residual_variance=fit['residual_variance'], random_intercept_variance=fit['intercept_variance'],
                              ICC=fit['icc'], converged=fit['converged'], valid_covariance=fit['valid_covariance'],
                              min_fixed_covariance_eigenvalue=float(np.linalg.eigvalsh(fit['cov']).min()),
                              marginal_predictions_outside_feature_bounds=outside,
                              standardized_residual_max_abs=float(max(abs(r['standardized_residual']) for r in residuals)),
                              residual_skewness=float(stats.skew(fit['residual'], bias=False)),
                              residual_excess_kurtosis=float(stats.kurtosis(fit['residual'], bias=False)))
                a, b = gls_equations(x, y, groups, fit['residual_variance'], fit['intercept_variance'])
                delta = float(np.max(np.abs(np.linalg.solve(a, b)-fit['beta'])))
                record['GLS_coefficient_crosscheck_max_abs'] = delta
                if delta > 1e-6: raise ValueError('Mixed-model fixed effects fail independent GLS crosscheck')
                tables['random_intercepts'] += [{'model': model, 'feature': feature, 'person_alias': g,
                                                'random_intercept': value} for g, value in fit['random'].items()]
                if not fit['random']:
                    tables['random_intercepts'].append({'model':model,'feature':feature,'person_alias':None,
                        'random_intercept':None,'status':'random_intercept_not_estimated_under_declared_fallback'})
                if model == cfg['primary_model']:
                    robust = cluster_ols(x, y, groups)
                    tables['primary_cluster_OLS'] += [{'feature': feature, **r} for r in estimates(robust, names)]
                    tables['primary_influence'] += [{'feature': feature, **r} for r in influence(fit, x, y, groups, names)]
            tables['model_diagnostics'].append(record)
            write_json(out/'optimizer_attempts.json', attempts)
            print(f'{version} {model} {feature}: {record["status"]}, {record["estimator"]}', flush=True)
    for age in ['Younger', 'Older']:
        persons = {r['person_alias']: r for r in eligible if r['age_group'] == age}
        for field in ['MRT40', 'VSM24']:
            tables['ability_overlap'].append({'age_group': age, 'variable': field,
                **descriptive([float(r[field]) for r in persons.values()])})
    for name, values in tables.items():
        if not values: raise ValueError('Missing expected deliverable: '+name)
        write_table(out/name, values)
    summary = {'version': version, 'registered_episodes': len(rows), 'eligible_episodes': len(eligible),
               'eligible_people': len({r['person_alias'] for r in eligible}),
               'model_fits_requested': len(cfg['models'])*len(cfg['features']),
               'models_estimated': len(fitted), 'fallback_fits': sum('OLS' in r.get('estimator', '') for r in tables['model_diagnostics']),
               'primary_model': cfg['primary_model'],
               'primary_coefficients': [r for r in tables['coefficients'] if r['model'] == cfg['primary_model']],
               'maximum_fixed_variance_deletion_change_in_SE': max(abs(r['change_in_full_SE']) for r in tables['primary_influence'] if r['change_in_full_SE'] is not None),
               'high_VIF_rows': sum(r['VIF_above_10'] for r in tables['design_collinearity'])}
    write_json(out/'summary.json', summary)
    return tables, summary, fitted


def run(root, out, config_path):
    root = Path(root); out = Path(out); cfg = load_json(config_path)
    guard = file_guard(root); write_json(out/'preservation_before.json', guard)
    inputs = {}
    def track(path): inputs[path.relative_to(root).as_posix()] = fingerprint(path)
    track(Path(config_path)); track(root/'requirements-stats.lock'); track(root/'pyproject.toml')
    source = root/cfg['phase4']; ledger = load_json(source/'run.json'); track(source/'run.json')
    if ledger['status'] != 'complete': raise ValueError('Phase 4 incomplete')
    if not all(sha256(source/n) == h for n, h in ledger['outputs'].items()): raise ValueError('Phase 4 seal failed')
    for n in ['validation.json', 'validity_evidence.json', 'protocol.json']: track(source/n)
    rows = {}; people = None
    for version in cfg['versions']:
        path = source/version/'episodes_all.parquet'; track(path)
        rows[version] = pq.read_table(path).to_pylist()
        path = source/version/'participants_all.parquet'; track(path)
        persons = pq.read_table(path).to_pylist()
        if people is None: people = persons
        if len(rows[version]) != 483 or len(persons) != 81: raise ValueError('Full registry scope changed')
        if len({r['media_interval_id'] for r in rows[version]}) != 483: raise ValueError('Duplicate episode key')
    ids = {v: {r['media_interval_id'] for r in values if r['eligible']} for v, values in rows.items()}
    if not ids['Strict'] <= ids['Flexible']: raise ValueError('Phase 4 eligibility changed')
    if len(ids['Strict']) != 226 or len(ids['Flexible']) != 313: raise ValueError('Eligibility count changed')
    scaling = {field: descriptive([float(p[field]) for p in people]) for field in ['MRT40', 'VSM24']}
    write_json(out/'score_scaling.json', scaling)
    write_json(out/'protocol.json', cfg)
    write_json(out/'environment.json', {'python': sys.version, 'executable': sys.executable,
        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}})
    # This file is written before fitting; thresholds and specifications are not selected from model results.
    write_json(out/'analysis_decisions_before_fit.json', {'decisions': cfg['decisions'],
        'source': cfg['phase4'], 'scope': {v: len(s) for v, s in ids.items()}, 'score_scaling': scaling})
    results = {v: run_version(out/v, v, rows[v], scaling, ids['Strict'], cfg) for v in cfg['versions']}
    from ip8.analysis.phase5_report import comparison, reports
    compared = comparison(out/'Comparison', results, cfg)
    from ip8.visualization.phase5 import figures, compare_figures
    for version in cfg['versions']: figures(out/version, version, *results[version], cfg)
    compare_figures(out/'Comparison', results, compared, cfg)
    reports(root, out, results, compared, cfg, scaling)
    filenames = {v: {p.relative_to(out/v).as_posix() for p in (out/v).rglob('*') if p.is_file()} for v in cfg['versions']}
    if filenames['Strict'] != filenames['Flexible']: raise ValueError('Deliverable parity failed')
    write_json(out/'deliverable_parity.json', {'passed': True, 'files': sorted(filenames['Strict'])})
    preservation = verify_guard(root, guard)
    intact = all(fingerprint(root/n) == old for n, old in inputs.items())
    seal_intact = all(sha256(source/n) == h for n, h in ledger['outputs'].items())
    checks = {'passed': preservation['passed'] and intact and seal_intact,
              'historical_preservation': preservation, 'consumed_inputs_unchanged': intact,
              'phase4_all_output_hashes_unchanged': seal_intact, 'phase4_outputs_checked': len(ledger['outputs']),
              'both_registries_483': True, 'no_new_gaze_features_or_raw_reading': True,
              'matched_deliverables': True, 'fitted_coefficients_independently_crosschecked_by_GLS': True,
              'further_phase_started': False}
    write_json(out/'source_manifest.json', inputs); write_json(out/'validation.json', checks)
    if not checks['passed']: raise ValueError('Preservation check failed')
    return {'versions': {v: result[1] for v, result in results.items()}, 'comparison': compared['summary'],
            'validation_passed': True, 'next_phase_started': False}
