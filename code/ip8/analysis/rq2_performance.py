"""Source-linked, bounded RQ2 immediate route-recall association workflow."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import importlib.metadata
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy import stats
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import supplied_table, write_table
from ip8.analysis.event_gate_report import records
from ip8.analysis.phase5 import prepare, diagnostic_rows
from ip8.models.statistical.association import (
    fit_association, estimates, contrast, collinearity, gls_equations,
    cluster_ols, influence)
from ip8.models.statistical.performance import (
    recall_score, observed_positions, score_support, performance_design,
    age_at_score, recall_slope)


def table(path, rows):
    """Use the shared paired writer with explicit nullable records."""
    if isinstance(rows, pd.DataFrame):
        rows = records(rows)
    return write_table(path, rows)


def source_gate(root, out, cfg, registry, track):
    """Verify preserved strings, original hashes, definition and exact link keys."""
    target = out/'A_sources'; target.mkdir()
    manifest_path = root/cfg['source_manifest']; track(manifest_path)
    manifest = pd.read_csv(manifest_path)
    all_scores, validation, source_rows = [], [], []
    people = registry.drop_duplicates('candidate_code').set_index('candidate_code')
    for suffix, age, expected in [('Young', 'Younger', 42), ('Older', 'Older', 39)]:
        relative = cfg['handover']+'/Data/Accuracy'+suffix+'.txt'
        path = root/relative; track(path)
        saved = manifest[manifest.destination == relative]
        if len(saved) != 1 or sha256(path) != saved.iloc[0].sha256:
            raise ValueError('Supplied score source failed historical SHA-256 seal')
        archive = root/saved.iloc[0].source_file
        # Hash only the two consumed archive members, without extracting the archive.
        with ZipFile(archive) as z:
            digest = hashlib.sha256(z.read(saved.iloc[0].zip_member)).hexdigest()
        if digest != saved.iloc[0].sha256:
            raise ValueError('Source copy and original archive member differ')
        parsed, extra = supplied_table(path)
        view_path = root/cfg['source_views']/('Data__Accuracy'+suffix+'.parquet'); track(view_path)
        view = pd.read_parquet(view_path).set_index('candidate_code')
        if len(parsed) != expected or len(view) != expected or not extra:
            raise ValueError('Supplied cohort/source shape changed')
        for row in parsed:
            code = row['candidate_code']; p = people.loc[code]
            if p.age_group != age:
                raise ValueError('Source age and frozen participant mapping disagree')
            for stimulus in cfg['stimuli']:
                field = stimulus+'VSpathturns7'; text = row[field]
                if str(view.loc[code, field]) != text:
                    raise ValueError('Frozen source view differs from original score string')
                all_scores.append({'candidate_code': code, 'person_alias': p.person_alias,
                    'age_group': age, 'stimulus': stimulus, 'route': stimulus[:2], 'condition': stimulus[2],
                    'turn_recall': recall_score(text), 'source_string': text,
                    'source_file': relative, 'source_sha256': digest,
                    'source_csv_record_ordinal': row['source_csv_record_ordinal'],
                    'source_export_row_index': row['_source_row_index'], 'source_field': field,
                    'stage': 'W0_immediate_after_video', 'score_status': 'supplied_historical_not_independently_rescored',
                    'human_identity_status': str(p.native_person_link_status)})
        validation.append({'source_file': relative, 'rows': len(parsed), 'score_cells': len(parsed)*6,
                           'archive_member': saved.iloc[0].zip_member, 'sha256': digest,
                           'original_archive_member_agrees': True, 'source_view_exact_string_agreement': True})
        source_rows.append({k: str(saved.iloc[0][k]) for k in manifest.columns})
    scores = pd.DataFrame(all_scores)
    if len(scores) != 486 or scores.duplicated(['candidate_code', 'stimulus']).any():
        raise ValueError('Expected exactly 486 unique supplied score cells')
    if set(scores.candidate_code) != set(registry.candidate_code):
        raise ValueError('Source scores and capture cohort differ')
    linked = scores.merge(registry[['candidate_code', 'stimulus', 'media_interval_id',
        'recording_id', 'native_participant_id', 'phase', 'observed_block_position', 'start_us', 'stop_us']],
        how='left', on=['candidate_code', 'stimulus'], validate='one_to_one', indicator=True)
    linked['gaze_link_status'] = linked['_merge'].map({'both': 'exact_native_interval_after_inferred_person_link',
        'left_only': 'score_without_captured_learning_interval', 'right_only': 'unexpected'}).astype(str)
    linked = linked.drop(columns='_merge')
    missing = linked[linked.media_interval_id.isna()]
    if len(missing) != 3 or set(missing.candidate_code) != {'O08'} or set(missing.stimulus) != {'P1A', 'P1R', 'P2M'}:
        raise ValueError('Unexpected score-to-gaze mismatch; stop rather than fill')
    table(target/'supplied_scores', scores); table(target/'score_linkage', linked)
    table(target/'scores_without_gaze', missing); table(target/'source_manifest', source_rows)
    fields_path = root/cfg['survey_fields']; track(fields_path)
    fields = pd.read_csv(fields_path).fillna('')
    definitions = []
    for stimulus in cfg['stimuli']:
        for language, end in [('EN', ''), ('DE', '_DE')]:
            subset = fields[(fields.survey_key == 'ismini:'+stimulus+end) &
                            fields.column_index.isin(range(26, 39, 2))]
            if len(subset) != 7 or set(subset.role) != {'response'}:
                raise ValueError('Seven immediate intersection fields not verified')
            definitions.extend({'stimulus': stimulus, 'language': language,
                'source_field': stimulus+'VSpathturns7', 'field_id': r.field_id,
                'column_index': int(r.column_index), 'question_text': r.question_text,
                'evidence_role': 'administered item layout; not independent answer rescoring'}
                for r in subset.itertuples())
    table(target/'questionnaire_definition_trace', definitions)
    doc = root/cfg['handover']/'READ_ME.docx'; track(doc)
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(doc) as z:
        xml = ET.fromstring(z.read('word/document.xml'))
    paragraphs = [''.join(t.text or '' for t in p.findall('.//w:t', ns)) for p in xml.findall('.//w:p', ns)]
    if not all(any(s+'VSpathturns7' in p for p in paragraphs) for s in cfg['stimuli']):
        raise ValueError('Historical task dictionary does not document all six supplied fields')
    excerpts = [{'paragraph_index_zero_based': i, 'text': p} for i, p in enumerate(paragraphs)
                if i in range(24, 39) or i in range(123, 133) or i in range(55, 63)]
    write_json(target/'dictionary_evidence.json', {'source': str(doc.relative_to(root)), 'paragraphs': excerpts})
    table(target/'data_dictionary', [{'variable': 'turn_recall', 'source_field': s+'VSpathturns7',
        'stimulus': s, 'range': 'integer 0-7', 'units': 'supplied historical score points; maximum 7',
        'stage': 'W0 immediate after corresponding video', 'method': 'byte-preserved named-column import; no score recomputation',
        'caveat': 'Answer key, historical weighting/cleaning and raw response rescoring not independently validated'} for s in cfg['stimuli']])
    write_json(target/'validation.json', {'passed': True, 'source_rows': 81, 'score_cells': 486,
        'exact_source_view_cells': 486, 'linked_intervals': 483, 'scores_without_gaze': 3,
        'questionnaire_item_fields': len(definitions), 'sources': validation,
        'unclassified_native_intervals': 'Four remain separate in frozen reconstruction; not reassigned'})
    # A source-level historical summary check is not a new analytical outcome.
    benchmarks = []
    for style, published_mean, published_sd in [('A', 56.3, 22.4), ('M', 71.3, 23.2), ('R', 61.8, 18.6)]:
        averages = scores[scores.condition == style].groupby('person_alias').turn_recall.mean()*100/7
        benchmarks.append({'condition': style, 'people': len(averages), 'supplied_route_mean_percent': float(averages.mean()),
            'supplied_route_sample_SD_percent': float(averages.std(ddof=1)), 'reported_mean_percent': published_mean,
            'reported_SD_percent': published_sd,
            'source': 'Ismini synopsis Table 1, printed p32 / PDF p44; scoring review 2026-11-11',
            'interpretation': 'Historical all81 initial recall benchmark; agreement is consistency evidence, not raw rescoring validation'})
    table(target/'historical_benchmark', benchmarks)
    return scores


def overlap_tables(folder, registry, cfg):
    """Freeze score-only support and composition before estimating associations."""
    counts, summaries, composition = [], [], []
    for scope in ['All_captured', 'Eligible']:
        subset = registry if scope == 'All_captured' else registry[registry.eligible]
        counts += [{'scope': scope, **r} for r in score_support(subset, cfg['stimuli'], cfg['minimum_people_per_age_per_stimulus_score'])]
        for stimulus in cfg['stimuli']:
            for age in ['Younger', 'Older']:
                cell = subset[(subset.stimulus == stimulus) & (subset.age_group == age)]
                summaries.append({'scope': scope, 'stimulus': stimulus, 'age_group': age, 'episodes': len(cell),
                    'participants': int(cell.person_alias.nunique()), 'score_mean': float(cell.turn_recall.mean()),
                    'score_SD': float(cell.turn_recall.std(ddof=1)), 'score7_ceiling_n': int(cell.turn_recall.eq(7).sum()),
                    'median_support_percent': float(cell.overall_support_percent.median()),
                    'median_observed_position': float(cell.observed_block_position.median())})
    for age in ['Younger', 'Older']:
        people = registry[registry.age_group == age].drop_duplicates('person_alias')
        selected = registry[registry.eligible & (registry.age_group == age)].drop_duplicates('person_alias')
        composition.append({'age_group': age, 'registered_people': len(people), 'eligible_people': len(selected),
            'MRT40_all_mean': float(people.MRT40.mean()), 'MRT40_eligible_mean': float(selected.MRT40.mean()),
            'VSM24_all_mean': float(people.VSM24.mean()), 'VSM24_eligible_mean': float(selected.VSM24.mean()),
            'people_without_eligible_episodes': len(people)-len(selected)})
    table(folder/'score_support', counts); table(folder/'performance_summary', summaries)
    table(folder/'participant_composition', composition)
    return pd.DataFrame(counts)


def fit_version(folder, version, registry, common, scaling, cfg):
    """Reuse estimation/diagnostics; only the fixed performance design is new."""
    keys = ['coefficients', 'age_contrasts', 'recall_slopes', 'model_diagnostics', 'design_collinearity',
            'model_membership', 'residuals', 'residual_by_age_style', 'random_intercepts',
            'primary_cluster_OLS', 'cluster_OLS_age_contrasts', 'primary_influence', 'contrast_cell_support']
    tables = {key: [] for key in keys}; attempts = {}
    (folder/'covariance').mkdir()
    for model in cfg['models']:
        subset = registry[registry.eligible].copy()
        if model == 'S_common': subset = registry[registry.media_interval_id.isin(common)]
        if model == 'S_no_realistic': subset = subset[subset.condition != 'R']
        if model == 'S_abstract': subset = subset[subset.condition == 'A']
        data = prepare(records(subset), scaling, cfg)
        x, names = performance_design(data, model, cfg)
        groups = np.array([r['person_alias'] for r in data])
        if not np.isfinite(x).all(): raise ValueError('Nonfinite fixed design; no silent row deletion')
        tables['model_membership'] += [{'model': model, 'media_interval_id': r['media_interval_id'],
            'person_alias': r['person_alias'], 'stimulus': r['stimulus'], 'turn_recall': r['turn_recall'],
            'observed_block_position': r['observed_block_position'], 'Support_between_10pp': r['Support_between_10pp'],
            'Support_within_10pp': r['Support_within_10pp'], 'MRT_z': r['MRT_z'], 'VSM_z': r['VSM_z'],
            **{f: r[f] for f in cfg['features']}} for r in data]
        tables['design_collinearity'] += [{'model': model, **r} for r in collinearity(x, names)]
        cells = score_support(subset, cfg['stimuli'], cfg['minimum_people_per_age_per_stimulus_score'])
        tables['contrast_cell_support'] += [{'model': model, **r} for r in cells]
        for feature in cfg['features']:
            y = np.array([r[feature] for r in data], float)
            if not np.isfinite(y).all(): raise ValueError('Nonfinite endpoint; no silent row deletion')
            fit, log = fit_association(x, y, groups, cfg)
            attempts[model+'/'+feature] = log
            diagnostic = {'model': model, 'feature': feature, 'episodes': len(y), 'participants': len(set(groups)),
                'fixed_parameters': len(names), 'design_rank': int(np.linalg.matrix_rank(x)),
                'condition_number': float(np.linalg.cond(x)), 'status': 'estimated' if fit else 'unsupported',
                'attempts': len(log), 'estimator': fit['method'] if fit else 'none'}
            if fit:
                context = {'model': model, 'feature': feature}
                tables['coefficients'] += [{**context, **r} for r in estimates(fit, names)]
                for score in range(8):
                    cells_at = [c for c in cells if c['turn_recall'] == score and c['supported']]
                    tables['age_contrasts'].append({**context, 'turn_recall': score,
                        'supported_contexts': ','.join(c['stimulus'] for c in cells_at),
                        'supported': bool(cells_at), 'pooled_across_contexts': True,
                        **contrast(fit, age_at_score(names, score, cfg['score_center']), 'Older_minus_Younger')})
                for age in ['Younger', 'Older']:
                    tables['recall_slopes'].append({**context, 'age_group': age,
                        **contrast(fit, recall_slope(names, age), age+'_recall_slope_per_point')})
                residuals, grouped = diagnostic_rows(fit, x, y, data, model, feature)
                tables['residuals'] += residuals; tables['residual_by_age_style'] += grouped
                a, b = gls_equations(x, y, groups, fit['residual_variance'], fit['intercept_variance'])
                delta = float(np.max(np.abs(np.linalg.solve(a, b)-fit['beta'])))
                if delta > 1e-6: raise ValueError('Independent GLS coefficient crosscheck failed')
                upper = np.sqrt(.5) if feature == 'rms_spatial_dispersion' else 1
                diagnostic.update(ICC=fit['icc'], random_intercept_variance=fit['intercept_variance'],
                    residual_variance=fit['residual_variance'], converged=fit['converged'],
                    valid_covariance=fit['valid_covariance'], GLS_coefficient_crosscheck_max_abs=delta,
                    covariance_min_eigenvalue=float(np.linalg.eigvalsh(fit['cov']).min()),
                    marginal_fitted_outside_bounds=int(((fit['marginal'] < 0) | (fit['marginal'] > upper)).sum()),
                    residual_skewness=float(stats.skew(fit['residual'], bias=False)),
                    residual_excess_kurtosis=float(stats.kurtosis(fit['residual'], bias=False)),
                    maximum_absolute_standardized_residual=float(max(abs(r['standardized_residual']) for r in residuals)))
                tables['random_intercepts'] += [{**context, 'person_alias': str(g), 'random_intercept': v}
                    for g, v in fit['random'].items()]
                np.savez_compressed(folder/'covariance'/(model+'_'+feature+'.npz'), beta=fit['beta'],
                    covariance=fit['cov'], names=np.array(names), critical=fit['critical'],
                    response=y, design=x, groups=groups,
                    media_interval_id=np.array([r['media_interval_id'] for r in data]))
                if model == cfg['primary_model']:
                    robust = cluster_ols(x, y, groups)
                    tables['primary_cluster_OLS'] += [{'feature': feature, **r} for r in estimates(robust, names)]
                    tables['cluster_OLS_age_contrasts'] += [{'feature': feature, 'turn_recall': s,
                        **contrast(robust, age_at_score(names, s), 'Older_minus_Younger')} for s in range(8)]
                    tables['primary_influence'] += [{'feature': feature, **r} for r in influence(fit, x, y, groups, names)]
            tables['model_diagnostics'].append(diagnostic)
            write_json(folder/'optimizer_attempts.json', attempts)
            print(f'{version} {model} {feature}: {diagnostic["status"]}, {diagnostic["estimator"]}', flush=True)
    for key, rows in tables.items(): table(folder/key, pd.DataFrame(rows))
    return tables


def run(root, out, cfgpath):
    root, out = Path(root), Path(out); cfg = load_json(cfgpath)
    guard = file_guard(root); inputs, seals = {}, {}
    write_json(out/'preservation_before.json', guard)
    def track(path):
        path = Path(path); inputs[path.relative_to(root).as_posix()] = fingerprint(path)
    track(cfgpath)
    # Verify every sealed file in the four consumed prior analyses, without changing them.
    for name in cfg['frozen_runs']:
        path = root/name; track(path/'run.json'); manifest = load_json(path/'run.json')
        if manifest['status'] != 'complete': raise ValueError('Frozen analysis not complete: '+name)
        for relative, expected in manifest['outputs'].items():
            p = path/relative
            if sha256(p) != expected: raise ValueError('Frozen output seal failed: '+str(p))
            seals[p.relative_to(root).as_posix()] = expected
    source = root/cfg['global_source']
    track(source/'score_scaling.json'); scaling = load_json(source/'score_scaling.json')
    registries = {}
    for version in cfg['versions']:
        path = source/version/'episode_registry.parquet'; track(path)
        registries[version] = observed_positions(pd.read_parquet(path))
    if set(registries['Strict'].media_interval_id) != set(registries['Flexible'].media_interval_id):
        raise ValueError('Frozen policies have different full capture registries')
    scores = source_gate(root, out, cfg, registries['Strict'], track)
    common = set(registries['Strict'].loc[registries['Strict'].eligible, 'media_interval_id'])
    if not common <= set(registries['Flexible'].loc[registries['Flexible'].eligible, 'media_interval_id']):
        raise ValueError('Strict eligible episodes not a subset of Flexible')
    tables, supports, coverage = {}, {}, []
    for version in cfg['versions']:
        folder = out/version; folder.mkdir()
        registry = registries[version].merge(scores[['candidate_code', 'stimulus', 'turn_recall', 'source_string',
            'source_file', 'source_field', 'source_sha256', 'source_csv_record_ordinal']].rename(columns={
                k: 'recall_'+k for k in ['source_string', 'source_file', 'source_field', 'source_sha256', 'source_csv_record_ordinal']}),
            on=['candidate_code', 'stimulus'], how='left', validate='one_to_one')
        if len(registry) != 483 or registry.turn_recall.isna().any():
            raise ValueError('Analytical registry failed one-to-one score linkage')
        registries[version] = registry
        table(folder/'episode_registry', registry)
        supports[version] = overlap_tables(folder, registry, cfg)
        for stimulus in cfg['stimuli']:
            for age in ['Younger', 'Older']:
                group = registry[(registry.stimulus == stimulus) & (registry.age_group == age)]
                coverage.append({'version': version, 'age_group': age, 'stimulus': stimulus,
                    'captured': len(group), 'eligible': int(group.eligible.sum()),
                    'source_score_n': int(((scores.stimulus == stimulus) & (scores.age_group == age)).sum())})
    comparison = out/'Comparison'; comparison.mkdir()
    table(comparison/'coverage', coverage)
    # This checkpoint fixes all support decisions before any new outcome association fit.
    write_json(out/'support_frozen_before_associations.json', {
        'support_tables_sha256': {v: sha256(out/v/'score_support.parquet') for v in cfg['versions']},
        'common_episode_count': len(common), 'minimum_each_age': cfg['minimum_people_per_age_per_stimulus_score'],
        'policy': 'Minimal local redundancy display only. All eligible episodes used; no gaze-dependent threshold.'})
    write_json(out/'applied_protocol.json', cfg)
    for version in cfg['versions']:
        tables[version] = fit_version(out/version, version, registries[version], common, scaling, cfg)
    from ip8.visualization.rq2_performance import figures
    from ip8.analysis.rq2_performance_report import report
    figures(out, registries, supports, tables, cfg)
    summary = report(out, registries, supports, tables, cfg)
    unchanged = verify_guard(root, guard)
    for relative, expected in inputs.items():
        if fingerprint(root/relative) != expected: raise ValueError('Consumed input changed: '+relative)
    for relative, expected in seals.items():
        if sha256(root/relative) != expected: raise ValueError('Prior frozen analysis changed: '+relative)
    if not unchanged['passed']: raise ValueError('Protected originals changed')
    write_json(out/'inputs.json', inputs)
    write_json(out/'preservation.json', {**unchanged, 'consumed_files_SHA256_unchanged': len(inputs),
        'prior_frozen_output_seals_unchanged': len(seals)})
    write_json(out/'environment.json', {'python': sys.version, 'packages': {p: importlib.metadata.version(p)
        for p in ['numpy', 'pandas', 'pyarrow', 'scipy', 'statsmodels', 'matplotlib']}})
    write_json(out/'summary.json', summary)
    return summary
