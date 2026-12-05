"""Execute ability-conditioned RQ2 A-D using frozen features and model designs."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import importlib.metadata
import numpy as np
import pandas as pd
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records
from ip8.analysis.phase5 import prepare
from ip8.models.statistical.association import design, fit_association, estimates, contrast
from ip8.models.statistical.ability_contrasts import support, anchor, age_vector


def unique_people(registry):
    for field in ['MRT40', 'VSM24', 'age_group']:
        if (registry.groupby('person_alias')[field].nunique() > 1).any():
            raise ValueError('Within-person score/age inconsistency')
    rows = registry.drop_duplicates('person_alias')[['person_alias', 'age_group', 'MRT40', 'VSM24']].copy()
    counts = registry.groupby('person_alias').agg(eligible_episodes=('media_interval_id', 'size'),
                                                median_support_percent=('overall_support_percent', 'median'))
    return rows.merge(counts, on='person_alias', validate='one_to_one')


def overlap(out, cfg, family, version, registry, membership, all_people, scaling):
    groups = {'primary': registry[registry.eligible]}
    for model in ['S_common_M3', 'S_no_realistic_M3']:
        keys = membership.loc[membership.model == model, 'media_interval_id']
        groups[model] = registry[registry.media_interval_id.isin(keys)]
    for style in ['A', 'M', 'R']:
        groups[style] = groups['primary'][groups['primary'].condition == style]
    audits, profiles_all, local_members, person_rows, coverage = [], [], [], [], []
    primary_people = unique_people(groups['primary'])
    observed_profiles = np.unique(primary_people[['MRT40', 'VSM24']].to_numpy(float), axis=0)
    primary_rows = None
    for context, subset in groups.items():
        people = unique_people(subset)
        person_rows.extend({'family': family, 'version': version, 'context': context, **r} for r in people.to_dict('records'))
        for radius in cfg['support_radii_points']:
            scored = support(observed_profiles, people, radius, cfg['minimum_local_people_per_age'])
            if context == 'primary' and radius == cfg['primary_support_radius_points']: primary_rows = scored
            profiles_all.extend({'family': family, 'version': version, 'context': context, **r} for r in scored)
            supported = [r for r in scored if r['supported']]
            associated = set()
            for profile in supported:
                local = people[(people.MRT40-profile['MRT40']).abs().le(radius) &
                               (people.VSM24-profile['VSM24']).abs().le(radius)]
                associated.update(local.person_alias)
                if radius == cfg['primary_support_radius_points']:
                    local_members.extend({'family': family, 'version': version, 'context': context,
                        'profile_MRT40': profile['MRT40'], 'profile_VSM24': profile['VSM24'], **r} for r in local.to_dict('records'))
            audits.append({'family': family, 'version': version, 'context': context, 'radius_points': radius,
                           'eligible_episodes': len(subset), 'eligible_people': len(people),
                           'Younger_people': int((people.age_group == 'Younger').sum()),
                           'Older_people': int((people.age_group == 'Older').sum()),
                           'supported_observed_profiles': len(supported), 'people_near_any_supported_profile': len(associated),
                           'screen_role': 'descriptive minimal redundancy; not a power or equivalence guarantee'})
        for person in all_people.to_dict('records'):
            rows = subset[subset.person_alias == person['person_alias']]
            coverage.append({'family': family, 'version': version, 'context': context, **person,
                             'eligible_episodes': len(rows), 'has_eligible_episode': bool(len(rows))})
    return {'people': primary_people, 'primary_rows': primary_rows, 'audits': audits, 'profiles': profiles_all,
            'local_members': local_members, 'person_rows': person_rows, 'coverage': coverage, 'groups': groups}


def recover(out, source, version, feature, model, registry, membership, cfg, track):
    """Reproduce only a frozen fit whose full covariance was not serialized."""
    context = {'version': version, 'feature': feature, 'model': model}
    rows = membership[membership.model == model].copy()
    indexed = registry.set_index('media_interval_id')
    original = [dict(indexed.loc[key], media_interval_id=key) for key in rows.media_interval_id]
    data = prepare(original, load_json(source/'score_scaling.json'), cfg)
    for field in ['MRT_z', 'VSM_z', 'Support_between_10pp', 'Support_within_10pp']:
        if not np.allclose([r[field] for r in data], rows[field], atol=1e-12, rtol=0):
            raise ValueError('Frozen model design changed: '+field)
    x, names = design(data, model); y = np.array([r[feature] for r in data]); groups = np.array([r['person_alias'] for r in data])
    if feature in rows and not np.array_equal(y, rows[feature].to_numpy()): raise ValueError('Frozen response differs')
    fit, attempts = fit_association(x, y, groups, cfg)
    if fit is None: raise ValueError('Original model covariance cannot be reproduced')
    p = source/version/'coefficients.parquet'; track(p)
    saved = pd.read_parquet(p); saved = saved[(saved.model == model) & (saved.feature == feature)].set_index('term')
    actual = estimates(fit, names)
    maximum = max(abs(r[field]-float(saved.loc[r['term'], field])) for r in actual for field in ['estimate', 'standard_error', 'lower_95', 'upper_95'])
    if maximum > 1e-5: raise ValueError('Original fit reproduction failed: '+str(maximum))
    path = out/'covariance'/version
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path/(feature+'_'+model+'.npz'), beta=fit['beta'], covariance=fit['cov'], names=np.array(names),
                        critical=fit['critical'], response=y, design=x, groups=groups)
    write_json(path/(feature+'_'+model+'_attempts.json'), attempts)
    return fit, names, {**context, 'episodes': len(y), 'people': len(set(groups)), 'maximum_original_estimate_SE_interval_error': maximum,
                        'estimator': fit['method'], 'reproduction_only': True}


def run(root, out, cfgpath):
    root, out = Path(root), Path(out); cfg = load_json(cfgpath)
    guard = file_guard(root); inputs, seals = {}, {}
    write_json(out/'preservation_before.json', guard)
    def track(p):
        p = Path(p); key = p.relative_to(root).as_posix()
        if key not in inputs: inputs[key] = fingerprint(p)
    track(cfgpath); track(root/cfg['plan']); track(root/cfg['participants']); track(root/'requirements-stats.lock')
    all_people = pd.read_parquet(root/cfg['participants'])[['person_alias', 'age_group', 'MRT40', 'VSM24']]
    if len(all_people) != 81 or all_people.person_alias.nunique() != 81: raise ValueError('Registered people changed')
    tables = {name: [] for name in ['support_audit', 'profile_support', 'local_person_membership', 'person_coverage',
        'eligible_people', 'score_curve_support', 'conditional_contrasts', 'covariance_reproduction',
        'sensitivity_age_contrasts', 'rendering_age_contrasts', 'estimator_age_sensitivity', 'anchor_choices']}
    sources, overlap_results = {}, {}
    write_json(out/'protocol_before_new_contrasts.json', cfg)
    write_json(out/'environment.json', {'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}})
    for family, sourcepath in cfg['sources'].items():
        source = root/sourcepath; track(source/'run.json'); seal = load_json(source/'run.json')
        if seal['status'] != 'complete' or not all(sha256(source/n) == h for n, h in seal['outputs'].items()):
            raise ValueError('Frozen source seal failed')
        seals[sourcepath] = seal['outputs']
        protocol = source/cfg['source_protocols'][family]; track(protocol); modelcfg = load_json(protocol)
        track(source/'score_scaling.json'); scaling = load_json(source/'score_scaling.json')
        for version in cfg['versions']:
            parts = {}
            for name in ['episode_registry', 'model_membership', 'coefficients', 'contrasts', 'model_diagnostics', 'primary_cluster_OLS']:
                p = source/version/(name+'.parquet'); track(p); parts[name] = pd.read_parquet(p)
            registry, members = parts['episode_registry'], parts['model_membership']
            if len(registry) != 483: raise ValueError('Full episode registry changed')
            result = overlap(out, cfg, family, version, registry, members, all_people, scaling)
            overlap_results[(family, version)] = result
            sources[(family, version)] = (source, modelcfg, scaling, parts)
            for target, key in [('support_audit', 'audits'), ('profile_support', 'profiles'), ('local_person_membership', 'local_members'),
                                ('person_coverage', 'coverage'), ('eligible_people', 'person_rows')]:
                tables[target].extend(result[key])
    # Stage A is persisted before any covariance recovery or new contrast evaluation.
    for name in ['support_audit', 'profile_support', 'local_person_membership', 'person_coverage', 'eligible_people']:
        write_table(out/'A_support'/name, records(pd.DataFrame(tables[name])))
    for family in cfg['sources']:
        source, modelcfg, scaling, _ = sources[(family, 'Strict')]
        strict = overlap_results[(family, 'Strict')]
        supported = [r for r in strict['primary_rows'] if r['supported']]
        chosen = anchor([[r['MRT40'], r['VSM24']] for r in supported], scaling)
        tables['anchor_choices'].append({'family': family, 'status': 'supported_anchor' if chosen is not None else 'no_primary_joint_support',
                                         'MRT40': float(chosen[0]) if chosen is not None else None,
                                         'VSM24': float(chosen[1]) if chosen is not None else None})
        if chosen is None: continue
        for version in cfg['versions']:
            source, modelcfg, scaling, parts = sources[(family, version)]
            people = overlap_results[(family, version)]['people']
            common = {'family': family, 'version': version}
            for feature in cfg['features'][family]:
                for model, focal, bounds in [('M4_age_MRT', 'MRT40', (4, 40)), ('M5_age_VSM', 'VSM24', (-4, 24))]:
                    profiles = np.tile(chosen, (bounds[1]-bounds[0]+1, 1)); profiles[:, 0 if focal == 'MRT40' else 1] = np.arange(bounds[0], bounds[1]+1)
                    checked = support(profiles, people, cfg['primary_support_radius_points'], cfg['minimum_local_people_per_age'])
                    tables['score_curve_support'].extend({**common, 'feature': feature, 'model': model, 'focal': focal, **row} for row in checked)
                    if not any(r['supported'] for r in checked): continue
                    fit, names, reproduction = recover(out, source, version, feature, model, parts['episode_registry'],
                                                       parts['model_membership'], modelcfg, track)
                    tables['covariance_reproduction'].append(reproduction)
                    for row in checked:
                        if not row['supported']: continue
                        vector = age_vector(names, model, row['MRT40'], row['VSM24'], scaling)
                        value = contrast(fit, vector, 'Older_minus_Younger_at_equal_scores')
                        tables['conditional_contrasts'].append({**common, 'feature': feature, 'model': model, 'focal': focal,
                            **row, **value, 'interval_role': 'pointwise exploratory; no practical equivalence decision',
                            'target': 'same scores, design and quality; population fixed-effect contrast; no human matching'})
                    print('Recovered original covariance: '+version+' '+feature+' '+model, flush=True)
                for model, context in [('M3_quality', 'primary'), ('S_common_M3', 'S_common_M3'), ('S_no_realistic_M3', 'S_no_realistic_M3')]:
                    subset = unique_people(overlap_results[(family, version)]['groups'][context])
                    screen = support([chosen], subset, cfg['primary_support_radius_points'], cfg['minimum_local_people_per_age'])[0]
                    row = parts['coefficients'][(parts['coefficients'].feature == feature) & (parts['coefficients'].model == model) & (parts['coefficients'].term == 'Older')].iloc[0]
                    tables['sensitivity_age_contrasts'].append({**common, 'feature': feature, 'context': context,
                        **row.to_dict(), **screen, 'reused_original_constant_age_contrast': True})
                for style, term in [('A', 'Older_minus_Younger_Abstract_at_mean_abilities'), ('M', 'Older_minus_Younger_Mixed_at_mean_abilities'), ('R', 'Older_minus_Younger_Realistic_at_mean_abilities')]:
                    subset = unique_people(overlap_results[(family, version)]['groups'][style])
                    screen = support([chosen], subset, cfg['primary_support_radius_points'], cfg['minimum_local_people_per_age'])[0]
                    rows = parts['contrasts'][(parts['contrasts'].feature == feature) & (parts['contrasts'].model == 'M6_age_rendering') & (parts['contrasts'].term == term)]
                    if len(rows) != 1: raise ValueError('Frozen M6 contrast missing')
                    tables['rendering_age_contrasts'].append({**common, 'feature': feature, 'condition': style, **rows.iloc[0].to_dict(),
                        **screen, 'age_contrast_invariant_to_abilities_under_M6': True})
                screen = support([chosen], people, cfg['primary_support_radius_points'], cfg['minimum_local_people_per_age'])[0]
                robust = parts['primary_cluster_OLS']
                row = robust[(robust.feature == feature) & (robust.term == 'Older')].iloc[0]
                tables['estimator_age_sensitivity'].append({**common, **row.to_dict(), **screen,
                    'reused_original_primary_cluster_OLS': True})
    for name in ['anchor_choices', 'score_curve_support', 'conditional_contrasts', 'covariance_reproduction', 'sensitivity_age_contrasts', 'rendering_age_contrasts', 'estimator_age_sensitivity']:
        if tables[name]: write_table(out/'B_contrasts'/name, records(pd.DataFrame(tables[name])))
    write_json(out/'C_similarity_decision.json', {'status': 'unresolved_no_independently_justified_margin',
        'formal_equivalence_tests': 0, 'decision': 'No project evidence defines a scientifically negligible difference for these four metrics. Numerical precision, decoder agreement and processing stability are not cognitive similarity margins. Report supported contrasts and uncertainty, without TOST, post-hoc margins or claims of equivalence.'})
    from ip8.visualization.rq2 import figures
    figures(out, cfg, tables, overlap_results, all_people)
    from ip8.analysis.rq2_report import reports
    summary = reports(out, cfg, tables)
    with ZipFile(out/'execution_code_snapshot.zip', 'w', ZIP_DEFLATED) as z:
        for p in (root/'code/ip8').rglob('*.py'): z.write(p, p.relative_to(root).as_posix())
        z.write(cfgpath, Path(cfgpath).relative_to(root).as_posix())
    preservation = verify_guard(root, guard)
    intact = all(fingerprint(root/n) == value for n, value in inputs.items())
    frozen = all(sha256(root/folder/n) == h for folder, values in seals.items() for n, h in values.items())
    validation = {'passed': preservation['passed'] and intact and frozen, 'historical_preservation': preservation,
                  'consumed_inputs_unchanged': intact, 'frozen_source_outputs_unchanged': frozen,
                  'new_model_specifications': 0, 'original_model_reproductions_for_covariance': len(tables['covariance_reproduction']),
                  'formal_equivalence_tests': 0, 'new_metric_extraction': False, 'matching_or_score_bins': False,
                  'source_registries_preserved_483': True, 'pointwise_support_uses_unique_people': True}
    write_json(out/'validation.json', validation); write_json(out/'source_manifest.json', inputs)
    if not validation['passed']: raise ValueError('Final preservation checks failed')
    return summary
