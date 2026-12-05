"""Independent bounded RQ2 numerical audit and rendering-only review companion."""
from pathlib import Path
import argparse
import csv
import re
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import t
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import new_run, finish_run, sha256


def audit(root, source, out, render=True):
    """Rebuild support, design, GLS and CR1 checks without fitting any models."""
    manifest = load_json(source/'run.json')
    if manifest['status'] != 'complete': raise ValueError('Analysis is not sealed complete')
    sealed = {source/p: digest for p, digest in manifest['outputs'].items()}
    for path, digest in sealed.items():
        if sha256(path) != digest: raise ValueError('Analysis source seal failed')
    cfg = load_json(source/'applied_protocol.json')
    scaling = load_json(root/cfg['global_source']/'score_scaling.json')
    scores = pd.read_parquet(source/'A_sources'/'supplied_scores.parquet')
    inputs = {}
    for file, group in scores.groupby('source_file'):
        with (root/file).open(encoding='utf-8-sig', newline='') as stream:
            raw = [r for r in csv.reader(stream, delimiter='\t') if any(c.strip() for c in r)]
        header = ['_index']+raw[0]
        for row in group.itertuples():
            original = dict(zip(header, raw[row.source_csv_record_ordinal-1]))
            if original[row.source_field] != row.source_string or float(original[row.source_field]) != row.turn_recall:
                raise ValueError('Independent original source-cell verification failed')
        inputs[file] = sha256(root/file)
    counts = {'source_cells': len(scores), 'support_records': 0, 'fixed_design_cells': 0,
              'covariance_age_contrasts': 0, 'age_specific_slopes': 0, 'CR1_coefficient_checks': 0,
              'GLS_fits': 0, 'PNG_integrity_checks': 0, 'Markdown_links': 0}
    errors = {'age_contrast': 0., 'recall_slopes': 0., 'GLS_beta': 0., 'CR1_estimate_interval': 0.}
    registries, supports, tables = {}, {}, {}
    for version in cfg['versions']:
        folder = source/version
        r = pd.read_parquet(folder/'episode_registry.parquet')
        old = pd.read_parquet(root/cfg['global_source']/version/'episode_registry.parquet').set_index('media_interval_id')
        indexed = r.set_index('media_interval_id').loc[old.index]
        for field in cfg['features']+['eligible', 'overall_support_percent', 'minimum_bin_support_percent',
                                    'candidate_code', 'person_alias', 'recording_id', 'stimulus']:
            if not indexed[field].equals(old[field]): raise ValueError('Frozen feature/policy/linkage changed: '+field)
        if len(r) != 483 or r.duplicated(['person_alias', 'stimulus']).any(): raise ValueError('Registry key mismatch')
        for _, group in r.groupby(['person_alias', 'phase']):
            ordered = group.sort_values('start_us')
            if ordered.observed_block_position.tolist() != [1, 2, 3]: raise ValueError('Observed movie order differs')
        support = pd.read_parquet(folder/'score_support.parquet')
        for item in support.itertuples():
            subset = r if item.scope == 'All_captured' else r[r.eligible]
            subset = subset[(subset.stimulus == item.stimulus) & (subset.turn_recall == item.turn_recall)]
            y = subset.loc[subset.age_group == 'Younger', 'person_alias'].nunique()
            o = subset.loc[subset.age_group == 'Older', 'person_alias'].nunique()
            if y != item.Younger or o != item.Older or bool(item.supported) != (min(y, o) >= 3):
                raise ValueError('Independent exact-score support count mismatch')
            counts['support_records'] += 1
        expected_supported = 7 if version == 'Strict' else 13
        if support[support.scope == 'Eligible'].supported.sum() != expected_supported:
            raise ValueError('Support count differs from the feasibility reference')
        tables[version] = {p.stem: pd.read_parquet(p).to_dict('records') for p in folder.glob('*.parquet')
                           if p.stem not in ['episode_registry', 'score_support']}
        members = pd.read_parquet(folder/'model_membership.parquet')
        diag = pd.read_parquet(folder/'model_diagnostics.parquet').set_index(['model', 'feature'])
        age = pd.read_parquet(folder/'age_contrasts.parquet')
        slopes = pd.read_parquet(folder/'recall_slopes.parquet')
        coefficients = pd.read_parquet(folder/'primary_cluster_OLS.parquet')
        for file in sorted((folder/'covariance').glob('*.npz')):
            saved = np.load(file)
            model = file.name.split('_rms_')[0] if '_rms_' in file.name else file.name.split('_normalized_')[0]
            feature = file.stem[len(model)+1:]
            x, y, groups = saved['design'], saved['response'], saved['groups']
            beta, cov, names, critical = saved['beta'], saved['covariance'], list(saved['names']), float(saved['critical'])
            subset = r.set_index('media_interval_id').loc[saved['media_interval_id']]
            expected = r[r.eligible]
            if model == 'S_common':
                strict = pd.read_parquet(source/'Strict'/'episode_registry.parquet')
                expected = r[r.media_interval_id.isin(strict.loc[strict.eligible, 'media_interval_id'])]
            if model == 'S_no_realistic': expected = expected[expected.condition != 'R']
            if model == 'S_abstract': expected = expected[expected.condition == 'A']
            if set(subset.index) != set(expected.media_interval_id): raise ValueError('Model membership mismatch')
            if not np.array_equal(y, subset[feature].to_numpy()): raise ValueError('Response changed')
            mean_support = subset.groupby('person_alias').overall_support_percent.transform('mean')
            for j, name in enumerate(names):
                if name == 'Intercept': value = np.ones(len(subset))
                elif name == 'Older': value = (subset.age_group == 'Older').astype(float)
                elif name == 'Recall_center4': value = subset.turn_recall-4
                elif name == 'Older_x_Recall': value = (subset.age_group == 'Older')*(subset.turn_recall-4)
                elif name.startswith('Stimulus_'): value = (subset.stimulus == name.removeprefix('Stimulus_')).astype(float)
                elif name == 'Part2': value = (subset.phase == 'Part2').astype(float)
                elif name == 'Block_position_center2': value = subset.observed_block_position-2
                elif name == 'Support_between_10pp': value = (mean_support-90)/10
                elif name == 'Support_within_10pp': value = (subset.overall_support_percent-mean_support)/10
                elif name in ['MRT_z', 'VSM_z']:
                    field = 'MRT40' if name == 'MRT_z' else 'VSM24'
                    value = (subset[field]-scaling[field]['mean'])/scaling[field]['sample_sd']
                else: raise ValueError('Unknown design term: '+name)
                if not np.allclose(x[:, j], value, atol=1e-12, rtol=0): raise ValueError('Fixed design changed: '+name)
                counts['fixed_design_cells'] += len(subset)
            sigma = diag.loc[(model, feature), 'residual_variance']; tau = diag.loc[(model, feature), 'random_intercept_variance']
            lhs = np.zeros((x.shape[1], x.shape[1])); rhs = np.zeros(x.shape[1])
            for g in np.unique(groups):
                xi, yi = x[groups == g], y[groups == g]
                inverse = np.linalg.inv(sigma*np.eye(len(yi))+tau*np.ones((len(yi), len(yi))))
                lhs += xi.T@inverse@xi; rhs += xi.T@inverse@yi
            errors['GLS_beta'] = max(errors['GLS_beta'], float(np.max(abs(np.linalg.solve(lhs, rhs)-beta))))
            counts['GLS_fits'] += 1
            select = age[(age.model == model) & (age.feature == feature)]
            for item in select.itertuples():
                vector = np.zeros(len(names)); vector[names.index('Older')] = 1
                vector[names.index('Older_x_Recall')] = item.turn_recall-4
                estimate = float(vector@beta); half = critical*np.sqrt(vector@cov@vector)
                error = max(abs(estimate-item.estimate), abs(estimate-half-item.lower_95), abs(estimate+half-item.upper_95))
                errors['age_contrast'] = max(errors['age_contrast'], error); counts['covariance_age_contrasts'] += 1
            for item in slopes[(slopes.model == model) & (slopes.feature == feature)].itertuples():
                vector = np.zeros(len(names)); vector[names.index('Recall_center4')] = 1
                if item.age_group == 'Older': vector[names.index('Older_x_Recall')] = 1
                estimate = float(vector@beta); half = critical*np.sqrt(vector@cov@vector)
                errors['recall_slopes'] = max(errors['recall_slopes'], abs(estimate-item.estimate),
                    abs(estimate-half-item.lower_95), abs(estimate+half-item.upper_95))
                counts['age_specific_slopes'] += 1
            if model == 'N_quality':
                ols_beta = np.linalg.lstsq(x, y, rcond=None)[0]; residual = y-x@ols_beta
                bread = np.linalg.inv(x.T@x); meat = np.zeros_like(bread)
                for g in np.unique(groups):
                    term = x[groups == g].T@residual[groups == g]; meat += np.outer(term, term)
                G, N, K = len(set(groups)), len(y), len(names)
                robust = bread@meat@bread*(G/(G-1))*((N-1)/(N-K)); q = t.ppf(.975, G-1)
                for j, name in enumerate(names):
                    row = coefficients[(coefficients.feature == feature) & (coefficients.term == name)].iloc[0]
                    half = q*np.sqrt(robust[j, j])
                    errors['CR1_estimate_interval'] = max(errors['CR1_estimate_interval'], abs(ols_beta[j]-row.estimate),
                        abs(ols_beta[j]-half-row.lower_95), abs(ols_beta[j]+half-row.upper_95))
                    counts['CR1_coefficient_checks'] += 1
        registries[version], supports[version] = r, support
    for name, error in errors.items():
        if error > 1e-9: raise ValueError('Independent numerical audit failed: '+name)
    benchmark = pd.read_parquet(source/'A_sources'/'historical_benchmark.parquet')
    if not (np.round(benchmark.supplied_route_mean_percent, 1) == benchmark.reported_mean_percent).all():
        raise ValueError('Historical means fail reported rounding')
    if not (np.round(benchmark.supplied_route_sample_SD_percent, 1) == benchmark.reported_SD_percent).all():
        raise ValueError('Historical SDs fail reported rounding')
    if render:
        for v in cfg['versions']+['Comparison']: (out/v).mkdir()
        from ip8.visualization.rq2_performance import figures
        figures(out, registries, supports, tables, cfg)
        for v in cfg['versions']:
            stems = {p.stem for p in (out/v/'figures').glob('*.png')}
            if len(stems) != 8: raise ValueError('Incomplete figure-family parity')
            for stem in stems:
                if not all((out/v/'figures'/(stem+'.'+ext)).exists() for ext in ['svg', 'pdf']):
                    raise ValueError('Missing vector companion')
        if {p.name for p in (out/'Strict'/'figures').iterdir()} != {p.name for p in (out/'Flexible'/'figures').iterdir()}:
            raise ValueError('Strict/Flexible figure parity fails')
        for p in out.glob('*/figures/*.png'):
            with Image.open(p) as img: img.verify()
            counts['PNG_integrity_checks'] += 1
    for md in source.rglob('*.md'):
        for dest in re.findall(r'\]\(([^)]+)\)', md.read_text(encoding='utf-8')):
            if dest.startswith(('https:', 'http:')): continue
            if not (md.parent/dest.split('#')[0]).exists(): raise ValueError('Broken report link: '+dest)
            counts['Markdown_links'] += 1
    for path, digest in sealed.items():
        if sha256(path) != digest: raise ValueError('Analysis changed during independent review')
    result = {'passed': True, 'counts': counts, 'maximum_absolute_errors': errors,
              'all_six_historical_mean_SD_rounding_checks_pass': True,
              'frozen_analysis_outputs_SHA256_unchanged': len(sealed),
              'source_run': str(source.relative_to(root)), 'source_run_manifest_sha256': sha256(source/'run.json'),
              'source_scores_sha256': inputs, 'additional_model_fits': 0,
              'figure_note': 'Rendering-only review shortens/wraps axis labels; all numerical inputs, participants and inference unchanged'}
    write_json(out/'verification.json', result)
    lines = ['# Independent RQ2 performance review and current figures', '',
        'No new statistical fits, measurements, eligibility decisions or score calculations. Numerical evidence:',
        '`verification.json`. The source analysis and all sealed outputs remain unchanged.', '',
        'Rendering-only correction wraps metric axis labels that were too long in the first export.',
        'All numerical tables and scientific reports remain authoritative in',
        f'[{source.name}](../{source.name}/README.md).', '',
        '## Current figure galleries', '']
    for v in cfg['versions']+['Comparison']:
        lines += [f'### {v}', '']
        for p in sorted((out/v/'figures').glob('*.png')):
            rel = p.relative_to(out).as_posix()
            lines.append(f'- [{p.stem}]({rel}), [SVG]({rel[:-4]}.svg), [PDF]({rel[:-4]}.pdf).')
        lines.append('')
    (out/'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); root = Path.cwd().resolve(); source = root/args.source
    out = new_run(root, 'ismini', 'rq2-performance-independent-review', args.output)
    try:
        result = audit(root, source, out); finish_run(out, result)
    except Exception as exc:
        finish_run(out, {'error': str(exc)}, 'failed'); raise
    print({'passed': result['passed'], 'output': str(out), 'counts': result['counts'], 'errors': result['maximum_absolute_errors']})


if __name__ == '__main__': main()
