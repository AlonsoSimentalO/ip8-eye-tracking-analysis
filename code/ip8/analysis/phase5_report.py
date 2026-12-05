"""Matched Phase 5 reports and direct comparisons without model selection."""
from ip8.analysis.preparation import write_table
from ip8.io.tables import write_json

LABELS = {'rms_spatial_dispersion': 'RMS Spatial Dispersion',
          'normalized_grid_entropy': 'Normalized Grid Entropy',
          'Older': 'Older minus Younger (conditional)', 'Mixed': 'Mixed minus Abstract',
          'Realistic': 'Realistic minus Abstract', 'MRT_z': 'MRT per full-cohort SD',
          'VSM_z': 'VSM per full-cohort SD', 'Support_between_10pp': 'Between-person support per 10 pp',
          'Support_within_10pp': 'Within-person support per 10 pp'}


def markdown_table(rows, columns):
    lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join('---' for _ in columns)+' |']
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col)
            values.append(f'{value:.5f}' if isinstance(value, float) else str(value) if value is not None else 'NA')
        lines.append('| '+' | '.join(values)+' |')
    return '\n'.join(lines)


def comparison(out, results, cfg):
    out.mkdir(); tables = {}
    key_fields = {'coefficients': ['model', 'feature', 'term'], 'contrasts': ['model', 'feature', 'term'],
                  'model_diagnostics': ['model', 'feature'], 'primary_cluster_OLS': ['feature', 'term'],
                  'residual_by_age_style': ['model', 'feature', 'age_group', 'condition']}
    for table, keys in key_fields.items():
        combined = []
        indexed = {v: {tuple(r[k] for k in keys): r for r in results[v][0][table]} for v in cfg['versions']}
        for key in sorted(set(indexed['Strict']) | set(indexed['Flexible'])):
            record = dict(zip(keys, key))
            for version in cfg['versions']:
                record.update({version+'_'+k: val for k, val in indexed[version].get(key, {}).items() if k not in keys})
            for field in ['estimate', 'standard_error', 'residual_SD', 'ICC']:
                a = record.get('Strict_'+field); b = record.get('Flexible_'+field)
                if a is not None and b is not None: record['Flexible_minus_Strict_'+field] = b-a
            if table in ['coefficients', 'contrasts', 'primary_cluster_OLS']:
                a = record.get('Strict_estimate'); b = record.get('Flexible_estimate')
                record['point_estimate_sign_changed'] = bool(a*b < 0) if a is not None and b is not None else None
            combined.append(record)
        write_table(out/(table+'_comparison'), combined); tables[table] = combined
    write_table(out/'coverage_comparison', [{'version': v, **{k: r[1][k] for k in
        ['registered_episodes', 'eligible_episodes', 'eligible_people', 'models_estimated', 'fallback_fits']}}
        for v, r in results.items()])
    sensitivity = []
    for v, result in results.items():
        full = {(r['feature'], r['term']): r for r in result[0]['coefficients'] if r['model'] == 'M3_quality'}
        for row in result[0]['coefficients']:
            if row['model'] not in ['S_common_M3', 'S_no_realistic_M3']: continue
            original = full.get((row['feature'], row['term']))
            if original:
                sensitivity.append({'version': v, **row, 'full_M3_estimate': original['estimate'],
                                    'subset_minus_full_estimate': row['estimate']-original['estimate']})
    write_table(out/'subset_sensitivities', sensitivity); tables['sensitivity'] = sensitivity
    summary = {'matched_policies': True, 'models_per_version': len(cfg['models'])*len(cfg['features']),
               'primary_point_estimate_sign_changes': sum(r['point_estimate_sign_changed'] is True
                   for r in tables['coefficients'] if r['model'] == 'M3_quality'),
               'common_set_episodes': cfg.get('common_set_episodes',226),
               'interpretation': 'Overlapping selected cohorts, not independent replication or causal processing effects.'}
    write_json(out/'summary.json', summary)
    return {'tables': tables, 'summary': summary}


LIMITATIONS = '''These are exploratory associations, not causal effects or cognitive diagnoses.
MRT40/VSM24 are supplied historical scores, not newly rescored tests. The published
young-only median-label discrepancy remains unresolved; no columns were swapped.
Ability measurements are described as W1, not verified pre-learning baselines.
Age is a candidate-code-derived group, not exact chronological age. Human identity
mapping remains evidence-qualified. Calibration accuracy is unknown.

Eligibility is selective, especially Younger-Realistic. Quality adjustment cannot
recover unobserved gaze, remove selection bias, or establish comparable attention.
Both gaze summaries and support arise from the same observed signal. Conditioning
on support and abilities changes the estimand and can introduce its own bias.
Residual heterogeneity, dependence beyond a random intercept, bounded outcomes and
linear score relationships limit Gaussian models. Intervals are pointwise and
exploratory across multiple features/models, not multiplicity-adjusted confirmatory
tests. There is no significance-driven model or threshold selection.
No gaze metrics were added and no subsequent phase was started.
'''

SPECIFICATIONS = '''- M1: age group + rendering + route + part.
- M2: M1 + MRT40 + VSM24, centered/scaled with the same full-81 reference.
- **M3 (primary association specification): M2 + between-person mean support +
  within-person support deviation**, each per 10 percentage points.
- M4/M5: M3 plus age-by-MRT / age-by-VSM, separately.
- M6: M3 plus age-by-rendering, explicitly exploratory due to selective coverage.
- S_common_M3: M3 on the 226 Strict-eligible interval IDs under each mask.
- S_no_realistic_M3: M3 on eligible Abstract/Mixed only, never replacing the full analysis.

Observations are learning episodes with a participant random intercept, estimated
by REML. No random-slope search is attempted with up to six unequally retained
episodes/person. Younger, Abstract, P1 and Part1 are references. The age coefficient
in M3 is a conditional older-minus-younger association, not the total age difference.
Quality means use each declared model subset; between-person support is centered
at 90%, within-person deviation at zero. Neither term estimates missing gaze.

Outcomes retain their original definitions (internally multiplied by 100 for
numerical stability and returned in original units). No logit transform or
additional gaze metric was introduced. Fixed effects have asymptotic normal 95%
Wald intervals, not Satterthwaite/Kenward-Roger finite-sample intervals.
Boundary/singular/nonconverged fits are flagged and use the predeclared same-design
cluster-robust OLS fallback if needed. Primary M3 always has an additional OLS
sensitivity with participant CR1 covariance and G-1 t intervals. This changes the
estimator and covariance assumptions together, not simply the SEs of MixedLM.
No REML likelihood/AIC ranking across fixed effects or automated selection.
'''


def reports(root, out, results, compared, cfg, scaling):
    for version, (tables, summary, fitted) in results.items():
        branch = out/version
        prim = [r for r in tables['coefficients'] if r['model'] == 'M3_quality' and r['term'] != 'Intercept']
        interactions = [r for r in tables['coefficients'] if r['term'].startswith('Older_x_')]
        influence = []
        for feature in cfg['features']:
            for term in ['Older', 'MRT_z', 'VSM_z', 'Realistic']:
                values = [r for r in tables['primary_influence'] if r['feature'] == feature and r['term'] == term and r['change_in_full_SE'] is not None]
                if values:
                    value = max(values, key=lambda r: abs(r['change_in_full_SE']))
                    influence.append({'feature': feature, 'term': term, 'maximum_abs_change_SE': abs(value['change_in_full_SE']),
                                      'participant_alias': value['participant']})
        text = f'''# Ismini RQ1 Phase 5: {version}

Completed {cfg['date']}. **{'Primary' if version == 'Strict' else 'Sensitivity'} policy.**
The identical specifications, tables and figure families are produced for both.

## 1. Scope and linkage

Source: `{cfg['phase4']}/{version}/episodes_all.parquet`.
All {summary['registered_episodes']} episodes remain in [episode_registry.csv](episode_registry.csv).
Unchanged Phase 4 eligibility supports **{summary['eligible_episodes']} episodes
from {summary['eligible_people']} participants**. No additional score/feature
exclusions, imputation, participant subsampling or raw-sample processing occurred.

Linkage: candidate code/person alias -> native participant/recording keys -> media
interval ID -> frozen feature row -> explicit model-membership row. Original keys
and quality diagnostics remain in the registry; inferred human identity is not
promoted to exact identity. Ordinary and exceptional source walkthroughs remain
in [Phase 4](../../{cfg['phase4'].split('/')[-1]}/{version}/README.md).

## 2. Specifications

{SPECIFICATIONS}
MRT is per {scaling['MRT40']['sample_sd']:.3f} points and VSM per
{scaling['VSM24']['sample_sd']:.3f} points (fixed full-cohort sample SDs).
Full formulas, decisions and optimizer rules are in ../protocol.json, written
before fitting and unchanged in response to outcomes.

## 3. Primary estimates in original feature units

{markdown_table(prim, ['feature', 'term', 'estimate', 'lower_95', 'upper_95'])}

Intervals are conditional on model assumptions and observed eligible episodes.
They do not include scoring, linkage or selection uncertainty.
See [all coefficients](coefficients.csv), [derived slopes/contrasts](contrasts.csv)
and [cluster-robust OLS](primary_cluster_OLS.csv).

## 4. Interactions, coverage and ability support

{markdown_table(interactions, ['model', 'feature', 'term', 'estimate', 'lower_95', 'upper_95'])}

M4/M5 main ability slopes apply to Younger; the interaction adds the Older slope
difference. Both age-specific slopes are in contrasts.csv. M6 reports age contrasts
within style at full-cohort mean abilities. These interactions are exploratory;
sparse cells and observed ability overlap must qualify interpretation.

{markdown_table([r for r in tables['model_coverage'] if r['model']=='M3_quality'], ['age_group', 'condition', 'episodes', 'participants'])}

Full [coverage](model_coverage.csv), [membership](model_membership.csv),
[ability ranges](ability_overlap.csv) and [VIF](design_collinearity.csv) make
selection explicit. Episode counts do not add independent ability measurements.

## 5. Convergence and residual diagnostics

{markdown_table(tables['model_diagnostics'], ['model', 'feature', 'episodes', 'participants', 'estimator', 'ICC', 'design_condition_number', 'standardized_residual_max_abs'])}

{summary['models_estimated']}/{summary['model_fits_requested']} fits estimated;
{summary['fallback_fits']} required the declared cluster-OLS fallback.
All warnings/errors are in [optimizer_attempts.json](optimizer_attempts.json).
Fixed-effect vectors are independently crosschecked using block GLS equations.
Convergence does not establish adequacy. Full diagnostics include covariance/rank,
out-of-bound fitted values, residual skew/kurtosis and group-specific residual SDs.
Q-Q and residual plots describe conditional in-sample fits, not predictive validation.
Review heteroskedasticity against the cluster-robust sensitivity rather than
silently changing the primary model.

## 6. Participant influence and sensitivities

{markdown_table(influence, ['feature', 'term', 'maximum_abs_change_SE', 'participant_alias'])}

Every eligible participant is checked and never automatically removed. Deletion
holds full-fit variance components fixed: this is conditional GLS influence, not
a re-estimated-variance jackknife or confidence interval. Changes use the full SE.
Common-set, no-Realistic and cluster-OLS results are reported regardless of direction.
The common set fixes membership but both feature and quality processing can change.
The no-Realistic subset changes the target exposure. Neither identifies a superior policy.

## 7. Limitations and stop boundary

{LIMITATIONS}

## 8. Deliverables

Each table below also has typed Parquet:

'''
        text += '\n'.join(f'- [{name}]({name}.csv)' for name in ['episode_registry', *tables])
        text += '\n\nMatched figures (also SVG/PDF):\n\n' + '\n'.join(
            f'- [{p.stem}](figures/{p.name})' for p in sorted((branch/'figures').glob('*.png')))
        (branch/'README.md').write_text(text+'\n', encoding='utf-8')
        write_json(branch/'data_dictionary.json', {'labels': LABELS,
            'references': ['Younger', 'Abstract', 'P1', 'Part1'], 'score_scaling': scaling,
            'estimates_units': 'original feature units; ability per full-81 SD; support per 10 percentage points',
            'registry': 'all 483 episodes with every original Phase 4 field retained',
            'model_membership': 'exact interval keys and transformed covariates per subset',
            'residuals': 'conditional residuals include participant BLUP where mixed model is usable',
            'influence': 'fixed-variance delete-participant GLS, not exclusions',
            'intervals': 'pointwise 95%, no multiplicity adjustment; no causal interpretation'})
    comparison_dir = out/'Comparison'
    primary = [r for r in compared['tables']['coefficients'] if r['model'] == 'M3_quality' and r['term'] in ['Older', 'MRT_z', 'VSM_z', 'Mixed', 'Realistic']]
    text = f'''# Phase 5: direct Strict/Flexible comparison

Completed {cfg['date']}. Strict primary; Flexible sensitivity.

## Coverage and scope

Strict: 226 episodes/67 people. Flexible: 313/79. Both retain all 483 source
episodes. Younger-Realistic remains 12 episodes/9 people versus 25/17. These are
overlapping selected cohorts, not independent validation samples. Both receive
the same eight specifications, two gaze metrics, diagnostics and figures.

## Primary conditional associations

{markdown_table(primary, ['feature', 'term', 'Strict_estimate', 'Strict_lower_95', 'Strict_upper_95', 'Flexible_estimate', 'Flexible_lower_95', 'Flexible_upper_95'])}

No independent-samples coefficient difference test is implied.
M3 has {compared['summary']['primary_point_estimate_sign_changes']} point-estimate
sign changes across all terms, including intercept/design/quality terms.
Changes near zero are not substantive reversals by themselves.

## Processing, membership and design sensitivity

S_common_M3 fixes 226 interval IDs. Features and mask-derived quality covariates
still change, so this is not a pure coordinate-processing effect. Full versus
common Flexible further describes membership dependence, not causal decomposition.
Phase 4's factorial mask/threshold audit remains authoritative.

S_no_realistic_M3 explicitly removes Realistic from modeling only. M6 evaluates
exploratory age-by-rendering interactions on full eligible data. Neither repairs
selection. Primary M3 also has same-design participant-cluster-robust OLS with
CR1 G-1 t intervals, changing both point estimator and covariance assumptions.

## Tables and figures

'''
    text += '\n'.join(f'- [{p.stem}]({p.name})' for p in sorted(comparison_dir.glob('*.csv')))
    text += '\n\n'+'\n'.join(f'- [{p.stem}](figures/{p.name})' for p in sorted((comparison_dir/'figures').glob('*.png')))
    (comparison_dir/'README.md').write_text(text+'\n\n## Limitations\n\n'+LIMITATIONS, encoding='utf-8')
    (out/'README.md').write_text(f'''# Ismini RQ1 Phase 5: Statistical Association Modeling

Completed {cfg['date']}. Two frozen metrics; no further phase started.

- [Strict primary](Strict/README.md)
- [Flexible sensitivity](Flexible/README.md)
- [Direct comparison](Comparison/README.md)
- [Specifications](protocol.json), [decisions before fitting](analysis_decisions_before_fit.json)
- [Sources](source_manifest.json), [environment](environment.json), [validation](validation.json), [parity](deliverable_parity.json)

Strict: 226 eligible episodes/67 people; Flexible: 313/79. All 483 registered
episodes and diagnostics are retained. Each policy attempts eight specifications
for each of RMS Spatial Dispersion and Normalized Grid Entropy. M3 is the primary
quality-adjusted association model. Interactions and subset/estimator sensitivities
remain exploratory. No model recovers missing exposure or causal age/ability effects.

```powershell
.venv/Scripts/python.exe -B -m pip install -r requirements-stats.lock
.venv/Scripts/python.exe -B -m ip8 rq1-phase5 --config configs/studies/ismini_rq1_phase5.json --output runs/<new-phase5-name>
.venv/Scripts/python.exe -B tools/check_repository.py --output runs/<new-check-name>
```

Method references: [MixedLM.fit]({cfg['method_sources'][0]}) and
[cluster covariance]({cfg['method_sources'][1]}), statsmodels 0.14.6.
No raw gaze data are read, no new metrics extracted, no next phase started.
Original sources and Phase 4 are preserved. Stop for review.
''', encoding='utf-8')
