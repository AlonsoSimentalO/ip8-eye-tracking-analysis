"""Evidence-derived reporting for immediate route-recall conditioned RQ2."""
from pathlib import Path
import numpy as np
import pandas as pd
from ip8.analysis.event_gate_report import table


FIGURES = [
    ('01_exact_score_support', 'Unique-person exact-score support by stimulus; all score levels retained'),
    ('02_coverage_and_quality', 'Eligible composition and all captured score/quality observations'),
    ('03_gaze_by_performance', 'All eligible gaze/score observations, age and stimulus facets'),
    ('04_primary_coefficients', 'Primary coefficient estimates with pointwise 95% intervals'),
    ('05_supported_age_contrasts', 'Pooled age contrasts displayed only at locally supported score/stimulus cells'),
    ('06_specification_sensitivity', 'All declared specifications, age contrast at score 4'),
    ('07_model_diagnostics', 'Residual/fitted, QQ and residual/score diagnostics'),
    ('08_participant_influence', 'Conditional participant-deletion influence; no exclusions')]


def write(path, text):
    Path(path).write_text(text.strip()+'\n', encoding='utf-8')


def report(out, registries, supports, tables, cfg):
    coverage, primary, support_summary, diagnostics, slopes = [], [], [], [], []
    for v in cfg['versions']:
        r = registries[v]; e = r[r.eligible]
        coverage.append({'policy': v, 'captured': len(r), 'eligible_episodes': len(e),
                         'eligible_people': int(e.person_alias.nunique()),
                         'Younger': int(e[e.age_group == 'Younger'].person_alias.nunique()),
                         'Older': int(e[e.age_group == 'Older'].person_alias.nunique())})
        local = supports[v].query('scope == "Eligible"')
        for s in cfg['stimuli']:
            sub = local[local.stimulus == s]
            support_summary.append({'policy': v, 'stimulus': s,
                'shared_score_levels': ','.join(str(x) for x in sub.loc[sub.shared, 'turn_recall']),
                'levels_min3_each': ','.join(str(x) for x in sub.loc[sub.supported, 'turn_recall']) or 'None',
                'supported_cells': int(sub.supported.sum())})
        coefficients = pd.DataFrame(tables[v]['coefficients'])
        selected = coefficients[(coefficients.model == 'N_quality') & coefficients.term.isin(
            ['Older', 'Recall_center4', 'Older_x_Recall', 'Support_between_10pp', 'Support_within_10pp'])]
        primary += [{'policy': v, **x} for x in selected[['feature', 'term', 'estimate', 'lower_95', 'upper_95']].to_dict('records')]
        diagnostics += [{'policy': v, **x} for x in tables[v]['model_diagnostics']]
        slopes += [{'policy': v, **x} for x in tables[v]['recall_slopes'] if x['model'] == 'N_quality']
        contrasts = pd.DataFrame(tables[v]['age_contrasts'])
        main = contrasts[(contrasts.model == 'N_quality') & contrasts.supported]
        model_df = pd.DataFrame(tables[v]['model_diagnostics'])
        d = model_df[['model', 'feature', 'episodes', 'participants', 'fixed_parameters', 'estimator', 'ICC',
            'GLS_coefficient_crosscheck_max_abs', 'maximum_absolute_standardized_residual']]
        figs = '\n'.join(f'- [{title}](figures/{stem}.png), [SVG](figures/{stem}.svg), [PDF](figures/{stem}.pdf).' for stem, title in FIGURES)
        write(out/v/'README.md', f'''# {v}: immediate route-recall conditioned RQ2

{len(e)} eligible episodes / {e.person_alias.nunique()} people. All 483 captured episodes remain in
`episode_registry.csv/parquet`, with original quality flags, scores, context, exact interval/recording keys
and source-field provenance. No raw gaze was reread and no participant was randomly sampled.

{'Primary: validity code 0, whole-episode support >=80%, every one of ten bins >=50%.' if v == 'Strict' else 'Sensitivity: validity codes 0+1, whole-episode support >=50%, every one of ten bins >=30%.'}
The frozen feature definitions, fusion, time weighting, display bounds and masks are unchanged.

## Local support and uncertainty

{table(pd.DataFrame([x for x in support_summary if x['policy'] == v]))}

The three-per-age rule is only a descriptive redundancy screen. Every declared model uses its full
quality-eligible subset. No low/high bins, score matching or trimming are introduced. Contrasts are
generated at all eight scores and flagged; unsupported values are not interpreted as comparisons.
One age-by-score relationship is pooled across stimuli. Repeating a contrast in context panels
shows where data exist, not an independently estimated effect for each context.

### Primary estimates

`Older` is the conditional difference at recall score 4; `Recall_center4` is the Younger slope per
score point; `Older_x_Recall` is the difference between age-specific slopes. All are observational.

{table(selected[['feature', 'term', 'estimate', 'lower_95', 'upper_95']])}

### Supported primary age contrasts

{table(main[['feature', 'turn_recall', 'supported_contexts', 'estimate', 'lower_95', 'upper_95']])}

Pointwise 95% intervals are exploratory, without a multiplicity adjustment. An interval including zero
does not prove similarity. No practical gaze-equivalence margin has been justified or tested.

## Model integrity

{table(d)}

All optimizer attempts, warnings and rejected fits are in `optimizer_attempts.json`. An unsupported fit
must remain unsupported; the declared same-design participant CR1 OLS fallback is identified by estimator.
Primary cluster-OLS estimates/contrasts are always exported. Covariance NPZs include full fixed-effect
covariance, design, response, grouping and interval order. Residual plots, collinearity and fixed-variance
participant-deletion influence are diagnostics, not participant exclusion rules.

## Figures

{figs}

## Tables

Every table has CSV and Parquet: `episode_registry`, `score_support`, `performance_summary`,
`participant_composition`, `coefficients`, `age_contrasts`, `recall_slopes`, `model_diagnostics`,
`design_collinearity`, `model_membership`, `contrast_cell_support`, `residuals`,
`residual_by_age_style`, `random_intercepts`, `primary_cluster_OLS`, `cluster_OLS_age_contrasts`,
`primary_influence`. See the [consolidated report](../README.md) for interpretation and limitations.
''')
    df = pd.DataFrame(diagnostics)
    contrast_all = pd.concat([pd.DataFrame(tables[v]['age_contrasts']).assign(policy=v) for v in cfg['versions']])
    supported = contrast_all[(contrast_all.model == 'N_quality') & contrast_all.supported]
    excluded_zero = supported[(supported.lower_95 > 0) | (supported.upper_95 < 0)]
    support_count = {v: int(supports[v].query('scope == "Eligible"').supported.sum()) for v in cfg['versions']}
    summary = {'source_score_cells': 486, 'source_participants': 81, 'linked_gaze_intervals': 483,
        'score_cells_without_gaze': 3, 'coverage': coverage, 'supported_exact_stimulus_score_cells': support_count,
        'attempted_fits': len(df), 'estimated_fits': int(df.status.eq('estimated').sum()),
        'mixed_effects_fits': int(df.estimator.str.startswith('MixedLM').sum()),
        'cluster_OLS_fallback_fits': int(df.estimator.str.startswith('OLS').sum()),
        'supported_primary_age_contrasts_unique_per_policy_metric_score': len(supported),
        'supported_primary_age_intervals_excluding_zero': len(excluded_zero),
        'maximum_GLS_crosscheck_error': float(df.GLS_coefficient_crosscheck_max_abs.max()),
        'rq2_status': 'Bounded ability and immediate-recall branches complete; practical similarity not established',
        'new_gaze_metrics': 0, 'new_gaze_extraction': False, 'RQ3_started': False}
    benchmark = pd.read_parquet(out/'A_sources'/'historical_benchmark.parquet')
    file_figs = list(out.glob('*/figures/*.png'))
    # A small case walkthrough documents every source field and exact downstream key.
    walk = pd.read_parquet(out/'Comparison'/'participant_walkthrough.parquet')
    text = '''# Participant source/linkage walkthroughs

Selection used the complete six-episode people with the most Strict-eligible episodes in each age,
then lexicographic pseudonymous alias. The same people are used in both policies; no gaze value or
score was used for selection. These illustrate provenance, not typical age-group behavior.

For each row: supplied source file/row/field -> candidate study code (inferred human link) -> existing
native participant/recording -> exact media interval -> frozen gaze feature/Parquet. Native key
relationships remain exact; the human identity boundary is not promoted to exact identification.

'''
    text += table(walk[['person_alias', 'candidate_code', 'age_group', 'phase', 'stimulus', 'turn_recall',
        'observed_block_position', 'strict_eligible', 'flexible_eligible', 'recall_source_field',
        'recall_source_csv_record_ordinal', 'recording_id', 'media_interval_id']])
    text += '''

Full source filenames, native IDs, precise onset/offset microseconds and gaze-file paths are retained
in `participant_walkthrough.csv/parquet`. The [temporal diagram](figures/04_source_linkage_walkthrough.png)
uses actual recording-relative time, separate initial-session blocks and supplied score labels.

## Exceptional case: O08

All six source scores exist, but P1A/P1R/P2M have no captured learning-interval link. These three rows
remain in `../A_sources/scores_without_gaze.csv/parquet`, not the 483-row registry. The available
Part2 block is ordered from native media onsets. No earlier exposure is inferred for O08, no
unclassified recording is reassigned, and no gaze or score is imputed. Four unclassified learning
intervals remain outside the established person registry as documented in the original reconstruction.
'''
    write(out/'Comparison'/'WALKTHROUGHS.md', text)
    write(out/'Comparison'/'README.md', '''# Strict / Flexible comparison

The main policies change both validity processing and eligibility. Interpret policy differences
alongside `S_common`, which fixes identical Strict-eligible episode IDs under both masks. It does
not isolate mask-by-threshold interactions beyond this common-subset comparison.

- [Coverage](figures/01_policy_coverage.png): counts by age and exact stimulus.
- [Supported primary contrasts](figures/02_primary_age_contrasts.png): pointwise intervals; supported contexts may differ.
- [Identical-membership metric comparison](figures/03_common_membership_metrics.png): processing changes without added episodes.
- [Participant temporal/source walkthroughs](figures/04_source_linkage_walkthrough.png), [source keys](WALKTHROUGHS.md).

All four figures also have SVG and PDF companions. `coverage.csv/parquet` preserves all 24
policy-by-age-by-stimulus counts. The 12-row walkthrough includes native keys and source-field provenance.
Policy-specific complete analyses: [Strict](../Strict/README.md), [Flexible](../Flexible/README.md).
''')
    write(out/'README.md', f'''# Ismini RQ2: bounded immediate route-recall branch

Date: {cfg['date']}. The recall analysis used two frozen gaze endpoints, with
Strict primary and Flexible sensitivity. Prior RQ1/RQ2 artifacts and original sources preserved.
No scores recomputed, raw gaze decoded, new gaze metrics extracted or prediction models trained.

## 1. Source and linkage gate

Verified 42 Younger / 39 Older source rows, six supplied immediate turn-by-turn scores per person:
**486 score cells**, all integer 0-7 and exact string matches to the frozen source views. Both
original copied TXT hashes agree with the integration manifest and original ZIP members. Different
age-table column orders and the unheaded row index are handled by the existing named-column parser.

**483** scores link one-to-one to the existing learning intervals. O08 has three scores without
captured gaze (P1A/P1R/P2M); no gap is filled. Four unclassified learning intervals remain separate.
The 12 EN/DE initial forms provide 84 intersection-item fields; READ_ME explicitly identifies
the six `VSpathturns7` fields. This verifies the task/field/version, not independent historical scoring.
No source respondent PII is exported. Candidate-code identity retains its existing inferred status.

`A_sources/` contains source manifests, score dictionary, original strings, score/linkage tables,
questionnaire-field trace, bounded dictionary excerpts and validation results. The supplied score is
used in original points; no binomial-trial likelihood or new percentage outcome is assumed.

### Historical consistency check

The all81 participant means of the two supplied route scores, expressed as percentages solely for
comparison with the thesis, are shown below. Differences must not be silently repaired or used to
change inclusion. Source-weighting/cleaning and publication versions can differ.

{table(benchmark)}

## 2. Performance support frozen before associations

{table(pd.DataFrame(coverage))}

{table(pd.DataFrame(support_summary))}

Each context contains at most one episode per person. The same person may occur in multiple contexts;
score-cell counts cannot be added as independent people. Three-per-age is only a minimal-redundancy
display screen, not a reliability, power or equivalence guarantee. All 483 captured episodes and all
score levels 0-7 remain in the outputs. `support_frozen_before_associations.json` records the support
table hashes before fitting. No thresholds were selected from statistical significance.

## 3. Statistical specification

For each gaze response:

`gaze ~ age * (recall - 4) + stimulus + Part + (observed_block_position - 2)`
`       + support_between + support_within + (1 | participant)`

Six-level stimulus absorbs route-by-rendering differences; P1A is the reference. Part1/Part2 are
initial-session blocks, not immediate/delayed tests. Block position is determined from complete
captured blocks before quality selection, not from source-order codes. Quality uses the original
between/within-person decomposition in 10-percentage-point units, recomputed on each declared subset.
One age-by-score slope is pooled across contexts. It is not a cell-specific effect or a separated
within-person learning coefficient. Other covariates cancel in the conditional age difference.

`Older - Younger at score s = beta_age + (s - 4) * beta_age_by_score`

Intervals use the complete covariance, including the interaction covariance. All scores are exported
with local support flags; figures/interpretation focus on supported contexts. The original REML
participant-intercept engine, optimizer/positive-definiteness rules and same-design CR1 cluster-OLS
fallback are reused. All comparisons are associations, not evidence that gaze causes recall.

Prespecified-before-new-fit sensitivities: N_design (no quality adjustment), S_common (identical Strict
membership across masks), S_no_realistic, S_abilities (fixed full81 MRT/VSM scaling), S_abstract.
All receive identical estimation and diagnostic procedures under both policies. The Abstract subset
tests reliance on pooling sparse Realistic/ceiling-prone Mixed contexts. No random-slope/model search,
likelihood comparisons of different REML fixed designs, equivalence test or significance tuning.

### Primary coefficient evidence

{table(pd.DataFrame(primary))}

### Age-specific recall slopes

{table(pd.DataFrame(slopes)[['policy', 'feature', 'age_group', 'estimate', 'lower_95', 'upper_95']])}

There are **{len(supported)}** distinct supported primary policy/metric/score contrasts;
**{len(excluded_zero)}** have pointwise intervals excluding zero. These counts are not a hypothesis-test
success rate and do not count repeated context panels as independent estimates. Use the actual
estimates and intervals, not the number of thresholds crossed, to assess the evidence. Full sensitivity,
cluster-OLS and residual results are in the policy reports/tables; no unsupported interval is forced.

### Numerical integrity

{len(df)} fits attempted; {summary['estimated_fits']} estimated, {summary['mixed_effects_fits']} interior
random-intercept fits and {summary['cluster_OLS_fallback_fits']} declared cluster-OLS fallbacks.
Maximum independent fixed-effect GLS reproduction error: {summary['maximum_GLS_crosscheck_error']:.3g}.
Every fit records rank, covariance, optimizer history, ICC, residual shape, bounds and sample sizes.
Participant-deletion influence holds fitted variances fixed; no participant was excluded in response.
Fixed-effect full covariance, membership and responses are saved for later exact contrast verification.

## 4. Scientific interpretation and bounded closure

The source/linkage and support gates pass for a bounded observed-performance comparison, strongest
in Abstract and selected Mixed score levels. This adds task-specific recall evidence beyond the
MRT/VSM branch. It does not demonstrate uniform low- and high-performance overlap in every condition.
Realistic, especially P2R, remains too sparse for robust local statements under the declared screen.

The age-at-equal-score estimates are conditional associations under a pooled linear interaction,
with appreciable uncertainty. Interpret changes across policies, subsets and the cluster-OLS estimator
as robustness limitations, not reasons to select a favorable fit. The separate scientific assessment
in `CONCLUSIONS.md` records the final evidence review without modifying frozen results.

**RQ2 can close provisionally at this bounded scope:** the existing ability branch and this immediate
route-recall branch have both been examined using available linked data and support-aware contrasts.
Neither a confidence interval containing zero nor a coarse equal score establishes practical gaze
similarity, identical strategies or a healthy-aging mechanism. There is no independent equivalence
margin; a formal similarity claim remains unsupported. No RQ3 or additional outcome campaign starts.

## Limitations

- Recall was measured after passive route-video learning. Conditioning on a downstream outcome can
  induce collider/selection associations. This is not an active-navigation accuracy/speed experiment.
- Integer 0-7 scores are coarse; ceiling ties, task difficulty and historical scoring/cleaning uncertainty
  prevent treating equal scores as equal latent cognition or identical measurement reliability.
- Routes recur across renderings. Observed Part/position adjustment does not fully identify prior-route
  learning, carryover or condition effects. O08's unobserved block is never reconstructed from scores.
- Sparse/selective Younger-Realistic coverage, missing gaze, calibration uncertainty and code1 eye-side
  uncertainty remain. Quality adjustment and Flexible eligibility cannot repair these measurements.
- Pooled linear age-by-score slopes may miss context-specific/nonlinear relationships. Current local
  samples do not justify fitting separate flexible curves or interpreting absence of precision as absence
  of association. Gaussian conditional residual diagnostics and cluster-OLS sensitivity are reported.
- Effective independent sample size is participants, not episode/sample counts. Pointwise intervals
  are exploratory and do not control familywise multiplicity. No causal or out-of-sample prediction claim.
- W1 MRT/VSM enters only the optional ability-adjusted sensitivity, not a verified pre-learning baseline.
- A source-value consistency gate is not a raw questionnaire scoring replication or full measurement audit.

## Outputs and reproducibility

- [Strict complete report and figures](Strict/README.md).
- [Flexible complete report and figures](Flexible/README.md).
- [Direct comparison and source walkthroughs](Comparison/README.md).
- [Scientific conclusions](CONCLUSIONS.md).
- `A_sources/validation.json`, `inputs.json`, `preservation.json`, `environment.json`, `applied_protocol.json`
  and sealed `run.json` document source integrity, prior-output preservation and numerical environment.
- {len(file_figs)} figure families, each PNG/SVG/PDF. The same eight families are produced for both policies.

Reproduce into a **new** directory from the IP8 root:

```powershell
.venv/Scripts/python.exe -B -m ip8 rq2-performance --config configs/studies/ismini_rq2_performance.json --output runs/NEW_ismini_rq2_performance
```

The shared parser, fixed source views, frozen global gaze release, participant identities, quality flags,
mixed-model engine, provenance seals and plotting writer are reused. New operational code is limited
to outcome/linkage import, the fixed performance design, support-aware contrasts and branch reporting.
''')
    contrasts_summary, estimator_check, sensitivity_check = [], [], []
    for v in cfg['versions']:
        c = pd.DataFrame(tables[v]['age_contrasts'])
        robust = pd.DataFrame(tables[v]['cluster_OLS_age_contrasts'])
        for f in cfg['features']:
            main = c[(c.model == 'N_quality') & (c.feature == f) & c.supported]
            nonzero = main[(main.lower_95 > 0) | (main.upper_95 < 0)]
            contrasts_summary.append({'policy': v, 'feature': f,
                'supported_scores': ','.join(str(x) for x in main.turn_recall),
                'supported_intervals_excluding_zero': len(nonzero),
                'scores_excluding_zero': ','.join(str(x) for x in nonzero.turn_recall) or 'None'})
            for score in main.turn_recall:
                a = main[main.turn_recall == score].iloc[0]
                b = robust[(robust.feature == f) & (robust.turn_recall == score)].iloc[0]
                estimator_check.append({'policy': v, 'feature': f, 'recall': int(score),
                    'mixed_estimate': a.estimate, 'mixed_lower': a.lower_95, 'mixed_upper': a.upper_95,
                    'cluster_OLS_estimate': b.estimate, 'cluster_OLS_lower': b.lower_95,
                    'cluster_OLS_upper': b.upper_95})
            sensitivity_check += [{'policy': v, **x} for x in c[(c.feature == f) & (c.turn_recall == 4)][
                ['model', 'feature', 'supported', 'estimate', 'lower_95', 'upper_95']].to_dict('records')]
    max_influence = max(abs(x['change_in_full_SE']) for v in cfg['versions']
        for x in tables[v]['primary_influence'] if x['change_in_full_SE'] is not None)
    write(out/'CONCLUSIONS.md', f'''# Consolidated scientific assessment: RQ2 immediate route recall

## What this branch adds

The 486 supplied immediate recall scores are source-consistent and 483 link to recovered learning
episodes. Unlike MRT/VSM, they measure retention from the route-learning task itself. Both age groups
share some exact scores in the same stimulus, particularly Abstract midrange and Mixed high scores.
The shared scores support estimation of conditional gaze associations.
It is not a demonstration of equivalent latent ability, active navigation or a causal age mechanism.

## Supported primary age comparisons

{table(pd.DataFrame(contrasts_summary))}

These are unique policy/metric/score estimates, not independent estimates for every stimulus. The
model pools age-by-recall across six contexts. Local supported levels establish that observations
exist; they do not ensure precise local age slopes. Sparse Realistic/extreme-score cases remain visible
but cannot support generalized claims. Pointwise intervals excluding zero, if any, are exploratory
associations and must survive the actual sensitivity assessment before broader interpretation.

### Estimator sensitivity at the same supported scores

{table(pd.DataFrame(estimator_check))}

OLS uses the identical fixed design and participant-cluster CR1 covariance with G-1 t intervals.
It is a different estimator, not a refitted random-intercept model or a small-sample correction to
MixedLM. Point-estimate changes can reflect cluster weighting and random-intercept assumptions;
uncertainty changes can reflect covariance assumptions and finite independent participant count.
No preferred estimator was selected for smaller intervals or a favorable sign.

### Prespecified specification sensitivity at score 4

{table(pd.DataFrame(sensitivity_check))}

The common subset controls episode composition across masks. Abstract-only and no-Realistic
specifications test dependence on pooled sparse contexts. Additional MRT/VSM adjustment has a
different conditional meaning and uses W1 abilities; it is not the main equal-performance target.
Design-only shows the influence of support adjustment. Results that move across these checks are
not silently averaged or resolved by choosing a favorable specification.

## Model adequacy and remaining assumptions

All {summary['attempted_fits']} declared fits were attempted, with {summary['estimated_fits']} estimated;
{summary['mixed_effects_fits']} used interior participant random intercepts and
{summary['cluster_OLS_fallback_fits']} used the declared fallback. Full numerical/optimizer histories
remain in each policy. Maximum fixed-effect GLS check error is {summary['maximum_GLS_crosscheck_error']:.3g};
largest conditional participant-deletion coefficient change over all primary terms is
{max_influence:.3f} full-fit SE. This influence calculation holds variance components fixed;
it does not justify deleting people or certify that variance estimates are insensitive.

Sample support, historical scoring uncertainty, post-outcome conditioning, repeated route exposure,
linear pooled interaction, coarse score ceilings, missing calibration evidence and selective tracking
coverage limit interpretation. Quality adjustment does not restore missing gaze. No extra nonlinear,
context-specific slope search or predictive model was added because the local cells cannot support
an unconstrained expansion. Missing raw scoring replication is explicitly preserved as a limitation.

## What can and cannot be concluded

The data permit a source-linked, support-aware assessment of age differences in two global gaze
summaries at equal observed immediate recall. They do not permit a general statement that Younger
and Older people with similar performance use the same gaze strategy, or that a healthy-aging
compensation mechanism has been identified. Confidence intervals spanning zero do not establish
practical similarity, and pointwise exploratory differences do not prove a general age effect.
No independent meaningful gaze-equivalence margin is available, so equivalence testing is withheld.

**RQ2 is provisionally complete at the declared available-data scope:** the prior MRT/VSM-conditioned
branch and this immediate-recall-conditioned branch are both documented. The scientific conclusion
must retain the actual conditional estimates, uncertainty and sensitivities above rather than a
binary assertion of either similarity or no relationship. No need to open additional outcomes merely
to seek a different answer. Remaining causal/equivalence questions require stronger design, measurement
evidence or independently justified margins, not automatic model escalation. RQ3 has not been started.
''')
    return summary
