"""Measurement-qualified fixation-duration reporting, with no inherited scope claims."""
import pandas as pd
from ip8.io.tables import write_json
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records, table
from ip8.analysis.phase5_report import LIMITATIONS


LIMITS = LIMITATIONS.replace('bounded outcomes and', 'positive duration outcomes and').replace(
    'No gaze metrics were added and no subsequent phase was started.',
    'This supplement adds reconstructed mean fixation duration only. Earlier results are unchanged; no other RQ or training was started.')

FIGURES = [
    '01_coverage', '02_endpoint_distribution', '03_primary_coefficients', '04_model_sequence',
    '05_interactions', '06_residual_diagnostics', '07_influence', '08_sensitivities',
    '09_event_midpoint_profiles', '10_ability_composition', '11_ability_relationships',
    '12_residual_groups', '13_ability_overlap', '14_subset_sensitivities', '15_event_quality']

SPEC = '''M1: age + rendering + route + part; M2: M1 + MRT40 + VSM24;
M3 (primary association specification): M2 + between-person mean support and
within-person support deviation; M4/M5: separate age-by-MRT/VSM interactions;
M6: age-by-rendering; S_common: fixed common episode IDs; S_no_realistic:
eligible Abstract/Mixed only. Additional M3 sensitivities use means including
boundary-censored events and Raw unfiltered means, respectively, on identical
primary membership. They do not replace the complete-event endpoint.

The response is milliseconds, not log duration, and every fixation contributes
once. Models use the established participant random-intercept REML framework,
fixed full-81 score scaling and quality per 10 percentage points. Younger,
Abstract, P1 and Part1 are references. Pointwise 95% Wald intervals are exploratory;
the additional primary cluster-OLS uses CR1/G-1 t intervals. Nonconverged,
boundary or numerically inadequate random effects trigger the existing explicit
fallback. No significance-driven model, cutoff, transform or detector selection.
All optimizer attempts, residual skewness/kurtosis, covariance/rank, marginal
predictions outside physical duration bounds, cluster-OLS and participant influence
are reported. Participant deletions hold variance components fixed and are never
used as exclusions. These are association models, not predictive training.
'''


def reports(out, cfg, results, generated, source_samples, event_count):
    primary, qualities, coverage, sensitivities = [], [], [], []
    for version, (tables, summary, fitted) in results.items():
        registry = pd.DataFrame(fitted[('M3_quality', cfg['features'][0])][5])
        full = pd.read_parquet(out/version/'episode_registry.parquet')
        desc = registry.groupby(['age_group', 'condition'], sort=False).agg(
            episodes=('media_interval_id', 'size'), people=('person_alias', 'nunique'),
            mean_duration_ms=('mean_fixation_duration_ms', 'mean'), median_duration_ms=('mean_fixation_duration_ms', 'median'),
            sd_duration_ms=('mean_fixation_duration_ms', 'std'), median_complete_events=('complete_fixation_events', 'median'),
            minimum_complete_events=('complete_fixation_events', 'min'), median_censored_fraction=('censored_fraction', 'median'),
            maximum_censored_fraction=('censored_fraction', 'max')).reset_index()
        write_table(out/version/'feature_descriptives', records(desc))
        diagnoses = full.groupby(['eligible', 'eligibility_reason'], dropna=False).agg(
            episodes=('media_interval_id', 'size'), people=('person_alias', 'nunique')).reset_index()
        write_table(out/version/'eligibility_audit', records(diagnoses))
        eligible_ids = set(registry.media_interval_id)
        raw = generated[(generated.version == 'Raw') & generated.media_interval_id.isin(eligible_ids)]
        q = {'version': version, 'episodes': len(registry), 'participants': registry.person_alias.nunique(),
             'minimum_complete_events': int(registry.complete_fixation_events.min()),
             'median_complete_events': float(registry.complete_fixation_events.median()),
             'median_censored_fraction': float(registry.censored_fraction.median()),
             'maximum_censored_fraction': float(registry.censored_fraction.max()),
             'raw_mean_defined_same_membership': int(raw.mean_fixation_duration_ms.notna().sum())}
        qualities.append(q)
        p = [r for r in tables['coefficients'] if r['model'] == 'M3_quality' and r['term'] != 'Intercept']
        primary.extend({'version': version, **r} for r in p)
        coverage.extend({'version': version, **r} for r in tables['model_coverage'] if r['model'] == 'M3_quality')
        sensitivities.extend({'version': version, **r} for r in tables['coefficients'] if r['model'].startswith('S_'))
        fig_links = '\n'.join('- ['+n+'](figures/'+n+'.png)' for n in FIGURES)
        interactions = [r for r in tables['coefficients'] if r['term'].startswith('Older_x_')]
        text = f'''# Ismini RQ1 Phase5 v3: {version}

Completed {cfg['date']}. {'Primary' if version == 'Strict' else 'Sensitivity'} analysis.

## Measurement and selection

Outcome: **reconstructed mean complete-fixation duration in milliseconds** using
the unchanged conservative I-VT candidate (30 deg/s, centered 20-ms velocity,
three-sample median, minimum 60 ms, <=75-ms/0.5-degree merging within continuous
input runs). No interpolation across unavailable samples, >5-ms source gaps or
eye-selection changes. Eye positions come from exactly time-linked native fields;
recording-specific geometry comes from the reconstructed database metadata.

All 483 episodes were generated before analytical eligibility. {len(registry)}
episodes/{registry.person_alias.nunique()} people satisfy the unchanged Phase4
support policy and >=2 complete fixation events. Generation retains Raw, code0
and code0+1 inputs, all event boundaries and censor flags. Strict uses code0 and
Phase4 80% whole/50% each of ten bins; Flexible uses code0+1 and 50% whole/30%
each bin. These are separate detector-input and cohort-selection layers.
Original raw gaze and all numerical candidates remain unchanged.

The admission audit validated the aggregate approximately against fourteen
Older/Mixed reference segments (seven people), not exact historical event labels
and not all age/rendering groups. Held-out whole-reference median absolute mean
error is about 17 ms/7%; maximum about 37 ms. Reference-setting defaults and
filter behavior remain uncertain. Fixations can include smooth stimulus-following
under a velocity definition; without pursuit ground truth they should not be
interpreted as uniquely static attention or a direct cognitive mechanism.

## Model specifications

{SPEC}

## Primary estimates

{table(pd.DataFrame(p)[['term', 'estimate', 'standard_error', 'lower_95', 'upper_95']])}

## Experimental and measurement support

{table(desc)}

Censoring is relative to continuity/eye-switch boundaries, not only video edges.
Complete-event means can remain selected even in high-support episodes. Whole-time
support adjustment cannot eliminate this selection or calibrate event boundaries.
`feature_descriptives`, `eligibility_audit`, `episode_registry` and the shared
generation tables retain every relevant count and reason. The minimum two-event
rule is a guard, not a reliability certification. Missing/excluded analytical
episodes are retained in the registry, and no participant was randomly sampled.

## Exploratory interactions

{table(pd.DataFrame(interactions)[['model', 'term', 'estimate', 'lower_95', 'upper_95']])}

## Numerical adequacy and sensitivities

{table(pd.DataFrame(tables['model_diagnostics'])[['model', 'episodes', 'participants', 'estimator', 'ICC', 'residual_skewness', 'standardized_residual_max_abs']])}

{summary['models_estimated']}/{summary['model_fits_requested']} fits estimated;
{summary['fallback_fits']} declared OLS fallbacks. See `optimizer_attempts.json`
for every warning/retry. Independent GLS equations crosscheck fixed-effect vectors.
`primary_cluster_OLS`, `primary_influence`, `residual_by_age_style`,
`design_collinearity`, `random_intercepts` and explicit `model_membership` provide
the same diagnostic scope as earlier endpoints. Native-duration models are
descriptive Gaussian approximations; skewness/heterogeneity remain limitations.

The full, common, no-Realistic, including-censored and Raw sensitivities are all
reported regardless of association direction. Raw candidates on invalid stored
numbers are measurement stress tests, not cognitive evidence. Censored-event
means use truncated durations and change the estimand. Neither sensitivity
automatically establishes a better primary policy. Younger-Realistic remains
small/selective; interactions based on it require particular restraint.

## Figures and tables

All figures exist in PNG/SVG/PDF. All applicable previous Phase5 families are
present; temporal RMS trajectories are replaced by descriptive fixation-duration
profiles binned by event midpoint, without adding a temporal-change outcome.
Additional event-quality plots show count/censoring dependence.

{fig_links}

All 13 baseline table families are present, plus feature-descriptive and eligibility
audits. [Comparison](../Comparison/README.md), [general report](../README.md).

## Limitations and stop boundary

{LIMITS}

Unknown event error, unmatched/censored event selection and narrow reference
coverage add measurement uncertainty absent from the model intervals. This is an
additional approximate operationalization, not a repaired historical Tobii file.
No global RMS/entropy or temporal RMS models were refitted; no new RQ was started.
'''
        (out/version/'README.md').write_text(text, encoding='utf-8')
    write_table(out/'Comparison/measurement_quality_comparison', records(pd.DataFrame(qualities)))
    write_table(out/'Comparison/primary_estimates', primary)
    write_table(out/'Comparison/primary_coverage', coverage)
    write_table(out/'Comparison/all_sensitivity_coefficients', sensitivities)
    pivot = generated.pivot(index='media_interval_id', columns='version', values='mean_fixation_duration_ms')
    pivot.columns = [v+'_mean_fixation_duration_ms' for v in pivot.columns]
    write_table(out/'Comparison/all_episode_measurement_comparison', records(pivot.reset_index()))
    ctext = f'''# Phase5 v3: Strict / Flexible direct comparison

Both use the same detector and complete-event definition. Different validity inputs
change detection before averaging; different Phase4 thresholds change membership.
The fixed common-set model separates membership from input changes. It is not an
independent replication, and common-set differences are not causal validity effects.

## Coverage and event quality

{table(pd.DataFrame(qualities))}

{table(pd.DataFrame(coverage))}

## Primary associations (ms)

{table(pd.DataFrame(primary)[['version', 'term', 'estimate', 'lower_95', 'upper_95']])}

## Interpretation and sensitivities

Compare the complete `coefficients_comparison`, `contrasts_comparison`,
`model_diagnostics_comparison`, `primary_cluster_OLS_comparison`,
`residual_by_age_style_comparison`, `subset_sensitivities` and
`all_sensitivity_coefficients` tables. `all_episode_measurement_comparison`
retains Raw/Strict/Flexible candidate means on all 483 episode keys, including
undefined values rather than silently deleting them. `primary_coverage` exposes
Younger-Realistic selection. Approximate reference agreement does not validate
measurement invariance between ages or rendering conditions.

## Figures (PNG/SVG/PDF)

- [Primary estimates](figures/01_primary_comparison.png).
- [Identical common set](figures/02_common_set.png).
- [Including-censored sensitivity](figures/03_censoring_sensitivity.png).
- [Participant-cluster OLS](figures/04_cluster_OLS_comparison.png).
- [Separate interactions](figures/05_interactions_comparison.png).

All applicable earlier comparison families are represented. The temporal-specific
twenty-bin RMS comparison is replaced by this endpoint's censoring sensitivity;
no invented temporal RMS equivalence is claimed. Both analytical branches have
identical table/report/figure deliverables. No significance-driven selection.

{LIMITS}

[Strict](../Strict/README.md), [Flexible](../Flexible/README.md), [general report](../README.md).
'''
    (out/'Comparison/README.md').write_text(ctext, encoding='utf-8')
    summary = {'stage': 'Phase5 v3 mean fixation duration association supplement', 'generation_episodes': 483,
               'generation_people': 81, 'source_samples': source_samples, 'retained_fixation_events_all_views': event_count,
               'generation_input_views': ['Raw', 'Strict', 'Flexible'],
               'versions': {v: {'episodes': r[1]['eligible_episodes'], 'people': r[1]['eligible_people'],
                                'models_estimated': r[1]['models_estimated'], 'fallback_fits': r[1]['fallback_fits']} for v, r in results.items()},
               'measurement_status': 'approximate aggregate reference agreement; not exact historical event reconstruction',
               'other_metrics_or_RQs_started': False}
    write_json(out/'summary.json', summary)
    text = f'''# Ismini RQ1 Phase5 v3: mean fixation duration

Completed {cfg['date']}. This supplement adds **one approximately validated event
aggregate** to the existing three gaze endpoints. It does not replace or refit the
earlier RMS/entropy/temporal results. No other RQ, saccadic metric or training.

## Measurement validation, then conditional execution

[Admission audit](../{cfg['validation_run'].split('/')[-1]}/README.md) reuses the
unchanged detector and the same fourteen exact native/Excel segments from seven
Older/Mixed people. Both validity input views passed the pre-execution aggregate
tolerances against whole and support-qualified complete-reference sets, including
the held-out people. Whole-reference held-out median absolute error is ~17 ms
(~7%); worst ~37 ms (<=14.2%). This is useful approximate aggregate recovery,
not exact event reproduction or physiological ground truth. No historical filter
settings were invented or parameters tuned. All 42 current reference/input
re-executions then reproduced frozen labels exactly.

## Generation and statistical membership are separate

Processed all **483 episodes / 81 people / {source_samples:,} native samples**.
Retained **{event_count:,} candidate fixation events** across Raw/code0/code0+1
views, all censoring flags, per-sample native times/labels and source linkage.
No episode was quality-excluded at generation. Raw includes invalid/off-display
native values for diagnostic purposes. Their presence does not establish
valid gaze.

The response is the unweighted mean of complete event durations, milliseconds.
Completeness is an explicit endpoint rule; censored events remain stored and have
an all-event sensitivity. Detection is nonlinear, so analytical validity-input
views must be calculated before averaging, separately from the raw stress test.
The unchanged Phase4 support rules plus >=2 complete events determine model
membership; all 483 rows and reasons remain in each registry.

{table(pd.DataFrame(qualities))}

Each branch receives ten existing-framework specifications, complete diagnostics,
participant-variable integration and **15 matched figure families** (PNG/SVG/PDF).
Comparison contains five figure families and all direct tables. Existing temporal
plots that are specific to RMS are explicitly adapted to event midpoint profiles
and censoring sensitivity, not silently omitted or mislabeled.

## Review reports and figures

- [Strict primary report](Strict/README.md); figures: `Strict/figures/`.
- [Flexible sensitivity report](Flexible/README.md); figures: `Flexible/figures/`.
- [Direct comparison](Comparison/README.md); figures: `Comparison/figures/`.
- [Reference audit figures](../{cfg['validation_run'].split('/')[-1]}/figures/01_mean_agreement.png).
- Generation: `generation/events_all.parquet`, `episode_candidates_all.parquet`,
  `event_midpoint_bins_all.parquet`, `labels_all/*.npz` (exact clocks and labels).
- `reference_reexecution`, `transfer_quality_all_episodes`, `validation.json`,
  `source_manifest.json`, `deliverable_parity.json` and `run.json` record technical
  checks, provenance, preservation and matched outputs.

## Scientific interpretation

Primary estimates and uncertainties are in the two reports and the direct
comparison, with the same age/ability/rendering/quality conditioning as earlier
Phase5 models. Repeated episodes do not increase the independent age/ability
sample size. Selective support, censoring, unknown calibration, narrow reference
coverage and historical score/identity limitations remain. Neither a nonzero
coefficient nor a converged model establishes a causal cognitive mechanism.

{SPEC}

{LIMITS}

## Reproduce

```powershell
.venv/Scripts/python.exe -B -m ip8 rq1-fixation-audit --output runs/<new_audit>
.venv/Scripts/python.exe -B -m ip8 rq1-fixation-phase5 --output runs/<new_model_run>
```

The model command requires the successful audit referenced in the configuration.
To consume a new audit, use a separately versioned configuration pointing to it.
Original/frozen artifacts remain read-only. Stop after this supplement for review.
'''
    (out/'README.md').write_text(text, encoding='utf-8')
    return summary
