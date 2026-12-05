"""Matched descriptive reports and source-key walkthroughs for both versions."""
from ip8.analysis.preparation import write_table
from ip8.io.tables import write_json,read_csv
import numpy as np


LIMITS='''Supplied MRT/VSM are historical scores, not independent rescorings. The
young-only publication median/split label discrepancy remains unresolved; no
columns were swapped. Exact ages remain missing, and ability tests are described
as W1 measurements rather than independently verified pre-learning baselines.
Candidate code-to-human identity is not independently proven. Calibration accuracy
is unknown. Finite on-display gaze does not prove semantic attention. Movie content,
order, quality and participant composition can confound apparent age/style patterns.
Features summarize observed gaze, not missing segments or cognitive strategies.
No inferential test, adjusted model, significance threshold, causal estimate or
Phase 5 analysis has been performed. Descriptive correlations are not model results.'''


def reports(out,versions,analysis,comparison,cfg):
    evidence=cfg['validity_evidence']
    dictionary={'rms_spatial_dispersion':'Time-weighted root mean squared distance from the centroid, normalized screen units.',
                'normalized_grid_entropy':'Time-weighted Shannon occupancy entropy in a fixed 4x4 screen grid divided by log2(16).',
                'MRT40':'Historical supplied total, 0-40; original string and provenance retained.',
                'VSM24':'Historical supplied penalized total, -24 to 24; EN/DE penalty detail unresolved.',
                'exact_age_years':'Not recovered as a validated analytical covariate; no age imputation.',
                'Expertise':'Supplied numeric index; weighting not independently reconstructed, not years.',
                'LanguagesSpoken':'Supplied number of languages, original source string retained.',
                'Gender':'Recorded M/F source categories; no inferred biological interpretation.',
                'SleepHours':'Categorical source code 1/2/3; not interpreted as literal hours.',
                'EducationalLevel':'Categorical source code; educational labels/order not newly inferred.',
                'NewLanguageLearning':'Recorded Y/N category.', 'MemoryTraining':'Recorded Y/N category.',
                'eligible':'Version-specific overall AND every-bin support criteria; no row deletion.',
                'person_style_features':'Unweighted mean across eligible routes per person/style; route count retained; not new independent people.'}
    for name,rows in versions.items():
        folder=out/name;policy=cfg['versions'][name];s=analysis[name]['summary']
        write_json(folder/'data_dictionary.json',dictionary)
        write_json(folder/'policy_and_validity.json',{'policy':policy,'thresholds_changed_after_EDA':False,'evidence':evidence,
                                                    'flexible_assessment':cfg['threshold_assessment'],'limitations':LIMITS})
        cases=[r for r in rows if r['candidate_code'] in ['Y01','O01','O08','O35','Y40']]
        write_table(folder/'case_walkthroughs',cases)
        coverage='\n'.join(f"| {r['age_group']} | {r['condition']} | {r['available_episodes']} | {r['eligible_episodes']} | {r['eligible_participants']} | {r['eligible_two_routes']} |" for r in s['coverage_by_age_style'])
        feature_table='\n'.join(f"| {r['age_group']} | {r['condition']} | {r['feature']} | {r['n']} | {float(r['median']):.4f} | {float(r['q25']):.4f}-{float(r['q75']):.4f} |" for r in read_csv(folder/'feature_descriptives.csv'))
        relation_table='\n'.join(f"| {r['age_group']} | {r['condition']} | {r['feature']} | {r['score']} | {r['participants']} | {r['descriptive_spearman']:.3f} |" if r['descriptive_spearman'] is not None else
                                  f"| {r['age_group']} | {r['condition']} | {r['feature']} | {r['score']} | {r['participants']} | Undefined |" for r in analysis[name]['relationships'])
        composition=[]
        for age in ['Younger','Older']:
            ps=[p for p in analysis[name]['participants'] if p['age_group']==age and p['has_eligible_episode']]
            composition.append(f"| {age} | {len(ps)} | {np.median([p['MRT40'] for p in ps]):g} | {np.median([p['VSM24'] for p in ps]):g} | {sum(p['Gender']=='M' for p in ps)} / {sum(p['Gender']=='F' for p in ps)} |")
        composition_table='\n'.join(composition)
        text=f'''# {name}: Ismini RQ1 Phase 4

Date: {cfg['date']}. Role: **{policy['role']}**. Complete descriptive workflow;
Phase 5 not executed. This version uses the same code, features, tables, figures,
variables and reporting template as the parallel version.

## 1. Policy and scientific interpretation

Eligible means finite gaze from eyes with validity **0{' or 1' if policy['max_validity'] else ''}**,
at least **{policy['overall_percent']}% whole-episode fused on-display supported time**,
and at least **{policy['bin_minimum_percent']}% support in every one of ten equal-duration bins**.
Thresholds were fixed before this execution and not selected using significance,
score relationships or desired counts. No random subsampling, downsampling,
interpolation, smoothing or coordinate clipping was used.

The Flexible 50/30 rule is defensible as a declared lower-support exploratory
sensitivity, not a validated universal minimum or equivalent-quality replacement
for Strict. It permits half the episode and 70% of a bin to be unsupported.
Ten bins provide a coarse temporal check, not matched scene events or proof of
missing-at-random observation. Flexible results must not replace Strict simply
because more observations or a stronger association appear.

## 2. Validity verification before interpretation

The [Tobii-authored Studio 3.4.5 manual, section 10.10.9.1, printed page 138]({evidence['url']})
describes legacy code-1/code-3 pairs as one detected eye, probably assigned left
or right. The [vendor training handout, page 42]({evidence['corroboration_url']})
corroborates the pairing. The recorded application is Studio 3.4.6; exact 3.4.6
documentation was not independently located, so the neighboring manual is an
explicit source limitation. Every observed code-1 row in the selected recordings
was checked for its code-3 partner. Flexible uses only the code-1 eye in such a
pair, never averages it with code 3, and rejects code 2/3/4.

This is probable eye identity, not a numerical spatial-accuracy confidence or
calibration guarantee. The modern SDK binary-validity convention must not be
substituted for the recovered legacy 0-4 codes. The observed pair counts and
verification are in `../validity_evidence.json`.

## 3. Feature extraction and participant integration

Per-recording geometry normalizes ADCS millimeters to continuous x/w, 1-y/h.
Both eligible eyes are averaged; a sole eligible eye is retained. Off-display
fused gaze remains counted in diagnostics, not clipped into the screen. Both
features are conditional on on-display observed support and use the exact Phase 3
time-support convention, fixed 4x4 grid and 5-ms gap policy. Formulae and native
episode boundaries are unchanged. Candidate values for all 483 episodes match
Phase 3, including the code-0+1 variant, within the declared numerical check.

MRT/VSM and demographic sources are joined by exact normalized candidate code,
preserving native/source provenance, not inferring biological identity. Demography
comes from the young/older handover tables, with row and hash evidence. Every
version contains all 81 registered people, all 483 captured episodes and all
4,830 temporal-bin diagnostics. The original three missing O08 combinations and
four unclassified intervals retain their Phase 1-2 status, not silently reassigned.

There are **{s['eligible_episodes']} eligible episodes / {s['eligible_people']} people**,
with **{s['people_with_no_eligible_episode']} registered people** lacking an eligible
episode in this version. Unsupported values remain in `episodes_all`, with
explicit reasons. They are not zeros, imputed full-video summaries or automatically
deleted participants.

## 4. Coverage by age and style

| Age group | Style | Captured episodes | Eligible episodes | Unique eligible people | People with two eligible routes |
|---|---|---:|---:|---:|---:|
{coverage}

Person counts within styles are not additive independent sample sizes. One
eligible route is not mistaken for two-route coverage. Equal version scope does
not mean equal selected composition.

## 5. Participant variables, EDA and relationships

`variable_availability` reports missingness in all registered people and the
version's eligible-any-episode set. Both supplied ability scores and the recorded
demographic categories exist for all 81; exact ages are not recovered and are
left null. This source completeness does not prove independently verified values
or complete raw test responses. O35/Y40 VSM provenance caveats remain.

`participant_variable_descriptives` and `demographic_composition` use unique people
within age/style, not one demographic vote per episode. Sleep/education source
codes are categorical; their numeric appearance is not interpreted as hours,
degrees or a continuous predictor. The Expertise source index is not silently
converted into years or independently validated experience.

`feature_descriptives` describes eligible episodes with repeated observations
explicit. `person_style_features` gives each person one route-mean within style
and records one/two-route support. Relationship plots and descriptive tied-rank
correlations use those person/style rows, separately by age/style. They have no
p-values, regression fits, confidence intervals, causal interpretation or automatic
variable selection. Participant/style observations must still be grouped in any
later inferential model. Different route support and cohort composition can
produce apparent relationships.

## 6. Complete matched deliverables

### Recorded participant composition (eligible-any-episode people)

| Age | Unique people | MRT median | VSM median | Recorded gender M / F |
|---|---:|---:|---:|---|
{composition_table}

Both scores, expertise, language count and the recorded categorical demographics
are available for every eligible person. Validated exact ages are missing for all.
Availability and demographic coding limitations remain distinct from measurement
validation. Full distributions by age/style are in the companion tables/figures.

### Feature distributions (eligible episodes)

| Age | Style | Feature | Episodes | Median | Empirical Q25-Q75 |
|---|---|---|---:|---:|---|
{feature_table}

### Observed exploratory feature/ability relationships

| Age | Style | Feature | Score | Unique people | Descriptive rank correlation |
|---|---|---|---|---:|---:|
{relation_table}

These are unadjusted descriptive observations, not tests or independent validation.
Small cells, conditional observation and unequal eligible routes limit interpretation.
Their sign/magnitude must not be used to choose the support policy. Direct
Strict/Flexible relationship and distribution comparisons are provided under
`Comparison/*_comparison.csv`, with identical keys and explicit missing categories.

Tables (CSV and Parquet): `episodes_all`, `participants_all`, `temporal_bins_all`,
`person_style_features`, `coverage_by_age_style`, `feature_descriptives`,
`participant_variable_descriptives`, `demographic_composition`,
`exploratory_relationships`, `variable_availability`, `case_walkthroughs`.
Supporting files: `summary.json`, `data_dictionary.json`, `policy_and_validity.json`.

Figures (PNG/SVG/PDF), identically named and scaled in both versions:

1. [Coverage](figures/01_coverage.png).
2. [Ability distributions](figures/02_ability_distributions.png).
3. [Demographic composition](figures/03_demographic_composition.png).
4. [Feature distributions](figures/04_feature_distributions.png).
5. [Feature/ability relationships](figures/05_feature_ability_relationships.png).
6. [All feature candidates versus support](figures/06_features_vs_support.png).
7. [Temporal support](figures/07_temporal_support.png).
8. [Expertise distribution](figures/08_expertise_distribution.png).

The 483-row registry is exhaustive, while supported feature distributions and
relationships use explicitly eligible rows. The all-candidate support plot makes
the difference visible. No sampling was used to draw the points.

## 7. Source relationships and exceptional cases

```mermaid
flowchart LR
 S[Supplied score and demographic row/hash] -. normalized candidate code .-> P[81-person registry]
 P -. existing candidate identity .-> R[Exact native recording keys]
 R --> I[Verified MediaSeq learning interval]
 I --> F[Same spatial features and support, all 483 episodes]
 F --> E[Explicit version eligibility, no source deletion]
```

`case_walkthroughs` traces fixed Y01/O01 cases and O08/O35/Y40 exceptions through
recording/media IDs, actual interval boundaries, source row/hash, candidate values
and eligibility reasons. The same cases are provided in both versions even where
unsupported. For full participant chronology and native/Parquet lineage, see
`../../2026-11-14_ismini_rq1_phases1_2_v1/walkthroughs.md` and its recording registry.
This stage consumes verified source relationships rather than reconstructing
questionnaire timing or changing old identity hypotheses.

## 8. Limitations and next gate

{LIMITS}

Compare versions using `../Comparison/README.md` before interpreting differences.
Stop for review after this descriptive Phase 4. The Strict policy is primary;
Flexible is a full-depth exploratory sensitivity with an equally complete report,
not a second primary analysis. Neither is chosen for stronger effects.
'''
        (folder/'README.md').write_text(text,encoding='utf-8')
    s=comparison['summary'];factor=s['factorial_coverage']
    cells='\n'.join(f"| {a} | {c} | "+' | '.join(str(next(r['eligible_episodes'] for r in factor if r['age_group']==a and r['condition']==c and r['validity_processing']==p and r['threshold_policy']==t)) for p,t in [('Strict','Strict'),('Flexible','Strict'),('Strict','Flexible'),('Flexible','Flexible')])+' |' for a in ['Younger','Older'] for c in ['A','M','R'])
    text=f'''# Strict versus Flexible: direct Phase 4 comparison

Date: {cfg['date']}. Descriptive comparison only; no Phase 5.

## Matched scope

Both versions use the same 483 episodes, 81 people, spatial feature definitions,
native geometry, time support, participant-variable integration, EDA tables,
eight figure families and report template. `deliverable_parity.json` checks exact
table/report/figure filename parity. All episodes are retained with support flags.

Strict is primary: code 0, overall ≥80%, every bin ≥50%.
Flexible is exploratory: codes 0+1, overall ≥50%, every bin ≥30%.
Flexible thresholds were fixed before outcome exploration.
They are defensible only as explicit lower-support sensitivity, not proof of
equally representative gaze or a universal rule.

## Factorial coverage: validity versus thresholds

| Age | Style | Code 0 + Strict thresholds | Code 0+1 + Strict thresholds | Code 0 + Flexible thresholds | Code 0+1 + Flexible thresholds |
|---|---|---:|---:|---:|---:|
{cells}

The off-diagonal cells isolate mask and threshold changes. Only the first and
last columns define the two analytical versions. The other cells are
comparison diagnostics, not alternative primary cohorts.

Episode membership: **{s['episode_membership']}**.
Participant membership: **{s['participant_membership']}**. Each person's membership
means at least one eligible episode, not complete six-episode coverage.
Use version-specific coverage tables for route/style balance and demographic
tables for the changing participant composition.

## Features and observed relationships

`paired_processing_differences` compares the same episodes with code 0 versus
0+1, both over all 483 retained candidates and over the common eligible set.
This holds episode identity fixed rather than confounding mask effects with
eligibility expansion. `paired_difference_summary` provides absolute differences.

`version_mean_decomposition` uses a declared arithmetic path within age/style:
first change the mask on the fixed Strict set, then change eligibility at fixed
code-0+1 processing. These two mean differences sum to the total version mean
change, but are not causal attribution and depend on this chosen path.

The matched feature distribution and ability-relationship figures use the same
axes/units. Per-version descriptive correlations are exploratory and unadjusted;
different apparent patterns may reflect selection, missingness, route composition
or small cell counts. No stronger relationship establishes a superior policy.

`participants_membership` and `participant_composition_descriptives` show MRT,
VSM and source demographics for common, added, removed and unsupported people.
Do not count newly eligible episodes as newly recruited participants.

## Measurement uncertainty

Legacy code 1 represents a probably identified single eye, paired with code 3;
only that eye is used. Both versions keep code 2/3/4 out. See `../validity_evidence.json`
and the identical source interpretation in each report. The additional code-1
time contribution is quantified per episode and per-version summary. Its magnitude
does not validate spatial accuracy. Lowering coverage thresholds adds a separate
and potentially larger uncertainty from unobserved exposure.

{LIMITS}

## Outputs

Tables: `episode_membership`, `factorial_coverage`, `paired_processing_differences`,
`version_mean_decomposition`, `participants_membership`,
`participant_composition_descriptives`, `paired_difference_summary`, all CSV/Parquet.
Direct keyed comparisons additionally cover feature distributions, exploratory
relationships, demographic categories and participant-variable descriptives.

- [Factorial coverage](figures/01_factorial_coverage.png).
- [Fixed-episode processing comparison](figures/02_paired_processing.png).
- [Participant score composition](figures/03_score_composition.png).
- [Arithmetic mean decomposition](figures/04_version_mean_decomposition.png).

Use these alongside the complete Strict and Flexible reports. No rows were
silently deleted and no inferential modeling or Phase 5 was started.
'''
    (out/'Comparison/README.md').write_text(text,encoding='utf-8')
    top=f'''# Ismini RQ1 Phase 4: two complete parallel versions

Completed {cfg['date']}. **Strict primary; Flexible exploratory. Phase 5 not executed.**

- [Strict full report](Strict/README.md): {analysis['Strict']['summary']['eligible_episodes']} eligible episodes,
  {analysis['Strict']['summary']['eligible_people']} eligible participants; all 483 episode rows retained.
- [Flexible full report](Flexible/README.md): {analysis['Flexible']['summary']['eligible_episodes']} eligible episodes,
  {analysis['Flexible']['summary']['eligible_people']} eligible participants; all 483 episode rows retained.
- [Direct comparison](Comparison/README.md): mask/threshold factorial, fixed-set
  differences, participant composition and arithmetic mean decomposition.

Each version has the same 11 CSV/Parquet table families, eight PNG/SVG/PDF figure
families and report/dictionary/policy files. `deliverable_parity.json` verifies
matching names. Shared input hashes, code/configuration and regression evidence
are in `source_manifest.json`, `protocol.json`, `validation.json`, `run.json`.

The legacy validity interpretation was checked before branch interpretation.
The Flexible 50/30 thresholds are a declared exploratory stress test, not a
scientifically validated quality equivalence or a policy tuned to associations.
No sample resampling/subsampling, score repair, imputation, inference or training.

{LIMITS}

Review coverage and composition before approving any later modeling. Reproduce:
`.venv/Scripts/python.exe -B -m ip8 rq1-phase4 --output runs/<new-name>`.
Original sources, previous releases and chronological records are preserved.
'''
    (out/'README.md').write_text(top,encoding='utf-8')
