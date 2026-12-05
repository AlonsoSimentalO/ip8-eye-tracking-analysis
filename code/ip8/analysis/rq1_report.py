"""Evidence-based documentation for the first two Ismini RQ1 phases."""
from pathlib import Path
import collections
from ip8.io.tables import write_json


def document(root, out, config, people, registry, grid, census, summary):
    out = Path(out)
    write_json(out/'phase_completion.json', {
        'phase1': {'complete': True, 'scores': 'Imported as historical supplied values, not independently rescored',
                   'cohort': 'Registry retained; no final feature-eligible cohort selected'},
        'phase2': {'complete': True, 'support': 'Joint score/capture/quality coverage audited',
                   'gate_A': summary['gate_A']},
        'phase3_feature_pilot': 'Not executed', 'phase4_full_features': 'Not executed',
        'phase5_inferential_models': 'Not executed'})
    quality = '\n'.join(f"| {r['age_group']} | {config['styles'][r['condition']]} | {r['participants']} | {r['episodes']} | {r['sample_pooled_availability_percent']:.2f}% | {r['sample_pooled_on_display_percent']:.2f}% | {r['episode_availability_median_percent']:.2f}% | {r['episodes_at_or_above_50pct']} | {r['episodes_at_or_above_80pct']} |" for r in summary['quality_by_age_style'])
    score_stats = '\n'.join(f"| {r['age_group']} | {r['field']} | {r['n']} | {r['mean']:.2f} | {r['sample_sd']:.2f} | {r['median']:.2f} | {r['minimum']:g}-{r['maximum']:g} |" for r in summary['score_descriptives'])
    overlap = summary['score_overlap']
    common = '\n'.join(f"- **{field}:** common observed range {overlap[field]['lower']:g} to {overlap[field]['upper']:g}; " + ', '.join(f"{group} {count}" for group, count in overlap[field]['counts_in_common_range'].items())+' participants inside that range.' for field in config['scores'])
    missing = [r for r in grid if not r['captured']]
    missing_text = ', '.join(r['candidate_code']+'/'+r['stimulus'] for r in missing)
    low = []
    for group in config['expected_groups']:
        rows = [r for r in grid if r['captured'] and r['age_group'] == group]
        low.append(f"{group}: {min(r['availability_percent'] for r in rows):.2f}-{max(r['availability_percent'] for r in rows):.2f}%")
    report = f'''# Ismini RQ1: phases 1 and 2

Step 18 (score specification/import) and Step 19 (joint support/EDA).
Date: {config['date']}. Score and episode preparation complete.

**RQ1:** {config['rq']}

## 1. Main findings and decision boundary

- **{summary['people_with_supplied_scores']} candidate people** have supplied MRT and VSM, with
  {summary['age_groups']['Younger']} younger and {summary['age_groups']['Older']} older codes.
  All {summary['score_view_comparisons']} source-view/score comparisons agree; no contradictory score
  was resolved by choosing a convenient source or submission.
- **{summary['captured_candidate_learning_episodes']} captured candidate-linked learning episodes**
  out of {summary['expected_candidate_learning_episodes']} expected participant/stimulus combinations.
  {summary['people_all_six']} people have all six; O08 has three strictly mapped episodes.
  This is capture coverage, not a finalized feature-eligible sample.
- **{summary['unclassified_learning_intervals_retained']} unclassified learning intervals** are retained
  separately. U02 is not reassigned to O08; no gap filling or native identity repair was applied.
- {summary['candidate_learning_samples']:,} historical learning samples support the candidate-linked
  intervals, compared with {summary['all_learning_samples']:,} in all {summary['all_learning_intervals']} interval
  rows. These are existing counts, not newly decoded measurements or independent sample sizes.
- All {summary['recordings_registered_and_footer_verified']} existing recording links and Parquet footer
  counts were checked. No gaze sample payload was read. Quality is reused from the frozen Step 12 tables.

**Gate A:** a bounded feature pilot is scientifically supportable, subject to review.
It is not yet justified to treat every captured episode as a reliable feature
estimate or to fit the final age model. Style-dependent quality differences are
substantial; feature-specific temporal support and stability must be established
in Phase 3. No quality cutoff, exclusion or inferential test was applied here.

## 2. Phase 1: source priorities, imports and preserved meaning

The integrated handover's `Data/TasksInPublications/All.Accuracy.txt` is the
supplied-score reference because it contains all 81 codes and agrees on MRT/VSM
with both subgroup tables and both detailed tables. This is a documented import
priority, not proof that its scoring is independently correct. A disagreement
would stop the workflow rather than overwrite another view.

All five source views are retained separately under `phase1/source_views/` as
CSV/Parquet with original source strings and row provenance. Their leading
unlabelled indices are explicitly named in the derivative, leaving source bytes
unchanged. They must not be concatenated as additional participants.

[Participant/score table](phase1/participants_scores.csv),
[cell provenance](phase1/score_provenance.csv),
[view comparisons](phase1/score_view_comparisons.csv),
[dictionary](phase1/score_dictionary.json), and
[complete recording registry](phase1/recording_registry.csv) provide the audit trail.

MRT40 and VSM24 are separate numeric historical scores; no penalty, correctness,
normalization, imputation, median split or new composite was calculated. The VSM
EN/DE penalty conflict and MRT version correspondence remain open for independent
rescoring. Their supplied values can be used with the recorded qualifications.

Age-group meanings are now explicitly documented by the handover's Y/O nomenclature.
This strengthens cohort-label evidence relative to the older reconstruction
reports, but does not independently establish each native registration's human
identity. Exact ages are left missing; age ranges from the thesis are not imputed.
The handover places ability tests at W1, not as verified pre-learning baselines.
The serialized `.A` participant label is retained without using it as an ability-test timestamp.

O35 and Y40 have supplied VSM despite no recovered raw VSM test answers in the
previous response audit. Those scores remain supplied historical evidence; no
raw response was invented and no repeat submission was selected.

## 3. Phase 2: expected versus captured learning context

The [participant/episode grid](phase2/participant_episode_support.csv) contains
all 81 × six expected combinations. Missing intervals have null quality, not
zero-percent gaze. Missing combinations: **{missing_text}**.

The [exhaustive interval census](phase2/learning_interval_census.csv) retains
all 487 historical movie intervals, including U01/U02. Counts, native keys,
stimuli, routes, styles, boundaries and validity denominators reconcile against
the original media sidecar and reconstruction coverage tables. No per-question
or follow-up gaze is relabelled learning.

The [recording-scope ledger](phase2/recording_scope_ledger.csv) retains all native
attempts, including invalid-flag, partial and no-learning recordings. Their absence
from RQ1 learning summaries is a task/linkage distinction, not a newly applied
quality exclusion. Participant/phase coverage remains Part1 80, Part2 81, W1 79;
missing W1 gaze does not erase a supplied ability score or an available W0 video.

There are **{summary['source_order_vs_test_prefix_mismatches']}** recording-level comparisons where
the supplied source order code differs from the recorded test-name prefix.
These are preserved in the discrepancy ledger; the actual verified media
chronology remains authoritative for exposure, without repairing source labels.

## 4. Supplied-score distributions and overlap

| Age group | Score | N | Mean | Sample SD | Median | Observed range |
|---|---|---:|---:|---:|---:|---|
{score_stats}

These are descriptive summaries of supplied scores, not independent rescorings
or formal hypothesis tests. MRT/VSM histograms use the same fixed 4-point bin
edges for both groups; box plots retain all participant observations.

{common}

The common marginal-range rectangle contains
{overlap['joint_common_range_rectangle']['Younger']} younger and
{overlap['joint_common_range_rectangle']['Older']} older participants. This is
**not** a density-overlap estimate, matching algorithm, subgroup selection or proof
that separate age/ability effects will be estimated precisely. The scatter plot
is necessary to see local sparsity and the dependence between ability measures.
No claim of group equivalence or cognitive strategy follows from range overlap.

## 5. Existing gaze support by age and rendering

| Age group | Style | People | Episodes | Pooled availability | Pooled on-display | Episode median availability | Episodes ≥50% | Episodes ≥80% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{quality}

Availability means any validity-0 eye with finite XY, using all source rows in
the named captured learning intervals as denominator. On-display additionally
requires the existing continuous display bounds. Rates pool **native sample
counts**, not time-weighted exposure. No pupil, fixation, saccade or new gaze
feature is created. Validity is not calibration accuracy.

The 50% and 80% markers are **descriptive sensitivities only**. They neither
define inclusion nor establish contiguous temporal coverage. An episode may
have substantial missing stretches even when its aggregate percentage is high.
Phase 3 must validate feature-specific support rather than inherit these markers
as established scientific thresholds.

Observed episode availability ranges: {'; '.join(low)}. The person/style plot
gives each person one point per style, with native-sample pooling across that
person's captured routes. O08's one-route style summaries are explicitly marked;
they are not treated as two-route summaries. Pooled counts and participant-level
medians answer different descriptive questions.

The quality-versus-ability plots show potential measurement dependence, not
adjusted associations. A quality covariate alone cannot guarantee removal of
selection bias or differential measurement error.

## 6. Reused evidence chain and completion parity

```mermaid
flowchart LR
  H[Supplied score source and row/hash] --> S[MRT/VSM imported without rescoring]
  H -. normalized candidate code .-> P[Candidate participant registry]
  P -. existing code-based identity .-> N[Native participant]
  N --> R[Recording UUID and Parquet footer]
  R --> I[Media interval UUID and observed boundaries]
  I --> Q[Existing frozen quality counts]
  S --> J[New joint support tables]
  Q --> J
```

Solid source-key links do not turn dashed candidate identity links into
independent human verification. The score source is not an eye-tracker measurement.

| Applicable standard component | Status in this stage |
|---|---|
| Protocol-to-data overview | Reused Step 11; current RQ1 scope and score timing documented here and in protocol.json. |
| Exact source/DB/gaze relationships | Registry, score cell provenance, interval census, hashes and native IDs verified. |
| Ordinary participant walkthrough | Fixed Y01 and O01 complete-learning cases, selected by code and coverage, not favorable quality. |
| Exceptional cases | O08 missing three mapped episodes; U01/U02 retained; O35/Y40 raw-score discrepancy; all attempts in registry. |
| Observed temporal diagram | New case timelines use historical start/stop microseconds, separate recording clocks and explicit gaps. |
| Export/decoder validation | Reused existing frozen evidence; not rerun or claimed newly expanded. |
| Stimulus/AOI corroboration | Existing route/style evidence reused. No new frame/AOI investigation; inapplicable to score-import stage. |
| Feature/model analysis | Assigned to subsequent analysis stages. |

## 7. Figures and primary outputs

1. [Participant × episode quality/coverage](figures/01_participant_episode_coverage.png).
2. [MRT/VSM histograms and box plots](figures/02_MRT_VSM_distributions.png).
3. [Age–ability joint support](figures/03_age_ability_joint_support.png).
4. [Person/style quality by age](figures/04_quality_by_age_style.png).
5. [Quality versus ability](figures/05_quality_vs_ability.png).
6. [Observed ordinary-case timelines](figures/06_observed_case_timelines.png).

Each figure also has same-basename SVG/PDF exports. Tables are provided as
CSV and typed Parquet. Detailed [walkthroughs](walkthroughs.md),
[source manifest](source_manifest.json), [completion ledger](phase_completion.json),
[summary](summary.json) and [validation](validation.json) are included.

## 8. Review gate and next action

Phases 1-2 establish a usable supplied-score registry and observable learning
support. A feature pilot is the appropriate next stage, after review. It should
test a small spatial representation across age, style and quality and explicitly
evaluate gaps/time support. Do not automatically carry over all 483 episodes as
feature-eligible or use the plotted thresholds as exclusions.

Before inferential modeling, settle feature-specific eligibility, MRT/VSM model
roles and collinearity, quality sensitivity and the interpretation of post-learning
ability measurement. No final model, effect estimate, p-value or causal conclusion
has been generated by this stage. Performance scores retained in source views
do not introduce a new performance-prediction research question.

## 9. Reproduction and preservation

```powershell
.venv/Scripts/python.exe -B -m ip8 rq1-prepare --config configs/studies/ismini_rq1.json --output runs/<new-name>
.venv/Scripts/python.exe -B tools/check_repository.py
```

The shared Study adapter, source guards, table I/O, provenance and plotting
conventions were reused. Only verified sidecars, supplied tables and Parquet
metadata were read, not native/sample payloads. New artifacts live under runs/.
Consumed sources are hash-checked; pre-existing study/research files are checked
by size/mtime, not fully rehashed gaze bytes. This report does not overwrite the
historical reconstruction, Step 12 quality figures, supplied sources or raw responses.
'''
    (out/'README.md').write_text(report, encoding='utf-8')
    cases = ['# Participant and exceptional-case walkthroughs', '', f'Date: {config["date"]}. No participant or attempt selection applied.', '']
    for code in ['Y01', 'O01', 'O08', 'O35', 'Y40']:
        p = next(p for p in people if p['candidate_code'] == code)
        cases += [f'## {code} / {p["person_alias"]}', '',
                  f'Both supplied scores: source `{p["source_file"]}`, CSV record ordinal {p["source_csv_record_ordinal"]}, export index {p["source_export_row_index"]}.',
                  f'Source SHA-256: `{p["source_sha256"]}`. Raw VSM answers available: {p["VSM_raw_any_test_response"]}.',
                  'Scores are retained without assigning a preferred raw submission. See score_provenance.csv for cell-level evidence.', '',
                  '| Phase | Stimulus | Recording / native participant | Media interval | Native seconds | Samples |',
                  '|---|---|---|---|---|---:|']
        for r in grid:
            if r['candidate_code'] != code: continue
            if not r['captured']:
                cases.append(f'| Missing | {r["stimulus"]} | No strictly mapped capture | Not fabricated | Not fabricated | Not zero-quality gaze |')
            else:
                cases.append(f'| {r["phase"]} | {r["stimulus"]} | `{r["recording_id"]}` / `{r["native_participant_id"]}` | `{r["media_interval_id"]}` | {r["start_us"]/1e6:.6f}-{r["stop_us"]/1e6:.6f} | {r["samples"]:,} |')
        cases += ['', 'Exact native source paths, test keys and recovered Parquet paths are in phase1/recording_registry.csv. Movie keys/bounds/counts are in phase2/learning_interval_census.csv.', '']
    cases += ['## Unclassified captures and other scope exceptions', '',
              'U01/U02 movie rows remain in the interval census, with original recording IDs and counts but no supplied-score join. In particular, the old U02/YO08-to-O08 hypothesis is not applied. No source-code repair is inferred from the availability of O08 scores.', '',
              'All repeated/no-learning/invalid attempts remain in the full recording registry and scope ledger. Source-order versus test-prefix differences are documentary discrepancies; actual verified interval chronology remains the exposure source.', '',
              'The new ordinary-case timeline panels reuse observed intervals. Part1 and Part2 clocks are separate and are not stitched into a fabricated continuous visit. Gaps remain uncolored.']
    (out/'walkthroughs.md').write_text('\n'.join(cases)+'\n', encoding='utf-8')
