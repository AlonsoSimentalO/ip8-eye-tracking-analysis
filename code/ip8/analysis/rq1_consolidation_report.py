"""Consolidated scientific interpretation from existing estimates, not refitted models."""
import pandas as pd
from ip8.analysis.event_gate_report import table, records
from ip8.analysis.preparation import write_table
from ip8.visualization.rq1_examples import NAMES, STYLES


def reports(out, cfg, chosen, ranks, registries, combined, coverage, links, samples):
    coefficients = combined['coefficients']
    primary = coefficients[coefficients.model == 'M3_quality']
    age_ability = primary[primary.term.isin(['Older', 'MRT_z', 'VSM_z'])]
    if ((age_ability.lower_95 > 0) | (age_ability.upper_95 < 0)).any():
        raise ValueError('Consolidated primary interpretation no longer matches source evidence')
    counts = coverage[(coverage.age_group == 'All') & (coverage.condition == 'All')]
    ptable = primary[primary.term.isin(['Older', 'MRT_z', 'VSM_z', 'Mixed', 'Realistic', 'Route_P2'])][
        ['feature', 'version', 'term', 'estimate', 'lower_95', 'upper_95']]
    sequence = coefficients[coefficients.model.isin(['M1_design', 'M2_abilities', 'M3_quality']) &
                            coefficients.term.isin(['Older', 'MRT_z', 'VSM_z'])][
        ['feature', 'version', 'model', 'term', 'estimate', 'lower_95', 'upper_95']]
    write_table(out/'synthesis/conditioning_sequence', records(sequence))
    qualifiers = coefficients[(coefficients.term.isin(['Older', 'MRT_z', 'VSM_z']) | coefficients.term.str.startswith('Older_x_')) &
                             ((coefficients.lower_95 > 0) | (coefficients.upper_95 < 0))].copy()
    qualifiers['interpretation'] = qualifiers.model.map(lambda x: 'invalid-input measurement stress test; no cognitive interpretation' if x == 'S_raw_M3' else
                                                       'design-adjusted association; different estimand from fully conditioned M3' if x == 'M1_design' else
                                                       'exploratory interaction/subset result; not a replacement for primary evidence')
    write_table(out/'synthesis/age_ability_nonzero_interval_qualifications', records(qualifiers))
    joint = [{'version': v, 'episodes': int(d.all_four_eligible.sum()),
              'people': d[d.all_four_eligible].person_alias.nunique()} for v, d in registries.items()]
    diagnostics = combined['model_diagnostics']
    support = coverage[(coverage.age_group == 'Younger') & (coverage.condition == 'R')][
        ['feature', 'version', 'captured_episodes', 'eligible_episodes', 'eligible_people']]
    conclusions = f'''# Consolidated Ismini RQ1 scientific conclusions

Date: {cfg['date']}. Provisional closure; **no new statistical models were fitted**.
All estimates below are copied from their sealed original releases, not selected
for significance. Strict remains primary and Flexible a sensitivity analysis.

## 1. Question, scope and measurement

RQ1: **How are age group and spatial ability associated with gaze patterns during
route learning, accounting for rendering condition and tracking quality?**

The source registry contains 483 of 486 expected learning episodes, 81 candidate
study people (42 Younger/39 Older), and 12,984,282 learning samples at approximately
300 Hz. O08 lacks three learning episodes. Exact native recording links are separate
from inferred human/age-code mappings. Samples and repeated episodes are not
independent replications of age or ability. The effective person sample is smaller
and endpoint/policy-dependent.

| Metric | Operational meaning | What it does not establish |
| --- | --- | --- |
| Global RMS | Observed-time-weighted spatial spread around an episode's own centroid, normalized screen coordinates | Semantic attention, target identity or saccade amplitude |
| Grid Entropy | Shannon entropy of observed-time occupancy in a 4x4 screen grid, divided by log2(16) | Semantic AOI exploration, transition structure or fixation entropy |
| Temporal RMS Change | Mean local RMS of last three of ten equal-time bins minus first three | A learning rate, centroid shift, causal learning improvement or event-aligned behavior |
| Mean Fixation Duration | Arithmetic mean of complete fixed conservative I-VT candidate event durations, ms | Exact historical Tobii events, static attention or pursuit-free physiological fixation duration |

Global RMS/entropy share the same spatial observations and describe related
properties; they are not independent replications. Temporal RMS adds early/late
organization, and MFD a velocity-defined event aggregate. Units and selected
episode populations differ, so coefficient magnitudes cannot be compared directly
across metrics as effect-strength rankings.

## 2. Coverage and inferential target

{table(counts[['feature', 'version', 'eligible_episodes', 'eligible_people']])}

Strict uses validity0 and >=80% whole-episode / >=50% each of ten-bin support.
Flexible uses validity0+1 and >=50% whole / >=30% each bin. Temporal additionally
requires every early/late bin >=80%/50%, respectively. MFD uses a minimal >=2
complete-event guard; no additional Phase4-eligible episode is lost to it, but a
few eligible Flexible episodes contain very few complete events. All original
483 rows, undefined values and eligibility reasons remain in every source registry.

Common eligibility across all four endpoints, without refitting on it:

{table(pd.DataFrame(joint))}

The existing common-set models fix membership **between policies within an
endpoint**, not across all four endpoints. No new cross-endpoint common-cohort
models were fitted. Representative illustrations below are not analytical
subsamples and do not replace the full-cohort analyses.

Younger-Realistic coverage remains especially limited:

{table(support)}

## 3. Main conditional estimates

Primary M3 includes age, rendering, route, experimental part, standardized MRT40
and VSM24, and between-/within-person support per 10 percentage points; participant
random intercept with REML and pointwise 95% Wald intervals. Score scaling uses the
same full-81 reference. Separate interaction and sensitivity models retain their
original specifications. These are observational associations, not effects of
changing age, ability or quality.

{table(ptable)}

**All 24 primary age/MRT/VSM intervals include zero.** Across the four selected
representations there is no consistently precise independent age/ability
association under the fully conditioned primary specification. This is not a
test of equivalence or proof of no relationship; several intervals permit
substantive positive or negative differences. No smallest scientifically important
effect was prospectively defined, so these results cannot establish practical
equivalence. Directly comparable evidence concerns each operational metric in
this experiment and its observed-support cohort, not cognition or eye behavior
in general.

## 4. Important qualifications: age patterns are not uniformly absent

The statement "we found no age differences" would discard part of the evidence.
For MFD, M1 adjusted for rendering/route/part estimates Older-minus-Younger
**-45.34 [-77.62, -13.05] ms Strict** and **-35.32 [-63.85, -6.80] ms Flexible**.
After including abilities and quality, primary estimates are -30.41 [-75.93, 15.10]
and -28.35 [-64.72, 8.02] ms. Both estimates and precision change. Conditioning
changes the question; attenuation does not prove that abilities mediate age,
quality explains age, or the original age association is false.

Other evidence that must remain visible:

- Flexible temporal M1 has a positive age estimate 0.01016 [0.00098, 0.01934],
  whereas its fully conditioned primary interval includes zero.
- MFD Older-by-Mixed M6 interactions have pointwise intervals excluding zero in
  both views: 29.58 [5.44, 53.72] and 20.81 [0.48, 41.15] ms. They concern an
  age difference in a rendering contrast, not a universal group effect.
- Global RMS Flexible Older-by-Realistic is -0.01284 [-0.02500, -0.00067], without
  the same support in Strict; the sparse/selective cell is particularly limiting.
- Flexible temporal no-Realistic VSM is -0.00706 [-0.01356, -0.00055], an isolated
  subset result, not the full-cohort primary result.
- Primary MFD participant-cluster OLS gives a Flexible age interval excluding
  zero (-39.85 [-74.34, -5.35] ms), whereas MixedLM includes zero. Conversely,
  MFD Mixed-Abstract intervals exclude zero in MixedLM but include zero in
  cluster OLS. Estimator sensitivity prevents a categorical robust-effect claim.
- Raw temporal invalid-input sensitivities can produce huge coefficients and
  pointwise nonzero intervals; they have no cognitive interpretation.

The complete conditioning sequence and every such interval are exported, including
unfavorable/unsupported interpretations. These are multiple exploratory comparisons,
not independently replicated confirmatory discoveries.

## 5. What is more consistent across the measurements

**Rendering relates to recorded gaze organization.** Mixed exceeds Abstract in
both Global RMS (about +0.024 to +0.025) and entropy (+0.061 to +0.062) across
policies; Realistic is lower than Abstract for both global metrics. MFD is shorter
in Mixed than Abstract under MixedLM, with the estimator caveat above. These
directions can coexist: broader/more evenly distributed whole-episode gaze need
not imply longer individual low-velocity events. Temporal coefficients address
early/late *changes*, not the global spatial level; their negative Realistic
contrast is therefore not contradictory to a different global pattern.

**Route is especially associated with temporal change.** P2-minus-P1 temporal
estimates are about +0.0427 in both policies with intervals excluding zero.
Entropy route contrasts are also positive across policies; global RMS is less
consistent in precision, and MFD route intervals include zero. A route effect
is not a general learning effect: route content, camera motion and presentation
properties can differ. There are only six authored stimuli, two routes by three
renderings, not many independent stimulus exemplars establishing a universal
rendering/route effect.

**Tracking support is part of the measurement problem.** Flexible changes both
validity inputs and cohort composition. Frozen global common-set results are
close, suggesting eligibility/composition matters more there than adding code1
within the high-support common set; that is not a causal decomposition. Temporal
requires early/late support and loses additional episodes. MFD is particularly
sensitive to continuity/censoring: more complete observation can preserve longer
events, and quality terms cannot recover omitted events. Processing comparisons
are overlapping views of the same people, not independent replications.

## 6. Reliability, sensitivity and unresolved limitations

The original releases contain {len(diagnostics)} model and endpoint combinations.
{int((diagnostics.estimator.str.contains('MixedLM')).sum())} use mixed models and
{int((diagnostics.estimator.str.contains('OLS')).sum())} use the declared OLS fallback
(the two temporal Raw stress tests). Numerical convergence/GLS checks do not prove
measurement or model adequacy. All source optimizer attempts, residuals,
collinearity, random effects, participant-deletion influence and primary cluster
OLS tables are consolidated without refitting. Global fits include documented
optimizer retries and residual heterogeneity; MFD primary fits are numerically
well behaved but have substantial measurement qualifications.

Reviewed sensitivities include M1-M3 conditioning, separate interactions, common
membership, no Realistic, primary cluster OLS and participant influence; temporal
also has twenty-bin/raw sensitivities, and MFD including-censored/raw means. No
threshold or estimator was selected for a favorable interval. Model confidence
intervals omit reconstruction, identity, score and selection uncertainty.

- Age is Y/O-code-derived, not exact chronological age. MRT40/VSM24 are supplied
  scores; W1 administration context is not a verified pre-learning baseline.
  Published young-only score-label discrepancies remain unresolved.
- Calibration accuracy is unknown. Validity is a signal convention, not a bound
  on spatial accuracy. Sampling density does not increase independent people.
- Selective missingness, quality/age/rendering imbalance and repeated-observation
  assumptions limit comparisons. Gaussian random-intercept structure and linear
  score relationships are approximations; no slope/nonlinearity search occurred.
- MFD held-out reference mean error is approximately 17 ms/7%, with maximum
  about 37 ms. Seven reference people are Older/Mixed only. Earlier full historical
  event-equivalence criteria failed, even though the narrower aggregate gate passed.
- MFD eligible censoring maxima reach 86.97% Strict/95.74% Flexible. Some complete
  events include long slow displacement consistent with I-VT; this does not
  independently identify static fixation versus stimulus following/pursuit.
- Temporal Raw candidates can be extreme because native invalid-eye numbers are
  retained. Raw preservation is not physiological qualification.
- Global metrics do not reveal what objects were viewed, or when an event/decision
  occurred. Source movies are now confirmed locally, but semantic annotation and
  reliable content/frame alignment were not implemented in this task.

## 7. Provisional answer and stopping point

**The recovered data support a reproducible, measurement-qualified RQ1 analysis.
Rendering and, for temporal change, route show more consistent conditional
associations than MRT/VSM. Fully conditioned age/ability estimates remain
insufficiently precise for robust independent-effect or equivalence conclusions.
Nevertheless, design-adjusted age associations and exploratory interactions exist,
especially for fixation duration, and should be reported rather than erased.**

This is a bounded answer for four gaze summaries during this experiment, not a
demonstration that age or spatial ability is irrelevant to gaze. The current
evidence also does not establish younger-low-ability/older similarity. Keep MFD
as an approximate exploratory complement, not exact Tobii ground truth or a
replacement selected because of its age results. Further work should have a
defined scientific target rather than an open-ended search for nonzero intervals.
No RQ2, new feature family, statistical model, score reconstruction or cohort
exclusion was started. The consolidated evidence and illustrations are ready for
review before changing the plan.
'''
    (out/'CONCLUSIONS.md').write_text(conclusions, encoding='utf-8')
    selected_table = chosen[['age_group', 'person_alias', 'condition', 'route', 'phase', 'recording_alias',
                             'stimulus', 'media_interval_id', 'overall_support_percent']]
    lineage = pd.DataFrame(links)
    timings = lineage.envelope_minus_media_duration_ms
    for version in cfg['versions']:
        lines = '\n'.join('- ['+row['age_group']+' '+STYLES[row['condition']]+'](figures/'+row['age_group']+'_'+STYLES[row['condition']]+'.png)'
                          for row in chosen.to_dict('records'))
        (out/version/'README.md').write_text(f'''# {version}: participant-level four-metric examples

Same six episode keys and two people in both policies. Each person contributes
the three renderings of route {cfg['example_route']}; experimental part can differ.
Four metric panels plus a separately labeled original-stimulus context image.
No whole-episode gaze/video-frame overlay or exact frame synchronization claim.

{lines}

All six composites exist in PNG/SVG/PDF. Spatial distributions use every supported
sample with frozen observed-time weights. Entropy uses the original 4x4 grid.
Temporal panels use all ten frozen bins with support shown. MFD displays every
candidate event centroid, colored/sized by duration; gray crosses retain censored
events. Those display centroids are new source-gaze summaries for plotting, not
recovered Tobii fixation points. No event detection or statistical model is rerun.
All displayed values independently reproduce the sealed outputs within 1e-9.

[Selection/methods](../README.md), [scientific conclusions](../CONCLUSIONS.md),
[comparisons](../Comparison/README.md).
''', encoding='utf-8')
    (out/'Comparison/README.md').write_text('''# RQ1 comparison figures

All figures exist in PNG/SVG/PDF; no statistical model is refitted.

- [Primary associations across all metrics](figures/01_primary_associations.png): panel-specific units and endpoint-specific cohorts.
- [Selected participants' metric values](figures/02_selected_values.png): same six episodes, Strict/Flexible; illustrative only.
- [All eligible episode distributions](figures/03_all_episode_distributions.png): all available eligible values; stars show selected Strict examples.
- [Coverage](figures/04_coverage.png): age/rendering/metric/policy support.
- [Observed participant timelines](figures/05_participant_timelines.png): original recording-relative boundaries; selected P1 episodes colored, P2 context gray, gaps unassigned.

[Methods and selection](../README.md), [conclusions](../CONCLUSIONS.md).
''', encoding='utf-8')
    walkthrough = registries['Strict'][registries['Strict'].person_alias.isin(chosen.person_alias)]
    write_table(out/'selection/participant_walkthrough', records(walkthrough))
    readme = f'''# Ismini RQ1: consolidated conclusions and participant illustrations

Completed {cfg['date']}. **Four-metric synthesis plus source-linked descriptive
visualizations; zero new statistical model fits.** Previous releases and original
data remain unchanged. RQ2 and other new analyses were not started.

## Main deliverables

- [Consolidated scientific report](CONCLUSIONS.md): primary associations,
  conditioning sequence, interactions, sensitivities, limitations and provisional answer.
- [Strict six composites](Strict/README.md), [Flexible same six composites](Flexible/README.md).
- [Five comparison figures and participant timelines](Comparison/README.md).
- `synthesis/`: combined estimates, diagnostics, coverage and explicitly qualified
  age/ability intervals from all original models, including unfavorable results.
- `selection/`: full candidate rankings, selected exact keys, all eligible
  episode ranks and complete learning-episode walkthroughs of both people.
- `imagery/`: source inventory, six movie probes, exact movie/recording/file joins,
  selected geometry checks and original middle source frames.
- `event_display_centroids`: all plotted complete/censored candidate centers;
  `visualization_numerical_checks`, `validation.json`, `source_manifest.json`,
  `execution_code_snapshot.zip` and `run.json` preserve reproducibility.

## Scientific conclusion, with a necessary qualification

Primary age/MRT/VSM intervals include zero across all four metrics and both
policies, without demonstrating equivalence or absence of relationships.
Rendering and temporal route patterns are more consistent. **Age differences are
not uniformly absent:** MFD M1 design-adjusted differences have nonzero pointwise
intervals in both policies and attenuate under ability/quality conditioning.
Some interactions, subsets and estimator sensitivities also differ. The full
report distinguishes these questions instead of reducing all results to a single
"no association" statement. No outcome, threshold or estimator was selected here.

## Transparent selection

{cfg['selection']}

{len(ranks)} complete person/route triplets were eligible for ranking. The
selection is conditional on strong joint measurement support and complete P1
coverage, not representative of all 81 people or the sparsely observed
Younger-Realistic group. Two central cases cannot establish group differences.
Metric-based centrality is used only for illustrating typical observed metric
values, never for estimating effects. MRT/VSM scores do not enter selection.

{table(selected_table)}

Exactly {samples:,} native sample rows across these six episodes were read and
used without random subsampling; Strict/Flexible masks and endpoint definitions
remain the frozen analytical conventions. All-cohort comparisons reuse all
eligible source rows, not these examples. Within-person style comparisons keep
route fixed but may change experimental part, exposure order and scene appearance.
The examples are not a new matched experiment or inferential cohort.

## Imagery investigation and overlay decision

The project contains **all six original route movies**, not only screenshots.
`MediaSeq -> MovieSeq -> Media -> File` and native participant/Test/recording links
are exact database joins. Movie dimensions are 1920x1080. For the selected
episodes, MovieSeq placement is (-320,-180) with 1920x1080 media geometry on
1280x720 recording coordinates. This implies a center viewport with origin
(320,180) in source pixels; corner transforms and frozen sidecars agree. The
displayed context crop is this metadata-implied viewport, not independently
verified physical calibration or proof of exactly how the projector displayed it.

Frames are extracted by deterministic middle source-frame index, with no scaling
or re-encoding of original movies. Source identity and geometry are verified;
per-frame display synchronization is not. Selected native envelope minus media
clock duration ranges from {timings.min():.3f} to {timings.max():.3f} ms. The metadata
alone does not establish frame-by-frame timing, decoder latency or dropped frames.
Instructions and archived browser PNGs are not automatically route imagery and
were not used as route overlays or displayed with participant information.

**No whole-episode gaze distribution is superimposed on a static movie frame.**
Even perfect frame synchronization would not make a single frame a valid content
background for 90 seconds of moving imagery. Each composite therefore shows
separate source context and correctly labeled full-episode screen-coordinate
maps. No gaze/video semantic correspondence or frame-locked fixation location
is asserted. This is the scientifically appropriate fallback allowed by the task,
not an unverified overlay made to look aligned.

## Reading the four metric panels

1. Global RMS: all supported sample-time occupancy at 32x32 visualization resolution,
   weighted centroid and a radius equal to RMS. This circle is not a confidence or
   coverage contour. Metric itself is computed from raw normalized coordinates.
2. Entropy: exact original 4x4 observed-time probabilities; all 16 cells labeled.
   These are geometric screen regions, not AOIs with semantic identities.
3. Temporal: ten local-bin RMS values, early/late means and bin support. The stored
   signed difference is reproduced; relative time is not semantic event alignment.
4. MFD: all complete-event source-gaze centroids, marker area proportional to event
   duration with logarithmic duration color; gray crosses are censored candidates.
   Centers use source-gaze time weights for display only and are not claimed as
   Tobii exported fixation points. The endpoint remains an unweighted event mean.

Spatial axes, density/occupancy color limits, event-duration color/area scales and
temporal y limits are shared across all twelve composites. Normalized screen x/y
have different physical dimensions; these plots do not imply degrees of visual
angle or an isotropic millimeter distance. Full native precision is retained in
inputs; printed values are rounded only for figure readability.

## Participant walkthrough and exceptional cases

The two selected people are shown across all six available learning episodes in
`selection/participant_walkthrough` and the comparison timeline. Exact native,
recording, interval, Parquet and movie keys are retained; human-code/age assignment
remains inferred. Source experiment order is used, not inferred from naming.
Timeline gaps are not silently labeled as questionnaires or other activities.
Existing protocol/thesis, reference and exceptional-case evidence is linked through
the input manifest and original reconstruction, not reconstructed speculatively.

The synthesis explicitly retains missing phases, Younger-Realistic support,
optimizer retries, invalid Raw temporal extremes, long slow-displacement I-VT
events and extreme event censoring. See the frozen source reports and
CONCLUSIONS.md; the representative cases do not replace those exceptions.

## Validation, parity and reproducibility

All four endpoints and temporal bins were independently recomputed for each
selected episode/policy and checked against the frozen values (tolerance 1e-9).
Occupancy sums to one; event indices/endpoints match exact source clocks; every
event uses supported screen coordinates. Source keys, media geometry and source
frame dimensions are verified. All consumed inputs and sealed earlier outputs
are hash-checked, and the original study trees are guarded. Both policies receive
the same six four-metric composites. Every plot exists as PNG/SVG/PDF.

Original models: `{cfg['global_models']}`, `{cfg['temporal_models']}`,
`{cfg['fixation_models']}`. No refits, altered eligibility, new scores, new detector,
cross-study harmonization or new RQ. Original source events/samples remain intact.
Applicable baseline components: protocol/source interpretation reused; exact
linkage and full selected-person walkthrough/timelines completed; source imagery
identity/geometry verified; content/frame-locked overlays unsupported and not
created; original exceptional cases retained/referenced; matched visual scope
and numerical/source integrity checked.

```powershell
.venv/Scripts/python.exe -B -m ip8 rq1-consolidate --output runs/<new_directory>
.venv/Scripts/python.exe -B tools/check_repository.py --output runs/<new_checks>
```

Output configuration: `configs/studies/ismini_rq1_consolidation.json`.
`validation.json` records the final preservation, arithmetic and parity checks.
The dated project/study chronology is updated after completion, without editing
this sealed run. Stop for review before any additional research question.
'''
    (out/'README.md').write_text(readme, encoding='utf-8')
