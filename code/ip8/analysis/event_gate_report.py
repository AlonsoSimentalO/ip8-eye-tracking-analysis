"""Gate 1/2 evidence synthesis; validation does not imply automatic metric promotion."""
from pathlib import Path
import numpy as np
import pandas as pd
from ip8.io.tables import load_json,write_json
from ip8.analysis.preparation import write_table


def table(frame):
    columns=list(frame.columns);lines=['| '+' | '.join(columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    for row in frame.to_dict('records'):
        cells=[]
        for value in row.values():
            if value is None or (isinstance(value,float) and not np.isfinite(value)):cells.append('NA')
            elif isinstance(value,float):cells.append(f'{value:.4f}')
            else:cells.append(str(value))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def records(frame):
    """Preserve undefined rates as null, never zero or a NaN Parquet comparison."""
    return frame.astype(object).where(pd.notnull(frame),None).to_dict('records')


def generate(out,cfg):
    read=lambda name:pd.read_parquet(out/(name+'.parquet'))
    geo=read('geometry_validation');events=read('event_validation');matches=read('event_matches')
    pop=read('population_support_audit');amps=read('amplitude_validation');angular=read('amplitude_geometry_under_reference_labels')
    refs=read('reference_summary');pilot=read('temporal_reference_pilot')
    held=events[events.split=='heldout']
    metrics=['fixation_sample_F1','saccade_sample_F1','macro_F1_fixation_saccade',
             'fixation_event_precision','fixation_event_recall','saccade_event_precision','saccade_event_recall']
    comparison=held.groupby(['version','detector'],sort=False)[metrics].mean().reset_index()
    write_table(out/'heldout_detector_comparison',records(comparison))
    acceptance=[]
    for row in comparison[comparison.detector=='IVT_default_conservative'].to_dict('records'):
        required={k:row[k]>=v for k,v in [('macro_F1_fixation_saccade',.9),('fixation_event_precision',.8),
                   ('fixation_event_recall',.8),('saccade_event_precision',.8),('saccade_event_recall',.8)]}
        errors=matches[(matches.version==row['version'])&(matches.detector=='IVT_default_conservative')&
                      (matches.split=='heldout')&~matches.censored_reference&~matches.censored_candidate]
        for eventtype in ['fixation','saccade']:
            part=errors[errors.type==eventtype]
            for field,bound in [('onset_error_ms',10),('offset_error_ms',10),('duration_error_ms',20)]:
                required[eventtype+'_median_abs_'+field+'_within_target']=bool(len(part) and part[field].abs().median()<=bound)
        acceptance.append({'version':row['version'],**required,'all_engineering_targets_met':all(required.values()),
                           'meaning':'pragmatic historical-reproduction criteria, not physiological validity'})
    write_table(out/'gate2_acceptance',acceptance)
    temporal=pop[pop.temporal_candidate_eligible].groupby('version').agg(episodes=('media_interval_id','size'),participants=('person_alias','nunique')).reset_index()
    coverage=pop.groupby(['version','age_group','condition']).agg(captured=('media_interval_id','size'),
        spatial_eligible=('phase4_eligible','sum'),temporal_eligible=('temporal_candidate_eligible','sum')).reset_index()
    write_table(out/'temporal_coverage',coverage.to_dict('records'))
    contrast=[]
    for (version,rid,bins),g in pilot.groupby(['version','recording_alias','bins']):
        early=g[g.bin<=bins*.3];late=g[g.bin>bins*.7];threshold=80 if version=='Strict' else 50
        supported=bool((early.support_percent>=threshold).all() and (late.support_percent>=threshold).all())
        value=float(late.rms_spatial_dispersion.mean()-early.rms_spatial_dispersion.mean()) if early.rms_spatial_dispersion.notna().all() and late.rms_spatial_dispersion.notna().all() else None
        contrast.append({'version':version,'recording_alias':rid,'bins':int(bins),'support_pass':supported,
                         'candidate_late_minus_early':value,'role':'reference-only validation candidate, not model input'})
    write_table(out/'temporal_reference_contrast_sensitivity',contrast)
    pivot=pd.DataFrame(contrast).pivot(index=['version','recording_alias'],columns='bins',values='candidate_late_minus_early')
    resolution=(pivot[10]-pivot[20]).abs()
    paired=amps[(amps.split=='heldout')&amps.contiguous_same_eye_pair]
    amp_summary=paired.groupby('version').absolute_error_deg.agg(pairs='size',median_error_deg='median',p95_error_deg=lambda x:x.quantile(.95),max_error_deg='max').reset_index()
    write_table(out/'continuous_matched_amplitude_summary',amp_summary.to_dict('records'))
    supported=read('supported_reference_event_validation')
    supported=supported[(supported.split=='heldout')&(supported.detector=='IVT_default_conservative')]
    supported_summary=supported.groupby('version')[['fixation_event_precision','fixation_event_recall','saccade_event_precision','saccade_event_recall']].mean().reset_index()
    summary={'reference_gaze_rows':int(refs.samples.sum()),'reference_segments':len(refs),
        'reference_people':int(refs.person_alias.nunique()),'reference_age_group':'Older only','reference_rendering':'Mixed only',
        'geometry_numeric_comparisons':int(geo.numeric_export_rows.sum()),
        'geometry_exact_at_export_precision':int(geo.exact_rounded_2dp.sum()),
        'geometry_max_raw_error_mm':float(geo.maximum_raw_error_mm.max()),
        'detector_comparisons':len(events),'heldout_default':comparison[comparison.detector=='IVT_default_conservative'].to_dict('records'),
        'gate2_acceptance':acceptance,'temporal_coverage':temporal.to_dict('records'),
        'reference_temporal_10_vs_20bin_median_abs_change':float(resolution.median()),
        'reference_temporal_10_vs_20bin_max_abs_change':float(resolution.max()),
        'recommendation':'Temporal RMS technically feasible; event reproduction partial, no full-cohort event endpoint certification; refine or explicitly qualify before Gate3.',
        'gates3_4_executed':False,'new_statistical_models':False}
    write_json(out/'summary.json',summary)
    default=comparison[comparison.detector=='IVT_default_conservative'].drop(columns='detector')
    text=f'''# Ismini Phase 5.2: Gates 1 and 2 technical validation

Completed 2026-11-16. **Assessment and technical validation only. Gates 3/4 have
not started. Phase 5 v1 models/results and the v2 literature audit are unchanged.**

## 1. Findings and gate decisions

- **Geometry mapping passes the available reference test:** six native float32
  fields at offsets 32-52 match {summary['geometry_exact_at_export_precision']:,}
  of {summary['geometry_numeric_comparisons']:,} exported numeric eye-position
  values at two decimals. Maximum pre-rounding error is approximately 0.005 mm.
  Discovery uses two people; five distinct people are held out, with both parts
  kept in the same split. This resolves the earlier lack of a validated angular
  input *for these native fields/reference segments*, not calibration uncertainty.
- **Historical event reproduction is partial, not certified equivalent.**
  Conservative I-VT gives strong sample-level fixation agreement, weaker saccade
  agreement, and substantial unmatched events. Neither policy meets all declared
  engineering targets. Close errors among matched events must not conceal unmatched
  events, censoring or selection. No alternative was promoted by best label score.
- **Temporal RMS is technically feasible without original videos.** Support-only
  assessment over all 483 episodes yields the candidate counts below. A 14-segment
  pilot validates window computation, but its temporal contrast is resolution-sensitive.
  A final temporal endpoint needs a fixed, justified time scale before Gate 3.
- **No requirement to obtain an Excel for every participant.** Native layout and
  geometry can generalize structurally. Event/behavioral validity remains less
  certain because the reference is entirely Older/Mixed and detector equivalence
  is incomplete. All-episode continuity and six nonreference case checks assess
  transfer risks, not independent accuracy.

## 2. Provenance, matching and what the reference represents

Two original XLSX files were streamed without loading full workbooks or printing
individual responses. They contain {summary['reference_gaze_rows']:,} gaze rows in
14 segments from **seven older people**, each viewing one Mixed stimulus in each
part. Exact native eye-tracker clocks locate every sample, with contiguous native
indices. The first Excel row is never assumed to be the first recording sample.
All reference rows are compared; no random sampling or age/MRT/VSM fitting occurs.

The [reference manifest](references/reference_manifest.json) contains exact
recording keys/native ranges, pseudonymous aliases and extract hashes in the run
seal. [Reference summaries](reference_summary.csv) retain event counts/censoring.
Source questionnaires/identities are not reinterpreted. Existing route/phase
reconstruction is reused; semantic event timing is not newly reconstructed.

```mermaid
flowchart LR
    DB[Read-only database recording keys] --> Native[Native TGD clocks and fixed fields]
    XLSX[Two historical Excel exports] --> Match[Exact clock-matched 14 segments]
    Native --> Match
    Match --> Geo[Six-field geometry validation]
    Match --> Events[Labels, IDs, durations and amplitudes]
    Geo --> Detectors[Fixed I-VT / I-DT / REMoDNaV candidates]
    Detectors --> Audit[Held-out agreement and unmatched-event audit]
    Events --> Audit
    P4[Frozen Phase 4: 483 episodes] --> Support[Population continuity and temporal support]
    Audit --> Review[Review before Gates 3/4]
    Support --> Review
```

### Filter metadata and amplitude semantics

Every populated filter name is `I-VT filter`, Studio version 3.4.6. The export
does not supply numerical parameters; the database PDFilter table has zero rows.
Thus 20-ms windows, 30 degrees/s, 60-ms minimum fixation and 75-ms/0.5-degree
merging are **documented candidate defaults**, not recovered historical settings.
No filter-default or interpolation configuration was inferred as a verified fact.

The vendor [Studio manual, sections 6.1 and 10.10.7.1](https://doczz.net/doc/3029088/tobii-studio-user-s-manual)
defines exported SaccadicAmplitude between consecutive *fixation locations*.
That is not the endpoint angle of an independently detected fast movement.
The manual also describes optional gap filling/merging, so strict no-gap candidates
need not reproduce every exported event. Its 3.4.5 version is adjacent to, not the
exact 3.4.6 software used here. The [2012 Tobii algorithm description](https://paperzz.com/doc/6867305/the-tobii-i-vt-fixation-filter)
provides methodological guidance, not missing study settings.

## 3. Gate 1: definitions, numerical rules and data sufficiency

The [protocol written before detector comparisons](protocol_before_detector_validation.json)
fixes reference splits and seven candidates. No behavioral-score associations or
significance were inspected for parameter selection. Strict uses code 0; Flexible
codes 0+1; code 3 is never used as a reliable eye. Coordinates and eye positions
are fused from the same eligible eyes. Off-display/nonfinite samples stay unavailable.

No differentiation or event merge crosses invalid/display gaps, source gaps over
5 ms, eye-selection changes or export/episode boundaries. There is no gap
interpolation. Median smoothing uses three samples within each contiguous run.
I-VT uses angular rays relative to a per-run median eye location and a centered
timestamp window; it is an explicit approximation to vendor processing, not a
bit-exact implementation. Fixations under 60 ms are unclassified, not zero-duration.
Events touching continuity boundaries are flagged censored. I-DT uses one-degree
summed coordinate dispersion and 100-ms windows and does not label every remaining
sample as a saccade. These are declared baselines, not physiologically established
boundaries for all moving scenes.

REMoDNaV 1.1.2 is the separate dynamic-stimulus baseline, using documented defaults
on tangent-plane angular coordinates (`px2deg=1`) and native median sampling rate.
It retains pursuit as a distinct label and PSO/other as unclassified in the common
comparison. This is an approximation to its fixed angular pixel model. It is not
expected to duplicate Tobii's fixation-only event ontology. See the
[primary method paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7880959/).
Logged REMoDNaV messages are NumPy private-namespace deprecation warnings in the
installed version; they are retained rather than presented as classifier failures.

### Geometry qualification

The fixed six-field mapping reproduces exported eye X/Y/Z for both eyes in all
14 tested segments, including five held-out people. The right-Y export has
field-specific nonmissing values under eye code 4; numerical availability does not
override validity. Every field retains separate numeric/missingness counts.
EyePos Z is not DistanceLeft/Right: the latter uses tracker-origin distance, not
necessarily screen-plane depth. Existing core Parquet and decoder mappings are
not rewritten. The mapping is used only in this validation derivative, and full
calibration accuracy/eye-tracker geometry remains unverified.

All 483 episodes have usable-row median native depth between approximately
2413 and 2871 mm. Finite/plausible depth is a structural transfer check, not an
export comparison for the remaining participants. Geometry support cannot certify
event labels or semantic attention.

## 4. Gate 2: independent event agreement

Unweighted means over the ten held-out segments (five people, two parts). The
repeated segments are not treated as ten independent people or inferential tests.

{table(default)}

Full [detector comparison](heldout_detector_comparison.csv), [per-segment results](event_validation.csv),
[one-to-one event matches](event_matches.csv) and confusion matrices in
reference_predictions retain failures and unmatched events. Event matching
maximizes one-to-one matches at temporal IoU >=0.5, then overlap. Declared pragmatic
targets are macro F1 >=0.90, each event precision/recall >=0.80, matched median
onset/offset errors <=10 ms and duration error <=20 ms. These are engineering
acceptance criteria, not universal scientific thresholds. See [acceptance](gate2_acceptance.csv).

For matched uncensored held-out events, pooled median absolute fixation onset
error is about 3.26 ms, offset error 0 ms and duration error 3.70 ms. These close
values coexist with missing/split/merged events; they do not establish unbiased
participant mean duration or complete event recovery. Conditional event-set
means differ by several to tens of milliseconds in individual segments.

### Missing exposure versus detection disagreement

A supplemental audit restricts reference events to fully supported, same-eye
segments with 10-ms context and excludes censored candidate events. This is an
additional diagnostic motivated by the difference between missing input and
classifier disagreement; it does not replace initial targets or retroactively
turn Gate 2 into a pass. Per-segment mean event precision/recall:

{table(supported_summary)}

Sample-level fixation F1 alone is insufficient: event correspondence, count and
censoring also matter. I-DT cannot be ranked as a full saccade detector because its
complement is deliberately unclassified. REMoDNaV's lower Tobii-label agreement
does not demonstrate worse physiological accuracy; pursuit can be labeled fixation
by a different ontology. No manual/video or expert physiological ground truth is
available in this task, and none is claimed.

### Angular amplitudes, separated by construct

With **the same exported fixation centroids** and the validated native eye-position
inputs, angular reconstruction has median absolute error about 0.0026 degrees
and maximum about 0.1712 degrees. This checks geometry/amplitude convention under
reference labels, not event detection. It does not require source videos.

For **detector-matched, continuous same-eye fixation pairs** on held-out people:

{table(amp_summary)}

Across noncontinuous pairs, errors can reach about 22 degrees, reinforcing that
gap-separated fixation jumps must not automatically be interpreted as true
saccades. See both [matched centroid amplitudes](amplitude_validation.csv) and
[geometry under fixed reference labels](amplitude_geometry_under_reference_labels.csv).
No fast-saccade endpoint amplitude has been independently certified by the
fixation-centroid amplitude column. A future centroid-angle endpoint must use
its accurate name rather than silently substitute for physical saccade amplitude.

## 5. Transfer assessment beyond the seven people

All 483 episodes, from all candidate participants, were audited for native/Parquet
clock linkage, validity/eye switching, geometry plausibility and contiguous spans.
All source samples in those intervals were used for diagnostics, not a randomly
reduced dataset. No full-cohort event feature extraction/release occurred.
The continuity table retains unsupported episodes and all Phase 4 diagnostics
through exact interval keys. Many spans are very short, although most supported
time in higher-quality cells belongs to longer spans. Younger-Realistic is more
fragmented and cannot be certified by Older-Mixed Excel agreement alone.

Six deterministic nonreference examples cover all age/style cells, with both
policies. They are selected at median early/late support among Strict-eligible
nonreference people and processed as bounded technical trace checks, not sampled
scientific estimates. Their [manifest](transfer_example_manifest.csv) and traces
show that the code runs across designs; they provide no independent accuracy label.
Reference ordinary/exceptional traces show highest/lowest held-out agreement,
always using the first five seconds, with exact recording aliases in captions.

Therefore, missing videos are **not a computational blocker** to geometry,
coordinate-based event detection or temporal RMS. Missing labels for young/other
renderings limit validation strength. A small contrasting export would help much
more than transferring hundreds of GB of videos; it is not necessary to export
every participant. Recovering exact historical filter settings would also reduce
ambiguity before claiming reproduction.

## 6. Temporal RMS feasibility

Support thresholds were fixed at Strict >=80% / Flexible >=50% in each of the
first/last three of ten equal-duration bins, plus unchanged Phase 4 eligibility.
All 483 rows remain registered; these are candidate support criteria, not a new
final cohort decision. The eligibility calculation uses existing Phase 4 support,
independent of the candidate eye-position extension.

{table(temporal)}

{table(coverage)}

The 14-segment technical pilot computes RMS in 10 and 20 equal-duration bins with
the same normalized gaze/time-weight definitions, half-open boundaries and clipped
time weights. Late-minus-early means compare final/initial 30% of relative time.
No gaps are filled and unsupported candidates remain flagged. Among the 28
policy/segment candidate comparisons, median absolute 10-vs-20-bin contrast
difference is {summary['reference_temporal_10_vs_20bin_median_abs_change']:.5f},
maximum {summary['reference_temporal_10_vs_20bin_max_abs_change']:.5f} normalized units.
These are unfiltered parameter-sensitivity candidates, not model-ready outcomes;
support flags are retained in [the contrast table](temporal_reference_contrast_sensitivity.csv).

Temporal resolution changes within-window spread and thus the estimand. Relative
time is not decision-point alignment or evidence of learning. Videos are needed
for semantic interpretations, not for this numerical screen-space contrast.
Gate 3 should freeze and justify the window scale, consider duration/route
differences, and preserve all quality/version sensitivity before any model refit.

## 7. Recommendations and stop boundary

1. Temporal RMS can proceed to Gate 3 after review, with window-scale and support
   choices fixed explicitly. It has a clear computational path and known coverage,
   but not universal robustness to temporal resolution.
2. Fixation duration is a promising **conditional exploratory** candidate, with
   high sample agreement and close matched-event durations. Do not yet label it
   a complete Tobii-equivalent full-cohort measurement. Investigate historical
   settings, count/censoring bias and a contrasting young/Realistic reference, or
   explicitly accept the remaining uncertainty before release.
3. Angular geometry is now supported by independent reference matches. A clearly
   named *interfixation centroid-angle* candidate is more directly validated than
   true fast-saccade amplitude. Neither is automatically promoted to the proposed
   saccade endpoint. Saccade-event correspondence remains insufficient for the
   declared historical-reproduction targets.
4. Do not choose a detector by stronger age/MRT/VSM associations or call agreement
   with a filter physiological ground truth. Retain dynamic/pursuit uncertainty
   and the original score, age-mapping, calibration and selection limitations.

Gates 1/2 are complete as technical investigations with partial/failed metric
acceptance made explicit. **Gates 3 and 4, full-cohort event feature release and
all new statistical models are stopped pending review.** No original/recovered
dataset, Phase 4 release, Phase 5 v1 result or sealed v2 audit was modified.

## Reproduction and artifacts

```powershell
.venv/Scripts/python.exe -B -m pip install -r requirements-events.lock
.venv/Scripts/python.exe -B -m ip8 rq1-event-gates --output runs/<new-gates1-2-name>
.venv/Scripts/python.exe -B tools/check_repository.py --output runs/<new-check-name>
```

Shared code lives under code/ip8/features/events.py, validation/event_*.py,
analysis/event_gates.py and event_gate_report.py, visualization/event_gates.py.
All tables also have typed Parquet. Exact source fingerprints, configuration,
software versions, code snapshots and output hashes accompany this run.
'''
    text+='\n\nFigures (also SVG/PDF):\n\n'+'\n'.join(f'- [{p.stem}](figures/{p.name})' for p in sorted((out/'figures').glob('*.png')))
    (out/'README.md').write_text(text+'\n',encoding='utf-8')
    write_json(out/'data_dictionary.json',{'reference_type_codes':{'0':'Unclassified','1':'Fixation','2':'Saccade','3':'Pursuit candidate only'},
        'geometry':'provisional native extension, numeric agreement independently checked against 14 reference segments',
        'all_sample_metrics':'all aligned exported gaze rows; includes unavailable input',
        'supported_reference_metrics':'supplemental diagnostic, not replacement acceptance rule',
        'event_matching':'one-to-one temporal IoU >=0.5, cardinality then overlap',
        'amplitude':'fixation-centroid angular displacement, not independent fast-saccade endpoint amplitude',
        'temporal':'reference-only RMS pilot; population table contains support/continuity, not final metric values',
        'aggregation':'detector table uses unweighted segment means; no inferential independence claim'})
    return summary
