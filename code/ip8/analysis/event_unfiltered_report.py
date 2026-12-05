"""Single-policy raw diagnostic reporting, separated from statistical eligibility."""
import numpy as np
import pandas as pd
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import table,records
from ip8.io.tables import write_json
from ip8.visualization.phase4 import setup


def report(out,prior,cfg,tables,population,bins):
    events=pd.DataFrame(tables['event_validation']);input_diag=pd.DataFrame(tables['reference_input_diagnostics'])
    candidates=pd.DataFrame(tables['candidate_events']);pairs=pd.DataFrame(tables['event_matches'])
    amplitude=pd.DataFrame(tables['amplitude_validation']);pilot=pd.DataFrame(tables['temporal_reference_pilot'])
    fields=['all_row_agreement','fixation_sample_F1','saccade_sample_F1','fixation_event_precision',
            'fixation_event_recall','saccade_event_precision','saccade_event_recall','macro_F1_fixation_saccade']
    aggregate=events.groupby(['split','detector'],sort=False)[fields].mean().reset_index()
    write_table(out/'detector_summary',records(aggregate))
    event_diag=candidates.groupby(['detector','type']).agg(events=('start','size'),
        events_including_eye_code2_4=('includes_eye_code2_4','sum'),
        mean_duration_ms=('duration_ms','mean'),median_duration_ms=('duration_ms','median')).reset_index()
    write_table(out/'event_input_diagnostics',records(event_diag))
    # Historical comparisons are read-only, not two processing branches in this run.
    old=pd.read_parquet(prior/'heldout_detector_comparison.parquet')
    raw=aggregate[aggregate.split=='heldout'];comparison=[]
    for row in raw.to_dict('records'):
        for previous in old[old.detector==row['detector']].to_dict('records'):
            r={'detector':row['detector'],'historical_input_policy':previous['version'],
               'comparison_note':'validity, display, geometry and continuity treatment jointly differ; not a causal validity effect'}
            for field in fields:
                if field in previous:
                    r['raw_'+field]=row[field];r['historical_'+field]=previous[field]
            comparison.append(r)
    write_table(out/'historical_comparison',records(pd.DataFrame(comparison)))
    held_default=raw[raw.detector=='IVT_default_conservative'].to_dict('records')[0]
    matched=pairs[(pairs.detector=='IVT_default_conservative')&(pairs.split=='heldout')]
    errors=[]
    for event_type in ['fixation','saccade']:
        group=matched[matched.type==event_type]
        for subset,label in [(group,'all_matched'),(group[~group.censored_reference&~group.censored_candidate],'uncensored_matched_diagnostic')]:
            if len(subset):
                errors.append({'event_type':event_type,'subset':label,'matched_events':len(subset),
                    'median_abs_onset_error_ms':float(subset.onset_error_ms.abs().median()),
                    'median_abs_offset_error_ms':float(subset.offset_error_ms.abs().median()),
                    'median_abs_duration_error_ms':float(subset.duration_error_ms.abs().median())})
    write_table(out/'matched_error_summary',errors)
    contrasts=[]
    for (rid,part,n),g in pilot.groupby(['recording_alias','part','bins']):
        early=g[g.bin<=n*.3];late=g[g.bin>n*.7]
        calculable=early.rms_raw_unbounded.notna().all() and late.rms_raw_unbounded.notna().all()
        contrasts.append({'recording_alias':rid,'part':part,'bins':int(n),
            'raw_late_minus_early_RMS':float(late.rms_raw_unbounded.mean()-early.rms_raw_unbounded.mean()) if calculable else None,
            'status':'raw_candidate_not_statistically_selected' if calculable else 'undefined_not_imputed'})
    write_table(out/'temporal_reference_contrasts',contrasts)
    pop=pd.DataFrame(population)
    coverage=pop.groupby(['age_group','condition']).agg(episodes=('media_interval_id','size'),
        people=('person_alias','nunique'),source_samples=('source_samples','sum'),
        uncomputable_samples=('uncomputable_samples_retained','sum'),
        neither_eye_code01_rows=('rows_neither_eye_code01','sum')).reset_index()
    write_table(out/'population_coverage',records(coverage))
    amp=amplitude[amplitude.split=='heldout']
    amp_summary={'heldout_matched_pairs':len(amp),'median_absolute_angle_error_deg':float(amp.absolute_error_deg.median()),
        'p95_absolute_angle_error_deg':float(amp.absolute_error_deg.quantile(.95)),
        'maximum_absolute_angle_error_deg':float(amp.absolute_error_deg.max()),
        'pairs_including_eye_code2_4':int(amp.includes_eye_code2_4.sum())}
    summary={'processing':'one raw-unfiltered version; no Strict/Flexible branches',
        'reference_segments':len(input_diag),'reference_gaze_rows':int(input_diag.source_samples.sum()),
        'reference_numerically_uncomputable_rows':int(input_diag.uncomputable_samples_retained.sum()),
        'reference_rows_with_neither_eye_code01':int(input_diag.rows_neither_eye_code01.sum()),
        'reference_rows_with_either_eye_code2_4':int(input_diag.rows_either_eye_code2_4.sum()),
        'reference_off_display_raw_rows':int(input_diag.off_display_raw_rows_retained.sum()),
        'population_episodes_retained':len(pop),'population_people_retained':int(pop.person_alias.nunique()),
        'population_source_samples':int(pop.source_samples.sum()),
        'population_numerically_uncomputable_rows':int(pop.uncomputable_samples_retained.sum()),
        'heldout_default':{k:(v if pd.notna(v) else None) for k,v in held_default.items()},
        'amplitude_summary':amp_summary,'new_association_models':False,'gates3_4_executed':False}
    write_json(out/'summary.json',summary)
    plt,save=setup(out)
    fig,ax=plt.subplots(figsize=(11,5))
    labels=list(raw.detector)
    for field,offset,label in [('fixation_sample_F1',-.16,'Fixation'),('saccade_sample_F1',.16,'Saccade')]:
        ax.barh(np.arange(len(raw))+offset,raw[field],height=.3,label=label)
    ax.set_yticks(range(len(raw)),labels);ax.set(xlim=(0,1.02),xlabel='Mean sample F1 across 10 held-out segments',title='One raw version: all numeric validity codes and off-display values included');ax.legend()
    save(fig,'01_raw_heldout_agreement')
    fig,ax=plt.subplots(figsize=(11,4));ax.bar(np.arange(6),coverage.episodes)
    ax.set_xticks(range(6),[r.age_group+'\n'+r.condition for r in coverage.itertuples()])
    ax.set(ylabel='Retained episodes',title='All 483 registered episodes; no quality eligibility')
    save(fig,'02_all_episode_coverage')
    fig,ax=plt.subplots(figsize=(11,4))
    for (rid,part),g in pilot[pilot.bins==10].groupby(['recording_alias','part']):
        g=g.sort_values('bin');ax.plot((g.bin-.5)/10,g.rms_raw_unbounded,alpha=.5)
    ax.set(xlabel='Relative segment time',ylabel='Raw unbounded normalized RMS',title='14 reference-only raw temporal trajectories; not valid-gaze summaries')
    save(fig,'03_raw_temporal_pilot')
    fig,ax=plt.subplots(figsize=(10,4))
    default=candidates[candidates.detector=='IVT_default_conservative']
    groups=default.groupby('type').includes_eye_code2_4.agg(['size','sum'])
    ax.bar(groups.index.astype(str),100*groups['sum']/groups['size'])
    ax.set(xlabel='Candidate event class: 1 fixation, 2 saccade',ylabel='Events containing eye code 2-4 (%)',
           ylim=(0,100),title='Input-quality flags recorded after generation, no event exclusion')
    save(fig,'04_raw_event_flags')
    text=f'''# Phase 5.2 Gates 1/2: single unfiltered recalculation

2026-11-16. This recalculation used one raw-input specification without
validity or quality-based selection. Earlier Strict and Flexible releases
were preserved. The recalculation covered Gates 1 and 2 only and fitted
no RQ1 models.

## What was recalculated

- All **{summary['reference_gaze_rows']:,}** reference gaze rows in 14 segments from
  seven people; same two discovery/five held-out participant split, both parts.
- All seven unchanged detector candidates: **98** segment/detector comparisons.
- Reference-only fixation durations, centroid-to-centroid angular amplitudes and
  10/20-bin temporal RMS candidates. Every candidate event is stored, including
  censored and invalid-input-containing events, with diagnostic flags.
- Population numerical/validity diagnostics for **483 episodes / 81 people** and
  4,830 bins, with no episode eligibility selection. Event measurements
  were restricted to the reference segments.

## Exact input policy and meaning of unfiltered

No native validity code is rejected, including 2/3/4. No on-display restriction,
depth-range restriction, episode support threshold, source-gap cutoff or validity-
dependent eye selection is applied. Finite left/right native gaze and eye-position
channels are averaged regardless of their validity; changes in eye availability
do not split the signal. Original timestamps and all source rows remain intact.
Nonfinite channels cannot form numerical coordinates: they are explicitly reported,
not imputed, and an entirely uncomputable row remains present/unclassified.

The detector definitions themselves remain unchanged: smoothing, velocity windows,
minimum event duration, merging and REMoDNaV's internal defaults still define how
each algorithm works. Removing data-quality filters does not mean removing the
algorithm. Undefined zero-length ray angles remain unclassified rather than
being incorrectly labeled as sacades. These mathematical cases are not silently
turned into plausible measurements.

This separates **generation and diagnostic flags** from **later statistical
eligibility**. It does not make invalid coordinates valid measurements. Raw
numbers stored under code 4 can create artificial jumps, stationary periods,
angles or RMS values. Off-display raw RMS is unbounded and must not be silently
substituted for the original on-display RMS endpoint.

## Inputs retained and flagged

Of the reference rows, **{summary['reference_rows_with_neither_eye_code01']:,}**
have neither eye with code 0/1; **{summary['reference_rows_with_either_eye_code2_4']:,}**
have at least one eye coded 2-4; **{summary['reference_off_display_raw_rows']:,}**
have an off-display raw fused coordinate. All were retained if numerically
computable. Numerically uncomputable reference rows:
**{summary['reference_numerically_uncomputable_rows']}**.

Population coverage, with no exclusions:

{table(coverage)}

The seven reference participants remain Older/Mixed only. Their label agreement
does not independently certify detection in younger or other rendering conditions.

## Agreement against the historical Excel

Unweighted means over ten held-out segments from five people, not ten independent
participants. All aligned gaze rows contribute to comparison. F1 is not exact-row
accuracy; event matching requires one-to-one temporal IoU >=0.5, not identical events.

{table(raw.drop(columns='split'))}

For the unchanged default I-VT candidate, held-out sample F1 is
**{held_default['fixation_sample_F1']:.4f} for fixation** and
**{held_default['saccade_sample_F1']:.4f} for saccade**; event recall is
**{held_default['fixation_event_recall']:.4f}** and
**{held_default['saccade_event_recall']:.4f}**, respectively.
Undefined I-DT saccade precision is null, not zero: its complement is unclassified.
Pursuit from REMoDNaV remains a separate candidate class, not automatically an error
against physiological ground truth. Numerical agreement with Tobii is filter
reproduction evidence, not proof of physiological correctness.

{table(pd.DataFrame(errors))}

Both all-matched and uncensored-matched error summaries are reported. Censoring is
a diagnostic, not a generation exclusion. Unmatched events remain explicitly counted.

## Angular amplitudes and temporal RMS

Amplitude here retains the historical construct: **angle between consecutive
fixation centroids**, not fast-saccade endpoint amplitude. All available matched
fixation pairs are reported without validity/gap-based pair exclusion.
Held-out matched pairs: **{amp_summary['heldout_matched_pairs']}**; median absolute
error **{amp_summary['median_absolute_angle_error_deg']:.5f} degrees**, 95th percentile
**{amp_summary['p95_absolute_angle_error_deg']:.5f} degrees**, maximum
**{amp_summary['maximum_absolute_angle_error_deg']:.5f} degrees**. These errors
exclude unmatched pairs by definition, not because they were successfully recovered.

Temporal RMS is recomputed only for the 14 technical reference segments, with all
finite raw coordinates, no spatial clipping and no quality eligibility thresholds.
Every 10/20-bin candidate is saved; undefined values stay null. Population bin
diagnostics describe numerical availability and code composition, **not valid-gaze
support**. No clinical/cognitive interpretation or new statistical fit is applied.

## Interpretation and scope

The raw outputs and their diagnostics are retained. Historical comparisons
remain read-only and are documented in
historical_comparison.csv. Differences reflect validity, eye fusion, off-display
inputs, depth qualification and continuity jointly; they are not a causal effect
of one switch. Neither better nor worse label agreement would justify treating
invalid inputs as reliable gaze or selecting algorithms by age/MRT/VSM findings.

The diagnostics document which measurements can be generated and which
require quality flags. Full-cohort feature release would require a separate
statistical eligibility policy and validation. The v1 models remain the
reference for the original analysis.

## Artifacts and reproducibility

- candidate_events.csv/parquet: every reference candidate event, durations,
  censoring and invalid-input flags, without quality exclusions.
- reference_events.csv/parquet, event_matches.csv/parquet and event_validation.csv/parquet.
- amplitude_validation.csv/parquet and temporal_reference_pilot.csv/parquet.
- population_input_diagnostics.csv/parquet and population_numeric_bins.csv/parquet.
- Reference sample labels/velocities and confusion matrices in reference_predictions/.
- source_manifest.json, validation.json, environment.json and a code/config snapshot.

```powershell
.venv/Scripts/python.exe -B -m ip8 rq1-event-gates-unfiltered --output runs/<new-unfiltered-run>
```

No source dataset, frozen model result or prior validation output was overwritten.
'''
    text+='\n\nFigures (also SVG/PDF):\n\n'+'\n'.join(f'- [{p.stem}](figures/{p.name})' for p in sorted((out/'figures').glob('*.png')))
    (out/'README.md').write_text(text+'\n',encoding='utf-8')
    return summary
