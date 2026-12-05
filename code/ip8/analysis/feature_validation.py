"""Phase 3 validation across all linked learning episodes, not Phase 4 analysis."""
from pathlib import Path
import collections
import os
import numpy as np
import pyarrow.parquet as pq
from ip8.studies import Study
from ip8.io.tables import load_json,write_json,write_csv,read_csv
from ip8.provenance.store import fingerprint,sha256
from ip8.surveys.sources import file_guard,verify_guard
from ip8.analysis.preparation import write_table
from ip8.features.spatial import fuse,support_weights,spatial_values,temporal_support


def validate(root,out,config_path):
    root=Path(root);out=Path(out);config=load_json(config_path);study=Study(root,'ismini')
    before=file_guard(root);write_json(out/'preservation_before.json',before);inputs={}
    def track(p):inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    track(Path(config_path));track(study.manifest_path);track(study.config_path)
    preparation=root/config['preparation_run'];track(preparation/'run.json');track(root/config['benchmark_review'])
    source=preparation/'phase2/participant_episode_support.parquet';track(source)
    grid=pq.read_table(source).to_pylist();episodes=[r for r in grid if r['captured']]
    if len(episodes)!=483 or len({r['candidate_code'] for r in episodes})!=81:raise ValueError('Expected 483 episodes from 81 participants')
    byrecord=collections.defaultdict(list)
    for row in episodes:byrecord[row['recording_id']].append(row)
    records={r.recording_id:r for r in study.recordings()};values=[];support=[];bins=[];read_rows=0;groups_read=0
    columns=['recording_time_us','gaze_left_x_mm','gaze_left_y_mm','gaze_right_x_mm','gaze_right_y_mm','validity_left','validity_right']
    variants=[('strict_time',0,'both',4,False,5000),('strict_rows',0,'both',4,True,5000),
              ('code01_time',1,'both',4,False,5000),('left_time',0,'left',4,False,5000),
              ('right_time',0,'right',4,False,5000),('grid2_time',0,'both',2,False,5000),
              ('grid8_time',0,'both',8,False,5000),('gap10ms_time',0,'both',4,False,10000)]
    for rid,local in byrecord.items():
        record=records[rid];track(record.parquet);pf=pq.ParquetFile(record.parquet)
        chunks={r['media_interval_id']:[] for r in local}
        for rg in range(pf.num_row_groups):
            stats=pf.metadata.row_group(rg).column(pf.schema_arrow.get_field_index('recording_time_us')).statistics
            if stats and stats.has_min_max and not any(stats.max>=r['start_us'] and stats.min<r['stop_us'] for r in local):continue
            table=pf.read_row_group(rg,columns=columns);data={k:table[k].to_numpy() for k in columns}
            read_rows+=len(data['recording_time_us']);groups_read+=1
            for row in local:
                mask=(data['recording_time_us']>=row['start_us'])&(data['recording_time_us']<row['stop_us'])
                if mask.any():chunks[row['media_interval_id']].append({k:v[mask] for k,v in data.items()})
        for row in local:
            arrays={k:np.concatenate([c[k] for c in chunks[row['media_interval_id']]]) for k in columns}
            t=arrays['recording_time_us'];start=row['start_us'];stop=row['stop_us'];duration=stop-start
            if len(t)!=row['samples']:raise ValueError('Historical interval sample-count mismatch')
            identity={k:row[k] for k in ['candidate_code','person_alias','age_group','condition','route','stimulus','recording_id','media_interval_id']}
            for name,validity,eye,gridn,row_weight,gap in variants:
                xy,valid,screen,eye_mask,eye_screen=fuse(arrays,record.geometry,validity,eye)
                weights,period=support_weights(t,start,stop,gap)
                result=spatial_values(xy,screen,np.ones(len(t)) if row_weight else weights,gridn)
                values.append({**identity,'variant':name,**result,'on_display_rows':int(screen.sum()),
                               'on_display_support_seconds':float(weights[screen].sum()/1e6),'grid':gridn,
                               'status':'conditional_on_observed_support_not_final_feature_eligibility'})
                if name=='strict_time':
                    if int(valid.sum())!=row['code0_any']:raise ValueError('Existing strict validity/finite count not reproduced')
                    temporal,longest=temporal_support(t,weights,screen,start,stop,config['time_bins'])
                    support.append({**identity,'source_rows':len(t),'envelope_seconds':duration/1e6,'native_period_us':period,
                                    'source_sample_availability_percent':row['availability_percent'],
                                    'fused_on_display_time_percent':100*weights[screen].sum()/duration,
                                    'fused_on_display_row_percent':100*screen.mean(),
                                    'fused_off_display_rows':int((valid&~screen).sum()),
                                    'both_eyes_rows':int((eye_mask==3).sum()),'one_eye_rows':int(np.isin(eye_mask,[1,2]).sum()),
                                    'no_eligible_eye_rows':int((eye_mask==0).sum()),
                                    'any_eye_on_display_count_delta_from_frozen':int(eye_screen.sum())-row['code0_any_on_screen'],
                                    'minimum_temporal_bin_support_percent':100*min(temporal),
                                    'longest_unsupported_seconds':longest,'intersample_gaps_gt5ms':int((np.diff(t)>5000).sum()),
                                    'eligibility_threshold_applied':False})
                    for i,v in enumerate(temporal):bins.append({**identity,'temporal_bin':i+1,'fraction_start':i/config['time_bins'],
                                                               'fraction_stop':(i+1)/config['time_bins'],'on_display_time_percent':100*v})
        print(f'Validated {len(support)}/483 learning episodes',flush=True) if len(support)%60<3 else None
    write_table(out/'candidate_values',values);write_table(out/'episode_support',support);write_table(out/'temporal_support_bins',bins)
    baseline={r['media_interval_id']:r for r in values if r['variant']=='strict_time'};deltas=[]
    for r in values:
        if r['variant']=='strict_time':continue
        for field in config['features']:
            a=baseline[r['media_interval_id']][field];b=r[field]
            deltas.append({**{k:r[k] for k in ['candidate_code','condition','media_interval_id','variant']},'feature':field,
                           'primary':a,'alternative':b,'absolute_difference':abs(a-b) if a is not None and b is not None else None})
    write_table(out/'processing_sensitivity',deltas)
    aggregates=[]
    for variant in [r[0] for r in variants[1:]]:
        for field in config['features']:
            d=[r['absolute_difference'] for r in deltas if r['variant']==variant and r['feature']==field and r['absolute_difference'] is not None]
            aggregates.append({'variant':variant,'feature':field,'paired_episodes':len(d),'median_absolute_difference':float(np.median(d)) if d else None,
                               'maximum_absolute_difference':max(d) if d else None})
    write_csv(out/'sensitivity_summary.csv',aggregates)
    coverage=[]
    for age in ['Younger','Older']:
        for style in ['A','M','R']:
            rows=[r for r in support if r['age_group']==age and r['condition']==style]
            coverage.append({'age_group':age,'condition':style,'episodes':len(rows),
                             'median_fused_on_display_time_percent':float(np.median([r['fused_on_display_time_percent'] for r in rows])),
                             'median_longest_unsupported_seconds':float(np.median([r['longest_unsupported_seconds'] for r in rows])),
                             'episodes_all_bins_at_least_50pct':sum(r['minimum_temporal_bin_support_percent']>=50 for r in rows),
                             'episodes_all_bins_at_least_80pct':sum(r['minimum_temporal_bin_support_percent']>=80 for r in rows)})
    write_csv(out/'support_by_age_style.csv',coverage)
    result={'episodes_validated':len(support),'participants':81,'source_learning_rows':sum(r['source_rows'] for r in support),
            'recordings_read':len(byrecord),'parquet_rows_read_in_intersecting_rowgroups':read_rows,'rowgroups_read':groups_read,
            'random_subsampling':False,'resampling':False,'candidate_features':config['features'],'variants':len(variants),
            'source_count_checks_passed':True,'eye_screen_delta_episodes':sum(r['any_eye_on_display_count_delta_from_frozen']!=0 for r in support),
            'null_primary_feature_episodes':sum(r['rms_spatial_dispersion'] is None for r in baseline.values()),
            'source_gaps_gt5ms':sum(r['intersample_gaps_gt5ms'] for r in support),
            'support_by_age_style':coverage,'sensitivity':aggregates,
            'phase4_executed':False,'models_or_inferential_tests':False,'quality_exclusions_applied':False}
    _plots(out,support,deltas,baseline)
    write_json(out/'protocol.json',config);write_json(out/'summary.json',result)
    _report(out,config,result)
    unchanged=all(fingerprint(root/p)==v for p,v in inputs.items());guard=verify_guard(root,before)
    checks={'passed':unchanged and guard['passed'],'consumed_inputs_unchanged':unchanged,'historical_preservation':guard,
            'source_counts_reproduced':True,'all_483_episodes_used':True,'no_subsampling':True,'phase4_not_executed':True}
    write_json(out/'source_manifest.json',inputs);write_json(out/'validation.json',checks)
    if not checks['passed']:raise ValueError('Preservation validation failed')
    return {k:v for k,v in result.items() if k not in ['sensitivity','support_by_age_style']}


def _plots(out,support,deltas,baseline):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'.matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'figures';folder.mkdir()
    def save(fig,name):
        fig.tight_layout()
        for suffix in ['png','svg','pdf']:fig.savefig(folder/(name+'.'+suffix),dpi=150,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for style,color in [('A','#3978a8'),('M','#58a379'),('R','#c16c36')]:
        rows=[r for r in support if r['condition']==style]
        axes[0].scatter([r['fused_on_display_time_percent'] for r in rows],[r['minimum_temporal_bin_support_percent'] for r in rows],s=12,alpha=.6,label=style,color=color)
        axes[1].scatter([r['fused_on_display_time_percent'] for r in rows],[r['longest_unsupported_seconds'] for r in rows],s=12,alpha=.6,color=color)
    axes[0].set(xlabel='Whole-episode supported time (%)',ylabel='Minimum support across 10 time bins (%)',title='Aggregate coverage does not imply uniform support');axes[0].legend()
    axes[1].set(xlabel='Whole-episode supported time (%)',ylabel='Longest unsupported span (s)',title='Gaps retained; no interpolation');save(fig,'01_temporal_support')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,field in zip(axes,['rms_spatial_dispersion','normalized_grid_entropy']):
        rows=[r for r in deltas if r['variant']=='strict_rows' and r['feature']==field and r['primary'] is not None and r['alternative'] is not None]
        x=[r['primary'] for r in rows];y=[r['alternative'] for r in rows];ax.scatter(x,y,s=10,alpha=.5)
        low=min(x+y);high=max(x+y);ax.plot([low,high],[low,high],color='gray',ls='--');ax.set(xlabel='Time weighted',ylabel='Source-row weighted',title=field)
    save(fig,'02_weighting_agreement')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,field in zip(axes,['rms_spatial_dispersion','normalized_grid_entropy']):
        variants=list(dict.fromkeys(r['variant'] for r in deltas))
        vals=[[r['absolute_difference'] for r in deltas if r['variant']==v and r['feature']==field and r['absolute_difference'] is not None] for v in variants]
        ax.boxplot(vals,tick_labels=variants);ax.tick_params(axis='x',rotation=55);ax.set(ylabel='Absolute difference from primary',title=field)
    fig.suptitle('Processing sensitivity; grid resolutions are different representations');save(fig,'03_processing_sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,field in zip(axes,['rms_spatial_dispersion','normalized_grid_entropy']):
        rows=[r for r in support if baseline[r['media_interval_id']][field] is not None]
        ax.scatter([r['fused_on_display_time_percent'] for r in rows],[baseline[r['media_interval_id']][field] for r in rows],s=10,alpha=.5)
        ax.set(xlabel='Fused on-display supported time (%)',ylabel=field,title='Conditional candidate value versus support')
    save(fig,'04_candidate_values_vs_support')


def _report(out,config,s):
    rows='\n'.join(f"| {r['age_group']} | {r['condition']} | {r['episodes']} | {r['median_fused_on_display_time_percent']:.2f}% | {r['median_longest_unsupported_seconds']:.2f} | {r['episodes_all_bins_at_least_50pct']} | {r['episodes_all_bins_at_least_80pct']} |" for r in s['support_by_age_style'])
    sensitivity='\n'.join(f"| {r['variant']} | {r['feature']} | {r['paired_episodes']} | {r['median_absolute_difference']:.6g} | {r['maximum_absolute_difference']:.6g} |" for r in s['sensitivity'] if r['paired_episodes'])
    text=f'''# Ismini RQ1 Phase 3: candidate spatial-feature validation

Step 20. Date: 2026-11-15. Completed validation; Phase 4 is not executed.

## Scope and provenance

All **483** linked captured learning episodes from **81** candidates were used,
without random subsampling or resampling. Three missing O08 combinations and the
four unclassified intervals remain as documented in phases 1-2; they are not
silently assigned. {s['source_learning_rows']:,} learning rows were checked against
the frozen interval counts. {s['recordings_read']} recordings were read one at a
time, using intersecting Parquet row groups; incidental non-learning rows in a
row group were not interpreted as learning. This is exhaustive validation of a
small candidate representation, not a frozen Phase 4 analytical feature release.

No age-effect testing, score-based selection, new score calculation, final cohort
exclusion, ML or inferential model was performed. The young-only published
MRT/VSM label discrepancy and supplied-score provenance remain unresolved and
are carried forward from the companion review in the input manifest.

## Definitions fixed before execution

Two candidate features: **RMS spatial dispersion** is the square root of the
weighted mean squared Euclidean distance from the weighted gaze centroid, in
normalized screen units. **Normalized spatial entropy** is Shannon entropy of
weighted 4×4 screen-cell occupancy divided by log2(16), dimensionless 0-1. It is
not a temporal-sequence entropy, strategy label, fixation detector or semantic AOI.

Each recording's tracking-plane dimensions convert original millimeter values
to x/w and 1-y/h, with top-left origin. Coordinates use continuous float64
arithmetic; no integer pixel rounding is introduced. Eligible validity-0 finite
eyes are averaged if both contribute; otherwise the sole eligible eye is used.
The contributing-eye mask is counted. Off-display fused positions are counted,
never clipped; candidate features are explicitly conditional on fused on-display
gaze. This differs from 'at least one eye on screen' in the old availability
metric. Original values are unchanged.

{config['time_policy']}

This is a declared finite sample-support convention, not a claim that gaze is
known continuously between samples. Unsupported time includes invalid/off-screen
gaze, unrepresented gaps and leading/trailing uncovered spans. Ten equal-duration
bins expose uneven support; supported bin durations reconcile with the episode
total. No missing gap is bridged, no missing sample is synthesized. The grid
boundaries at coordinate 1 belong to the last cell.

Sensitivity variants reuse the same native rows: row weighting, validity 0/1,
left-only, right-only, 2×2/8×8 grids and a 10-ms gap limit. Validity 0/1 is an
uncertainty sensitivity, not adopted as a new truth rule. Grid changes alter the
representation and need not yield identical entropy. Monocular variants change
both measurement and available support, not only numerical precision.

## Technical validation

- Historical sample and strict validity/finite counts reconcile for every episode.
- {s['eye_screen_delta_episodes']} episodes differ from frozen any-eye screen counts;
  this diagnostic is separate from the fused-screen feature denominator.
- {s['source_gaps_gt5ms']} intersample gaps exceed 5 ms within the selected movies.
- {s['null_primary_feature_episodes']} episodes have no primary on-display feature support;
  no-support features are null, not zero. Low-support numeric values are not
  automatically declared reliable.
- Synthetic contracts test constant gaze, boundary/corner coordinates, eye
  fusion, invalid samples and explicit temporal gaps. Feature bounds are checked
  at runtime. All source rows in scope contribute to support accounting.

## Temporal support

| Age group | Style | Episodes | Median fused on-display time | Median longest unsupported seconds | All bins ≥50% | All bins ≥80% |
|---|---|---:|---:|---:|---:|---:|
{rows}

The 50/80% values are descriptive markers, not inclusion policies. Whole-episode
coverage can conceal entire unsupported temporal sections; no threshold is
silently frozen. These percentages have a time/fused-screen denominator and
must not replace prior any-eye native-sample availability percentages without
stating the changed definition.

## Processing sensitivity

| Alternative | Feature | Paired episodes | Median absolute difference | Maximum absolute difference |
|---|---|---:|---:|---:|
{sensitivity}

No arbitrary feature-equivalence tolerance was chosen after inspecting effects.
This stage characterizes processing differences; it does not establish scientific
equivalence just because a median difference is small or an agreement plot follows
the diagonal. The measurements remain conditional on observed gaze, with unknown
calibration accuracy and potentially nonrandom missingness.

## Recommendation and Gate B

**RMS dispersion:** retain as a candidate for Phase 4 subject to feature-specific
support and robustness policies. It measures screen-space spread, not cognitive
exploration or physical visual angle.

**Grid entropy:** retain as a grid-dependent candidate; keep the 4×4 reference
with 2×2/8×8 sensitivities, and do not interpret it as resolution-independent.
Both features require adequate temporal support; neither reconstructs behavior
during missing intervals. Monocular and validity sensitivities must remain
visible in any later inference.

Before Phase 4, review temporal coverage and specify a primary support policy,
its sensitivity alternatives and missing-feature handling. Do not optimize that
policy for age effects, score associations or significance. Preserve all registry
rows and reasons if a feature cannot be supported. The substantial age/style
quality differences and the supplied-score/publication discrepancy remain open.
Phase 4 expansion/release and final model specification require separate review.

## Outputs and reproduction

`candidate_values.csv/.parquet` are validation candidates for all eight variants;
`episode_support` and `temporal_support_bins` provide denominators, contributing
eyes and gaps; `processing_sensitivity` stores paired differences. Keys retain
the original recording and media interval UUIDs. No test-score association is
calculated. `source_manifest.json`, `validation.json` and `run.json` retain hashes
and preservation evidence. Original source and reconstructed datasets are untouched.

Figures (also SVG/PDF):

- [Temporal support and gaps](figures/01_temporal_support.png).
- [Time versus row weighting](figures/02_weighting_agreement.png).
- [Processing sensitivities](figures/03_processing_sensitivity.png).
- [Candidate values versus support](figures/04_candidate_values_vs_support.png).

Reproduce with `.venv/Scripts/python.exe -B -m ip8 rq1-features --config
configs/studies/ismini_rq1_features.json --output runs/<new-name>` from the root.
Use a new directory. This command performs Phase 3 validation only.
'''
    (out/'README.md').write_text(text,encoding='utf-8')
