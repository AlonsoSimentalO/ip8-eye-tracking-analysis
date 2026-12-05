"""Matched pilot reports, uncertainty screens and explicit admission decisions."""
import numpy as np
import pandas as pd
from ip8.io.tables import write_json
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import table,records


def generate(out,cfg,agreement,metrics,sensitive,transitions,transfer):
    reference=pd.DataFrame(agreement);primary=reference[reference.primary_fixed_time_map]
    grouped=[]
    for alias,g in primary.groupby('recording_alias'):
        tp,fp,fn,tn=[int(g[k].sum()) for k in ['TP','FP','FN','TN']]
        grouped.append({'recording_alias':alias,'person_alias':g.person_alias.iloc[0],
            'activation_mean':float(g.activation_agreement.mean()),'pooled_positive_F1':2*tp/(2*tp+fp+fn),
            'specificity':tn/(tn+fp),'object_screens_passed':int(g.screen_pass.sum()),'objects':len(g)})
    write_table(out/'reference_recording_summary',grouped)
    dwell=pd.DataFrame(metrics);s=pd.DataFrame(sensitive);tr=pd.DataFrame(transitions)
    keys=['policy','recording_alias','window','aoi_name']
    joined=s.merge(dwell[keys+['dwell_fraction']],on=keys,suffixes=('_perturbed','_base'),validate='many_to_one')
    joined['absolute_change']=abs(joined.dwell_fraction_perturbed-joined.dwell_fraction_base)
    # Symmetric visibility/observability changes can make a fraction undefined; do not fill with zero.
    sensitivity_summary=joined.groupby(keys,dropna=False).agg(maximum_absolute_change=('absolute_change','max'),
        comparable_variants=('absolute_change','count')).reset_index()
    sensitivity_summary['above_operational_005_flag']=sensitivity_summary.maximum_absolute_change>cfg['dwell_fraction_absolute_sensitivity_flag']
    write_table(out/'dwell_stability',records(sensitivity_summary))
    base=tr[(tr.offset_ms==0)&(tr.dx_px==0)&(tr.dy_px==0)&(tr.residence_ms==cfg['primary_residence_ms'])]
    tk=['policy','recording_alias','window']
    compare=tr.merge(base[tk+['observed_object_to_object_count']],on=tk,suffixes=('_variant','_base'),validate='many_to_one')
    compare['relative_count_change']=np.where(compare.observed_object_to_object_count_base>0,
        abs(compare.observed_object_to_object_count_variant-compare.observed_object_to_object_count_base)/compare.observed_object_to_object_count_base,np.nan)
    compare['zero_baseline_nonzero_variant']=(compare.observed_object_to_object_count_base==0)&(compare.observed_object_to_object_count_variant>0)
    tsum=compare.groupby(tk).agg(maximum_relative_count_change=('relative_count_change','max'),
        zero_baseline_nonzero_variant=('zero_baseline_nonzero_variant','max')).reset_index()
    tsum['above_operational_020_flag']=(tsum.maximum_relative_count_change>cfg['transition_relative_sensitivity_flag'])|tsum.zero_baseline_nonzero_variant
    write_table(out/'transition_stability',records(tsum))
    reference_pass=bool(primary.screen_pass.all())
    summary={'phases':'1-3 plus rendering transfer investigation; no Phase4',
        'reference_recordings':7,'reference_gaze_samples':190270,'reference_object_screens':len(primary),
        'reference_object_screens_passed':int(primary.screen_pass.sum()),'reference_fixed_map_all_screens_pass':reference_pass,
        'pilot_episodes':int(dwell.media_interval_id.nunique()),'pilot_people':int(dwell.person_alias.nunique()),
        'policies':{v:{'window_object_rows':int((dwell.policy==v).sum()),
            'dwell_005_flagged':int(sensitivity_summary.loc[sensitivity_summary.policy==v,'above_operational_005_flag'].sum()),
            'transition_020_flagged_windows':int(tsum.loc[tsum.policy==v,'above_operational_020_flag'].sum())} for v in cfg['policies']},
        'rendering_pairs_investigated':len(transfer),'A_R_annotations_admitted':False,
        'dwell_admission':'conditional technical candidate, source reproduction and local uncertainty require review' if reference_pass else 'not admitted: reference gate incomplete/failed',
        'transition_admission':'exploratory state descriptor only; no eye-movement/strategy claim or full-cohort admission',
        'semantic_landmark_roles':'unresolved beyond original IDs; referenced chapter4 inaccessible',
        'new_association_models':0,'full_cohort_conversion':False}
    from ip8.visualization.phase4 import setup,COLORS
    plt,save=setup(out)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    g=pd.DataFrame(grouped)
    axes[0].bar(g.recording_alias,g.pooled_positive_F1);axes[0].set(ylim=(0,1),ylabel='Pooled positive-hit F1',title='Seven historical P1M references')
    axes[0].tick_params(axis='x',rotation=45)
    matrix=primary.pivot(index='recording_alias',columns='aoi_name',values='positive_F1')
    im=axes[1].imshow(matrix,vmin=0,vmax=1,aspect='auto');axes[1].set_xticks(range(len(matrix.columns)),matrix.columns,rotation=90)
    axes[1].set_yticks(range(len(matrix)),matrix.index);axes[1].set_title('Per-object F1; empty = no positive comparison')
    fig.colorbar(im,ax=axes[1]);fig.suptitle('Fixed metadata time map: no best-offset selection');save(fig,'01_reference_reproduction')
    for policy in cfg['policies']:
        folder=out/policy;folder.mkdir();plt,save=setup(folder)
        p=dwell[dwell.policy==policy];st=sensitivity_summary[sensitivity_summary.policy==policy];tbase=base[base.policy==policy]
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for stimulus in ['P1M','P2M']:
            x=p[(p.stimulus==stimulus)&p.dwell_fraction.notna()]
            for age in COLORS:
                xx=x[x.age_group==age]
                axes[0].scatter(xx.local_observed_coverage,xx.dwell_fraction,s=12,alpha=.5,label=stimulus+' '+age,color=COLORS[age],marker='o' if stimulus=='P1M' else 'x')
        axes[0].set(xlabel='Observed / full visible time (10ms integration)',ylabel='Dwell / observed-visible time',ylim=(0,1));axes[0].legend(fontsize=6)
        axes[1].hist(st.maximum_absolute_change.dropna(),bins=np.linspace(0,1,21));axes[1].axvline(.05,color='red',linestyle='--')
        axes[1].set(xlabel='Maximum absolute fraction change under declared perturbations',ylabel='Window/object cases')
        fig.suptitle(policy+': pilot only, pooled objects/people are not independent observations');save(fig,'01_dwell_coverage_stability')
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for minimum in cfg['residence_ms']:
            xx=tr[(tr.policy==policy)&(tr.offset_ms==0)&(tr.dx_px==0)&(tr.dy_px==0)&(tr.residence_ms==minimum)]
            axes[0].plot(range(len(xx)),xx.observed_object_to_object_count,'o-',label=str(minimum)+'ms',markersize=3)
        axes[0].set(xlabel='Pilot recording/window index',ylabel='Direct object-to-object state changes');axes[0].legend(fontsize=7)
        axes[1].scatter(tbase.observed_exclusive_seconds,tbase.object_transitions_per_observed_minute,s=18)
        axes[1].set(xlabel='Observed exclusive-state time (s)',ylabel='Transitions / observed minute')
        fig.suptitle(policy+': residence and observed-state diagnostics, not saccades');save(fig,'02_transition_stability')
        local=p.groupby(['stimulus','age_group']).agg(episodes=('media_interval_id','nunique'),people=('person_alias','nunique'),
            median_local_coverage=('local_observed_coverage','median'),unobserved_or_invisible=('dwell_fraction',lambda x:x.isna().sum())).reset_index()
        text=f'''# {policy}: AOI measurement pilot

All selected windows/source rows retained. Original whole-episode eligibility is recorded,
not used to remove pilot cases. This is not a representative age-effect analysis.

{table(local)}

[Dwell coverage/perturbation figure](figures/01_dwell_coverage_stability.png),
[transition stability figure](figures/02_transition_stability.png). Both also have SVG/PDF.
Shared CSV/Parquet tables in the parent retain policy and exact episode/window/object IDs.
`sample_labels/` preserves every pilot-window clock, coordinates, flags and memberships,
including unknown/overlap states. No gap interpolation, imputation, smoothing or detector.

Dwell is supported native time inside an active, visible original polygon, divided by
supported visible time. Full visibility is separately integrated at 10ms independently of
gaze; source-sampled visibility is also retained. Simultaneous AOIs are not additive categories.
Spatial +/-10px and temporal +/-one-frame/about100ms probes are uncertainty diagnostics,
not calibrated error bounds. No annotation was shifted to improve an age/score relationship.

Transition counts require directly adjacent exclusive state runs, both meeting residence.
Unknown/overlap/gaps/short intervening states are never deleted and bridged. State0 is valid
other content; direct object counts exclude transitions involving state0. Camera-driven
membership changes remain possible, even without activation. These are not detected saccades.
'''
        (folder/'README.md').write_text(text,encoding='utf-8')
    main=f'''# Ismini AOI phases 1-3 and rendering transfer pilot

Completed technical execution, 2026-11-20. No Phase4/full-cohort extraction, association models,
score changes or saccadic-amplitude work. All originals/frozen releases remain unchanged.

## Phase1: measurement contract

`protocol_before_measurement.json` freezes windows [10,30) and [45,65) movie seconds, original
IDs, linear vertex interpolation, step activation, declared final hold, fixed metadata clocks,
Strict/Flexible views and perturbations before comparison. No semantic equivalence between B/Build/T
labels or cross-route synonyms is asserted. Madhumitha thesis Chapter4 Google link could not be
accessed; no navigation-relevant-landmark ontology is invented. The original handover and parsed
sources remain the provenance reference. Source/fixation validation is distinct from native dwell.

## Phase2: historical hit reproduction

All 190,270 P1M reference gaze rows from seven Older people were clock-aligned exactly.
Exported fixation coordinates and existing type labels validate hits; no fixation detector was run.
All 17 AOIs evaluated under nominal native/media onset mapping. Unknown points are not zeros.
Offset probes are diagnostics only; the nominal mapping is never replaced by the best result.

{table(g)}

{int(primary.screen_pass.sum())}/{len(primary)} object/recording engineering screens pass at the fixed map.
Screens require >=99% activation agreement, >=95% positive-hit F1 and >=95% specificity where
defined. These are pilot operational tolerances, not externally validated scientific reliability.
No-positive objects retain false-positive/activation evidence rather than invented F1=1.
[Reference figure](figures/01_reference_reproduction.png). Full offset and per-object results:
`reference_agreement.csv/parquet`; original source-label caches: `references/`.

## Phase3: native dwell and state-sequence measurements

Eleven episodes from nine people: all seven historical P1M references plus C0016/C0064
in P1M and P2M. Extra cases reuse previous illustrative people; not new independent population
validation or randomly sampled analysis. Every selected native episode is read at original rate;
only the predefined windows receive pilot measurements. All 483 full-cohort rows remain in
the previous frozen registry. No exclusions based on quality, metrics or scores.

[Strict report/figures](Strict/README.md), [Flexible report/figures](Flexible/README.md).
Paired tables: `dwell`, `dwell_sensitivity`, `dwell_stability`, `transitions`,
`transition_events`, `transition_stability`, `pilot_episode_registry`. Native window arrays
retain missing/overlap flags and original eligibility. No model is fit to these repeated rows.

## Added pre-Phase4 rendering-transfer investigation

All six original films are decoded only for video-structure diagnostics at 4fps/320x180;
native gaze is not downsampled. See [candidate correspondence](Transfer/figures/01_heldout_correspondence.png),
[P1 candidate overlays](Transfer/figures/P1_candidate_transfer.png),
[P2 candidate overlays](Transfer/figures/P2_candidate_transfer.png).

Identity, constant temporal shift and robust affine temporal/translation candidates use movie
skyline masks only, fitted on nine source times and evaluated at eight held-out times per pair.
Wrong-route controls, ambiguity, absent sky and pixel/frame resolution remain explicit. No gaze,
age or performance informs the transform. These coarse structural diagnostics do not certify
facade edges, road footprints, individual ROI geometry or semantic roles. No global homography
or nonlinear warp was validated. Strong mask similarity alone is not a transfer admission.

{table(pd.DataFrame(transfer))}

No A/R annotation release or cross-rendering gaze metric was generated. Local landmark checks
and temporal/object uncertainty remain necessary before any such transfer is admitted.

## Gate results and limitations

{table(pd.DataFrame([{'policy':v,**summary['policies'][v]} for v in cfg['policies']]))}

Dwell admission: **{summary['dwell_admission']}**.
Transitions: **{summary['transition_admission']}**.
Original AOI names represent objects/regions, not yet validated navigation importance. Active
can be off-crop; missing gaze, changing camera geometry and unverified absolute calibration
remain. A passed historical reference gate is conditional/transitive stimulus timing evidence,
not independent display photodiode synchronization for every participant. MFD mean agreement
does not validate event-level AOI assignment. No practical similarity, age effect or healthy-aging
conclusion follows from this technical pilot. RQ1/RQ2 findings remain unchanged.

Inputs/hashes, protected-file guard, environment, exact membership, source IDs and code digest
are preserved in `inputs.json`, `preservation.json`, `environment.json`, sealed `run.json` and
the applied protocol. Reproduce into a new run:

```powershell
.venv/Scripts/python.exe -B -m ip8 ismini-aoi-pilot --output runs/NEW_ismini_aoi_pilot
```

Vendor basis for linear vertex interpolation and activation: Studio 3.4.5 manual sections8/10,
[vendor-authored adjacent-version manual](https://doczz.net/doc/3029088/tobii-studio-user-s-manual).
Exact 3.4.6 UI/settings and independent semantic thesis details remain unavailable.
'''
    (out/'README.md').write_text(main,encoding='utf-8')
    return summary
