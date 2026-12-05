"""Technical validation figures, without age/ability hypothesis testing."""
import numpy as np
import pandas as pd
from ip8.visualization.phase4 import setup
from ip8.io.tables import load_json


def figures(out):
    plt,save=setup(out)
    d=pd.read_parquet(out/'event_validation.parquet');p=pd.read_parquet(out/'population_support_audit.parquet')
    detectors=list(d.detector.drop_duplicates())
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,version in zip(axes,['Strict','Flexible']):
        held=d[(d.version==version)&(d.split=='heldout')]
        for field,color,offset in [('fixation_sample_F1','#3978a8',-.16),('saccade_sample_F1','#c16c36',.16)]:
            values=held.groupby('detector')[field].mean().reindex(detectors)
            ax.barh(np.arange(len(detectors))+offset,values,height=.3,color=color,label=field)
        ax.set_yticks(range(len(detectors)),detectors);ax.set(xlim=(0,1.03),xlabel='Unweighted mean F1 across 10 held-out segments',title=version)
        ax.legend(fontsize=7)
    fig.suptitle('Historical-label comparison; not physiological ground truth');save(fig,'01_heldout_sample_agreement')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,version in zip(axes,['Strict','Flexible']):
        group=p[p.version==version].groupby(['age_group','condition'],sort=True)
        keys=list(group.groups);base=group.phase4_eligible.sum();temporal=group.temporal_candidate_eligible.sum()
        ax.bar(np.arange(6)-.17,base,width=.32,label='Phase 4 eligible')
        ax.bar(np.arange(6)+.17,temporal,width=.32,label='Temporal candidate')
        ax.set_xticks(range(6),[a+'\n'+c for a,c in keys],fontsize=8)
        ax.set(title=version,ylabel='Episodes');ax.legend(fontsize=8)
    fig.suptitle('First/last three bins: Strict >=80%, Flexible >=50% support');save(fig,'02_temporal_coverage')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,version in zip(axes,['Strict','Flexible']):
        subset=p[p.version==version]
        for age,color in [('Younger','#3978a8'),('Older','#c16c36')]:
            rows=subset[subset.age_group==age]
            ax.scatter(rows.minimum_early_late_support_percent,rows.support_in_spans_at_least_200ms_percent,s=12,alpha=.5,label=age,color=color)
        ax.set(xlabel='Minimum early/late bin support (%)',ylabel='Supported time in >=200-ms continuous spans (%)',title=version,xlim=(0,103),ylim=(0,103));ax.legend()
    fig.suptitle('All 483 episodes/policy: continuity, not an event-accuracy estimate');save(fig,'03_population_continuity')
    a=pd.read_parquet(out/'amplitude_validation.parquet')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,version in zip(axes,['Strict','Flexible']):
        values=a[(a.version==version)&a.contiguous_same_eye_pair&(a.split=='heldout')].absolute_error_deg.sort_values().to_numpy()
        ax.plot(values,np.arange(1,len(values)+1)/len(values));ax.set(xlabel='Absolute matched centroid-angle error (degrees)',ylabel='Cumulative fraction',title=version,ylim=(0,1.01))
    fig.suptitle('Matched continuous fixation pairs only; not fast-saccade amplitude validation');save(fig,'04_matched_centroid_amplitude')
    pilot=pd.read_parquet(out/'temporal_reference_pilot.parquet')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,version in zip(axes,['Strict','Flexible']):
        for rid,rows in pilot[(pilot.version==version)&(pilot.bins==10)].groupby('recording_alias'):
            rows=rows.sort_values('bin');ax.plot((rows.bin-.5)/10,rows.rms_spatial_dispersion,alpha=.5,lw=1)
        ax.set(xlabel='Relative movie time',ylabel='Within-bin RMS (normalized screen units)',title=version)
    fig.suptitle('14 reference segments: Older/Mixed only; no semantic alignment');save(fig,'05_temporal_reference_pilot')
    # Ordinary and exceptional reference trace chosen by disagreement, with declared selection.
    defaults=d[(d.version=='Strict')&(d.detector=='IVT_default_conservative')&(d.split=='heldout')].sort_values('all_row_agreement')
    manifest=load_json(out/'references/reference_manifest.json')['segments']
    for label,row in [('lower_agreement',defaults.iloc[0]),('higher_agreement',defaults.iloc[-1])]:
        meta=next(m for m in manifest if m['recording_alias']==row.recording_alias and m['part']==row.part)
        with np.load(out/'references'/meta['file']) as z:data={k:z[k] for k in z.files}
        prefix=row.part+'_'+row.recording_alias+'_Strict_'
        with np.load(out/'reference_predictions'/(prefix+'IVT_default_conservative.npz')) as z:pred=z['labels']
        with np.load(out/'reference_predictions'/(prefix+'REMoDNaV_dynamic.npz')) as z:dynamic=z['labels']
        t=(data['recording_time_us']-data['recording_time_us'][0])/1e6
        # First complete five seconds, deterministic and independent of outcome scores.
        show=t<5
        fig,axes=plt.subplots(4,1,figsize=(12,7),sharex=True)
        axes[0].plot(t[show],data['gaze_left_x_mm'][show],lw=.6,label='Left X raw mm');axes[0].legend()
        for ax,values,title in zip(axes[1:],[data['type'],pred,dynamic],['Excel','Conservative I-VT','REMoDNaV']):
            ax.step(t[show],values[show],where='post',lw=.8);ax.set_yticks([0,1,2,3],['U','F','S','P']);ax.set_ylabel(title)
        axes[-1].set_xlabel('Seconds from export segment start')
        fig.suptitle(f'{label}: {row.part} {row.recording_alias}, first 5 s; selection by whole-segment agreement')
        save(fig,'06_reference_trace_'+label)
