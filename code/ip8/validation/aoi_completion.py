"""Complete source-linked pilot illustrations and verify the coarse measurement branch."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from ip8.io.tables import load_json,write_json
from ip8.io.studio_aoi import read_studio_aois
from ip8.provenance.store import new_run,finish_run,sha256
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records


def run(root,out):
    source=root/'runs/2026-11-20_ismini_aoi_pilot_v1'
    review=root/'runs/2026-11-20_ismini_aoi_pilot_review_v1'
    coarse=root/'runs/2026-11-20_ismini_aoi_coarse_pilot_v1'
    seals={}
    for directory in [source,review,coarse]:
        m=load_json(directory/'run.json')
        if m['status']!='complete':raise ValueError('Incomplete input run')
        for p,h in m['outputs'].items():
            if sha256(directory/p)!=h:raise ValueError('Input output seal mismatch')
            seals[(directory/p).relative_to(root).as_posix()]=h
    cfg=load_json(source/'protocol_before_measurement.json')
    obj={s:read_studio_aois(root/p) for s,p in cfg['definitions'].items()}
    d=pd.read_parquet(source/'dwell.parquet');c=pd.read_parquet(coarse/'coarse_dwell.parquet')
    primary=c.query('dx_px==0 and dy_px==0 and offset_ms==0');checked=0;error=0.
    for p in (source/'sample_labels').glob('*.npz'):
        alias,policy,w=p.stem.split('_');window=int(w[1:])
        sub=d[(d.recording_alias==alias)&(d.policy==policy)&(d.window==window)]
        route=next(i for i,x in enumerate(obj[sub.stimulus.iloc[0]]) if x['name']=='Route')
        with np.load(p) as z:
            h=z['memberships'];v=z['visible'];non=np.arange(h.shape[1])!=route
            groups=[('Route',h[:,route],v[:,route]),('other_annotated_union',h[:,non].any(axis=1),v[:,non].any(axis=1))]
            for name,hit,seen in groups:
                row=primary[(primary.recording_alias==alias)&(primary.policy==policy)&(primary.window==window)&(primary.region==name)].iloc[0]
                dw=float(z['weights_us'][hit&z['supported']].sum()/1e6);ob=float(z['weights_us'][seen&z['supported']].sum()/1e6)
                error=max(error,abs(dw-row.dwell_seconds),abs(ob-row.observed_visible_seconds));checked+=1
    if error>1e-10:raise ValueError('Coarse union arithmetic failure')
    registry=pd.read_parquet(root/'runs/2026-11-16_ismini_rq1_phase5_v1/Strict/episode_registry.parquet')
    selected=set(d.media_interval_id)
    columns=['media_interval_id','person_alias','age_group','stimulus','phase','recording_alias','recording_id',
             'native_participant_id','start_us','stop_us','samples','parquet_path']
    registry=registry[columns].copy();registry['pilot_selected']=registry.media_interval_id.isin(selected)
    write_table(out/'all483_pilot_status',records(registry))
    write_table(out/'complete_C0011_walkthrough',records(registry[registry.person_alias=='C0011']))
    from ip8.visualization.phase4 import setup
    from matplotlib.patches import Rectangle
    for policy in ['Strict','Flexible']:
        folder=out/policy;folder.mkdir();plt,save=setup(folder)
        fig,axes=plt.subplots(2,2,figsize=(14,9))
        for i,person in enumerate(['C0011','C0064']):
            local=d[(d.person_alias==person)&(d.stimulus=='P1M')&(d.policy==policy)].iloc[0]
            for j,window in enumerate([1,2]):
                p=source/'sample_labels'/(local.recording_alias+'_'+policy+'_W'+str(window)+'.npz')
                with np.load(p) as z:
                    axes[i,j].step(z['movie_time_us']/1e6,z['state'],where='post',lw=.6)
                names=['Overlap','Unknown','Other']+[o['name'] for o in obj['P1M']]
                axes[i,j].set(yticks=range(-2,18),yticklabels=names,xlabel='Nominal source movie seconds',
                    title=f'{person} {local.age_group}, W{window}');axes[i,j].tick_params(axis='y',labelsize=7)
        fig.suptitle(policy+': actual source states at full native rate; unknown and overlapping samples retained')
        save(fig,'01_participant_state_walkthrough')
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,person in zip(axes,['C0011','C0064']):
            sub=d[(d.person_alias==person)&(d.stimulus=='P1M')&(d.policy==policy)]
            for j,window in enumerate([1,2]):
                x=sub[sub.window==window].set_index('aoi_name').reindex([o['name'] for o in obj['P1M']])
                ax.bar(np.arange(17)+(j-.5)*.35,x.dwell_seconds,.35,label='Window'+str(window))
            ax.set(xticks=range(17),xticklabels=[o['name'] for o in obj['P1M']],ylabel='Supported dwell seconds',title=person)
            ax.tick_params(axis='x',rotation=90,labelsize=7);ax.legend()
        fig.suptitle(policy+': original object IDs, no inferred landmark hierarchy');save(fig,'02_participant_dwell')
    plt,save=setup(out)
    s=d[d.policy=='Strict'];f=d[d.policy=='Flexible'];keys=['media_interval_id','window','aoi_name']
    merged=s.merge(f,on=keys,suffixes=('_strict','_flexible'),validate='one_to_one')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(merged.dwell_fraction_strict,merged.dwell_fraction_flexible,s=12,alpha=.5);axes[0].plot([0,1],[0,1],color='grey')
    axes[0].set(xlabel='Strict dwell fraction',ylabel='Flexible dwell fraction')
    delta=merged.dwell_fraction_flexible-merged.dwell_fraction_strict
    axes[1].hist(delta.dropna(),bins=20);axes[1].set(xlabel='Flexible minus Strict, matched object/windows',ylabel='Cases')
    fig.suptitle('Identical pilot membership; policy is not an episode deletion');save(fig,'01_policy_comparison')
    fig,ax=plt.subplots(figsize=(11,3))
    ax.broken_barh([(0,89.881548)],(1,0.5),facecolors='#3978a8',label='Actual movie duration')
    ax.broken_barh([(0,94.210342)],(0,0.5),facecolors='#c16c36',label='IS-R241 capture envelope')
    for start,stop in cfg['windows_seconds']:ax.axvspan(start,stop,color='green',alpha=.12)
    ax.axvspan(89.881548,94.210342,color='red',alpha=.15);ax.axvline(89.881548,color='black',ls='--')
    ax.set(yticks=[.25,1.25],yticklabels=['Captured interval','Source movie'],xlabel='Nominal elapsed movie seconds',xlim=(0,96),
        title='IS-R241 exception: pilot windows are separate from the uncertain terminal tail');ax.legend(fontsize=8)
    save(fig,'02_terminal_tail_exception')
    delta=delta.dropna()
    write_json(out/'verification.json',{'passed':True,'coarse_union_rows_independently_checked':checked,
        'coarse_maximum_seconds_error':error,'preserved_pilot_source_files':len(seals),
        'all_registry_rows':len(registry),'selected_pilot_episodes':int(registry.pilot_selected.sum()),
        'matched_policy_dwell_cases':len(delta),'median_absolute_policy_fraction_difference':float(abs(delta).median()),
        'maximum_absolute_policy_fraction_difference':float(abs(delta).max())})
    (out/'README.md').write_text('''# AOI pilot final source-linked illustrations

No new native extraction, models, detector or cohort change. All scientific/numerical source runs
remain sealed. Coarse-union arithmetic checked independently against the original membership masks.

- `Strict/figures/` and `Flexible/figures/`: identical two-person/two-window state timelines and dwell figures.
- `figures/01_policy_comparison`: identical-case processing comparison.
- `figures/02_terminal_tail_exception`: observed capture/movie durations and predeclared pilot windows.
- `all483_pilot_status.csv/parquet`: all source episodes, including unmeasured pilot cases.
- `complete_C0011_walkthrough.csv/parquet`: every original learning episode/key/path for one complete person;
  only its P1M interval was measured in this pilot, other source data remain unchanged.
- `verification.json`: independent arithmetic and source-seal checks.

All figures have PNG/SVG/PDF. C0011 is the first historical reference alias; C0064 is the frozen
Younger transfer-check person, not selected by a new metric or score. These are technical illustrations,
not an age comparison. Full-frame physical synchronization/calibration is not independently certified.
See docs/analysis/ismini_aoi_pilot.md for the consolidated findings, decision and all source run links.
''',encoding='utf-8')
    for relative,h in seals.items():
        if sha256(root/relative)!=h:raise ValueError('Source run changed during final review')
    return {'passed':True,'source_files_preserved':len(seals),'coarse_union_checks':checked,'all483_retained':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path.cwd().resolve();out=new_run(root,'ismini','aoi-pilot-completion',args.output)
    try:result=run(root,out);finish_run(out,result)
    except Exception as exc:finish_run(out,{'error':str(exc)},'failed');raise
    print(result)


if __name__=='__main__':main()
