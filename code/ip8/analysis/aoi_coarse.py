"""Documented measurement refinement: source Route versus union of other annotations."""
from pathlib import Path
import numpy as np
import pandas as pd
from ip8.io.tables import load_json,write_json
from ip8.io.studio_aoi import read_studio_aois
from ip8.features.aoi import memberships,states,state_transitions
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records,table
from ip8.provenance.store import sha256


def run(root,source,out):
    cfg=load_json(source/'protocol_before_measurement.json');manifest=load_json(source/'run.json')
    # Explicitly post-pilot, before computing this coarsening; no age/score associations examined.
    protocol={'date':cfg['date'],'source_pilot':str(source.relative_to(root)),
        'timing':'Measurement refinement after original17-state pilot; not retrospectively preregistered',
        'reason':'Source Route is explicit and visually corroborated; all other original IDs form an annotation union without inventing landmark relevance or B/T meanings.',
        'states':['valid_other','Route','other_annotated_union','unknown','overlap'],
        'overlap_policy':'Route plus any non-Route is ambiguous; not assigned by priority',
        'no_new_metric_family':True,'no_inferential_models':True,'perturbations':cfg['spatial_offsets_px'],
        'time_offsets_ms':cfg['temporal_offsets_ms'],'residence_ms':cfg['residence_ms'],
        'all_variants_retained':True,'paired_visibility':'Rate denominator and counted transitions require both classes geometrically visible; camera motion still not a saccade claim'}
    write_json(out/'protocol_before_coarse_measurement.json',protocol)
    definitions={s:read_studio_aois(root/p) for s,p in cfg['definitions'].items()}
    # The original table has native recording_id; alias belongs to per-window tables.
    original=pd.read_parquet(source/'dwell.parquet');dwell=[];trans=[]
    duration={'P1M':89881548,'P2M':89089089}
    for p in sorted((source/'sample_labels').glob('*.npz')):
        alias,policy,win=p.stem.split('_');window=int(win[1:])
        context=original[(original.recording_alias==alias)&(original.policy==policy)&(original.window==window)].iloc[0]
        stimulus=context.stimulus;objects=definitions[stimulus];route=next(i for i,o in enumerate(objects) if o['name']=='Route')
        with np.load(p) as z:
            t=z['t'];mt=z['movie_time_us'];xy=z['xy'];ok=z['supported'];w=z['weights_us']
            def collapse(hit,vis):
                non=np.arange(hit.shape[1])!=route
                return np.column_stack([hit[:,route],hit[:,non].any(axis=1)]),np.column_stack([vis[:,route],vis[:,non].any(axis=1)])
            for dx,dy in cfg['spatial_offsets_px']:
                for offset in ([0] if dx or dy else cfg['temporal_offsets_ms']):
                    if dx==dy==offset==0:hit,vis=z['memberships'],z['visible']
                    else:hit,vis,_=memberships(objects,mt+offset*1000,xy+np.array([dx,dy]),(320,180,1600,900),duration[stimulus])
                    h,v=collapse(hit,vis)
                    for j,name in enumerate(['Route','other_annotated_union']):
                        obs=float(w[ok&v[:,j]].sum()/1e6);value=float(w[ok&h[:,j]].sum()/1e6)
                        dwell.append({'policy':policy,'recording_alias':alias,'stimulus':stimulus,'window':window,
                            'region':name,'dx_px':dx,'dy_px':dy,'offset_ms':offset,'observed_visible_seconds':obs,
                            'dwell_seconds':value,'fraction':value/obs if obs else None})
                    state=states(h,ok);pair=v.all(axis=1)
                    for residence in cfg['residence_ms']:
                        events,_=state_transitions(t,state,w,residence)
                        good=[]
                        for e in events:
                            i=int(np.searchsorted(t,e['time_us']))
                            if e['direct_object_to_object'] and pair[i] and pair[max(0,i-1)]:good.append(e)
                        exposure=float(w[ok&pair&(state>=0)].sum()/1e6)
                        trans.append({'policy':policy,'recording_alias':alias,'stimulus':stimulus,'window':window,
                            'dx_px':dx,'dy_px':dy,'offset_ms':offset,'residence_ms':residence,
                            'route_other_direct_transitions':len(good),'paired_observed_exclusive_seconds':exposure,
                            'rate_per_observed_minute':len(good)/exposure*60 if exposure else None})
        print('Coarse states '+alias+' '+policy+' '+win,flush=True)
    d=pd.DataFrame(dwell);tr=pd.DataFrame(trans)
    write_table(out/'coarse_dwell',records(d));write_table(out/'coarse_transitions',records(tr))
    keys=['policy','recording_alias','window','region'];baseline=d[(d.dx_px==0)&(d.dy_px==0)&(d.offset_ms==0)]
    z=d.merge(baseline[keys+['fraction']],on=keys,suffixes=('_variant','_base'))
    z['absolute_change']=abs(z.fraction_variant-z.fraction_base)
    ds=z.groupby(keys).absolute_change.max().reset_index();write_table(out/'coarse_dwell_stability',records(ds))
    tk=['policy','recording_alias','window'];base=tr[(tr.dx_px==0)&(tr.dy_px==0)&(tr.offset_ms==0)&(tr.residence_ms==100)]
    z=tr[tr.residence_ms==100].merge(base[tk+['route_other_direct_transitions']],on=tk,suffixes=('_variant','_base'))
    z['absolute_change']=abs(z.route_other_direct_transitions_variant-z.route_other_direct_transitions_base)
    z['relative_change']=np.where(z.route_other_direct_transitions_base>0,z.absolute_change/z.route_other_direct_transitions_base,np.nan)
    ts=z.groupby(tk).agg(maximum_absolute_count_change=('absolute_change','max'),maximum_relative_count_change=('relative_change','max')).reset_index()
    write_table(out/'coarse_transition_stability',records(ts))
    summary={}
    for policy in cfg['policies']:
        x=ds[ds.policy==policy];s=ts[ts.policy==policy];b=base[base.policy==policy]
        summary[policy]={'observed_coarse_fractions':int(x.absolute_change.notna().sum()),
            'dwell_005_flags':int((x.absolute_change>.05).sum()),'median_max_dwell_change':float(x.absolute_change.median()),
            'median_100ms_count':float(b.route_other_direct_transitions.median()),
            'transition_nonzero_baseline_windows':int(s.maximum_relative_count_change.notna().sum()),
            'transition_020_flags':int((s.maximum_relative_count_change>.2).sum()),
            'median_maximum_absolute_count_change':float(s.maximum_absolute_count_change.median())}
    from ip8.visualization.phase4 import setup
    plt,save=setup(out)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for policy,marker in [('Strict','o'),('Flexible','x')]:
        x=ds[(ds.policy==policy)&ds.absolute_change.notna()];axes[0].plot(range(len(x)),x.absolute_change,marker,label=policy,alpha=.6)
        x=ts[ts.policy==policy];axes[1].plot(range(len(x)),x.maximum_absolute_count_change,marker,label=policy,alpha=.6)
    axes[0].set(xlabel='Coarse object/window index',ylabel='Maximum absolute dwell fraction change')
    axes[1].set(xlabel='Recording/window index',ylabel='Maximum count change at fixed100ms');axes[0].legend();axes[1].legend()
    fig.suptitle('Source-based coarsening: all variants retained, no model selection');save(fig,'01_coarse_stability')
    for f,h in manifest['outputs'].items():
        if sha256(source/f)!=h:raise ValueError('Frozen pilot changed')
    write_json(out/'summary.json',summary)
    (out/'README.md').write_text(f'''# Source-based coarse-state pilot refinement

This is explicitly a post-pilot measurement refinement prompted by17-object boundary sensitivity,
not a new metric family or a search for age/performance significance. Both original and coarsened
results are retained. Protocol was saved before this computation. No full-cohort extraction/models.

Route is the supplied, visually corroborated roadway polygon. The other class is the UNION of all
other annotations, not a sum, not all buildings in the scene and not verified relevant landmarks.
Overlap remains ambiguous; unknown/gaps/short visits are not bridged. Both classes must be visible
for counted transitions and rate exposure. Moving boundaries can still create state changes.

{table(pd.DataFrame([{'policy':k,**v} for k,v in summary.items()]))}

All9 spatial/temporal probes and0/60/100/150ms residence choices are retained in paired CSV/Parquet.
[Stability figure](figures/01_coarse_stability.png), also SVG/PDF. Broad-region dwell may be useful
even if exact object transitions remain unstable. Better numerical stability would not itself validate
semantic learning relevance or causal interpretation. See the consolidated scientific project report.
''',encoding='utf-8')
    return summary
