"""Independent arithmetic, reference-domain and sensitivity review of the AOI pilot."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from ip8.io.tables import load_json,write_json
from ip8.io.studio_aoi import read_studio_aois
from ip8.features.aoi import memberships
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records,table
from ip8.provenance.store import new_run,finish_run,sha256


def scalar_inside(vertices,x,y):
    if not np.isfinite([x,y]).all():return False
    inside=False
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        dx,dy=b-a
        if abs((x-a[0])*dy-(y-a[1])*dx)<=1e-7*max(1,np.hypot(dx,dy)) and min(a[0],b[0])-1e-7<=x<=max(a[0],b[0])+1e-7 and min(a[1],b[1])-1e-7<=y<=max(a[1],b[1])+1e-7:return True
        if (a[1]>y)!=(b[1]>y) and x<a[0]+(y-a[1])*dx/dy:inside=not inside
    return inside


def run(root,source,out):
    manifest=load_json(source/'run.json')
    if manifest['status']!='complete':raise ValueError('Pilot not sealed complete')
    for f,h in manifest['outputs'].items():
        if sha256(source/f)!=h:raise ValueError('Pilot source seal failed')
    cfg=load_json(source/'protocol_before_measurement.json')
    shapes={s:read_studio_aois(root/p) for s,p in cfg['definitions'].items()}
    dwell=pd.read_parquet(source/'dwell.parquet');trans=pd.read_parquet(source/'transitions.parquet')
    checked=0;maximum=0.;transition_checks=0
    for p in (source/'sample_labels').glob('*.npz'):
        alias,policy,window=p.stem.split('_');window=int(window[1:])
        with np.load(p) as z:
            rows=dwell[(dwell.recording_alias==alias)&(dwell.policy==policy)&(dwell.window==window)]
            ids=[o['name'] for o in shapes[rows.stimulus.iloc[0]]]
            for j,name in enumerate(ids):
                row=rows[rows.aoi_name==name].iloc[0]
                numerator=float(z['weights_us'][z['supported']&z['memberships'][:,j]].sum()/1e6)
                denom=float(z['weights_us'][z['supported']&z['visible'][:,j]].sum()/1e6)
                maximum=max(maximum,abs(numerator-row.dwell_seconds),abs(denom-row.observed_visible_seconds))
                if numerator>denom+1e-9:raise ValueError('Dwell exceeds visible observed time')
                if denom and abs(numerator/denom-row.dwell_fraction)>1e-12:raise ValueError('Dwell fraction mismatch')
                checked+=1
            # Independent observed-run accounting, with no shared transition function.
            t=z['t'];state=z['state'];w=z['weights_us']
            cut=np.flatnonzero(np.r_[True,(np.diff(state)!=0)|(np.diff(t)>5000)])
            stop=np.r_[cut[1:],len(t)]
            for residence in cfg['residence_ms']:
                total=0;objects=0
                for i in range(len(cut)-1):
                    a,b=cut[i],cut[i+1]
                    if state[a]<0 or state[b]<0 or t[b]-t[stop[i]-1]>5000:continue
                    if w[a:stop[i]].sum()<residence*1000 or w[b:stop[i+1]].sum()<residence*1000:continue
                    total+=1;objects+=int(state[a]>0 and state[b]>0)
                r=trans[(trans.recording_alias==alias)&(trans.policy==policy)&(trans.window==window)&
                    (trans.residence_ms==residence)&(trans.dx_px==0)&(trans.dy_px==0)&(trans.offset_ms==0)].iloc[0]
                if r.including_other_count!=total or r.observed_object_to_object_count!=objects:raise ValueError('Independent transition-count mismatch')
                transition_checks+=1
    if maximum>1e-10:raise ValueError('Independent dwell accounting failed')
    ref=root/cfg['reference'];meta=load_json(ref/'reference_manifest.json')['segments']
    links=pd.read_parquet(root/cfg['imagery']/'all_movie_interval_linkage.parquet')
    end=89881548;domain=[];scalar_checks=0
    from ip8.features.aoi import polygon_at
    for m in meta:
        if m['part']!='Part1':continue
        with np.load(ref/m['file']) as z:original={k:z[k].copy() for k in z.files}
        with np.load(source/'references'/(m['recording_alias']+'.npz')) as z:target=z['AOI_reference'].copy()
        link=links[(links.RecordingId==m['recording_id'])&(links.stimulus=='P1M.avi')].iloc[0]
        times=original['recording_time_us']-int(link.start_us)+int(link.movie_start_us)
        xy=np.column_stack([original['FixationPointX (MCSpx)'],original['FixationPointY (MCSpx)']])
        hit,vis,active=memberships(shapes['P1M'],times,xy,(320,180,1600,900),end)
        hold_hit,_,hold_active=memberships(shapes['P1M'],np.minimum(times,end-1),xy,(320,180,1600,900),end)
        for scope,select in [('full_export',np.ones(len(times),bool)),('known_movie_domain',(times>=0)&(times<end)),
            ('pilot_windows',((times>=10000000)&(times<30000000))|((times>=45000000)&(times<65000000))),
            ('after_movie_tail',times>=end)]:
            for treatment,h,on in [('original_end_clamp',hit,active),('terminal_frame_hold_diagnostic',hold_hit,hold_active)]:
                if treatment=='terminal_frame_hold_diagnostic' and scope!='after_movie_tail':continue
                for j,obj in enumerate(shapes['P1M']):
                    known=(target[:,j]!=-9)&select
                    compare=known & (target[:,j]>=0)&on[:,j] & (np.isfinite(xy).all(axis=1)|(original['type']!=1))
                    a=target[:,j]==1;b=h[:,j]&(original['type']==1)
                    tp=int((compare&a&b).sum());fp=int((compare&~a&b).sum());fn=int((compare&a&~b).sum());tn=int((compare&~a&~b).sum())
                    ag=float(np.mean((target[known,j]>=0)==on[known,j])) if known.any() else None
                    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
                    spec=tn/(tn+fp) if tn+fp else None
                    domain.append({'recording_alias':m['recording_alias'],'scope':scope,'treatment':treatment,
                        'aoi_name':obj['name'],'rows':int(known.sum()),'activation_agreement':ag,'F1':f1,
                        'TP':tp,'FP':fp,'FN':fn,'TN':tn,
                        'screen_pass':bool(ag is not None and ag>=.99 and (f1 is None or f1>=.95) and (spec is None or spec>=.95))})
        # Deterministic, spread-out scalar comparison independent of vectorized ray algebra.
        idx=np.linspace(0,len(times)-1,25).astype(int)
        for j,obj in enumerate(shapes['P1M']):
            poly,on=polygon_at(obj,times[idx])
            for k,i in enumerate(idx):
                expected=on[k] and 0<=times[i]<end and scalar_inside(poly[k],*xy[i])
                if expected!=hit[i,j]:raise ValueError('Independent scalar polygon mismatch')
                scalar_checks+=1
    write_table(out/'reference_domain_diagnostics',records(pd.DataFrame(domain)))
    base=trans.query('residence_ms==100 and offset_ms==0 and dx_px==0 and dy_px==0')
    keys=['policy','recording_alias','window'];parts=[]
    for name,subset in [('fixed100ms_spatiotemporal',trans[trans.residence_ms==100]),
        ('residence60to150_nominal',trans[(trans.residence_ms>0)&(trans.offset_ms==0)&(trans.dx_px==0)&(trans.dy_px==0)])]:
        merged=subset.merge(base[keys+['observed_object_to_object_count']],on=keys,suffixes=('_variant','_base'))
        merged['absolute_change']=abs(merged.observed_object_to_object_count_variant-merged.observed_object_to_object_count_base)
        merged['relative_change']=np.where(merged.observed_object_to_object_count_base>0,merged.absolute_change/merged.observed_object_to_object_count_base,np.nan)
        summary=merged.groupby(keys).agg(maximum_absolute_count_change=('absolute_change','max'),
            maximum_relative_count_change=('relative_change','max')).reset_index();summary['comparison']=name;parts.append(summary)
    stability=pd.concat(parts);write_table(out/'transition_stratified_stability',records(stability))
    source_summary=load_json(source/'summary.json');d=pd.DataFrame(domain)
    grouped=d[d.treatment=='original_end_clamp'].groupby('scope').agg(object_cases=('aoi_name','size'),screens_passed=('screen_pass','sum')).reset_index()
    write_table(out/'domain_gate_summary',records(grouped))
    fraction_summary=[]
    st=pd.read_parquet(source/'dwell_stability.parquet')
    for policy in ['Strict','Flexible']:
        x=dwell[dwell.policy==policy];s=st[st.policy==policy]
        fraction_summary.append({'policy':policy,'all_window_object_rows':len(x),'observed_fractions':int(x.dwell_fraction.notna().sum()),
            'unobserved_or_not_visible':int(x.dwell_fraction.isna().sum()),'sensitivity_005_flags':int(s.above_operational_005_flag.sum()),
            'median_maximum_absolute_change':float(s.maximum_absolute_change.median()),
            'coverage_above1_quadrature_cases':int((x.local_observed_coverage>1).sum()),
            'maximum_quadrature_coverage':float(x.local_observed_coverage.max())})
    write_table(out/'dwell_summary',fraction_summary)
    for png in source.rglob('*.png'):
        with Image.open(png) as im:im.verify()
    for f,h in manifest['outputs'].items():
        if sha256(source/f)!=h:raise ValueError('Pilot changed during review')
    results={'passed':True,'independent_dwell_rows':checked,'max_dwell_seconds_error':maximum,
        'independent_transition_count_checks':transition_checks,'independent_scalar_polygon_checks':scalar_checks,
        'reference_domains':records(grouped),'dwell_summary':fraction_summary,'source_sealed_files_unchanged':len(manifest['outputs']),
        'no_new_model_or_full_cohort_measurements':True}
    write_json(out/'verification.json',results)
    (out/'README.md').write_text(f'''# Independent AOI pilot review and qualifications

Source analysis: [{source.name}](../{source.name}/README.md). No scientific results overwritten.
No new model, full-cohort metric release or admitted A/R annotation.

Independent accounting verifies {checked} dwell rows, {transition_checks} nominal state-count
comparisons and {scalar_checks} scalar polygon memberships. Maximum dwell arithmetic error {maximum:.3g}s.
All source output hashes and PNG integrity checks pass.

## Full-export versus known-frame domain

{table(grouped)}

The primary full-export gate retains its failure. This diagnostic stratifies the known source-movie
interval, the predeclared pilot windows and the tail after movie end; it does not optimize offsets
or rescale a recording. IS-R241 has an envelope about 4.3s longer than the AVI. A separate explicit
terminal-frame hold probe is reported only for the tail, as a replication hypothesis, not proof of
the actual playback mechanism or a replacement for the primary clock rule. Preserve tail rows and
their uncertainty before any whole-episode release. See `reference_domain_diagnostics.csv/parquet`.

## Dwell uncertainty

{table(pd.DataFrame(fraction_summary))}

Only observed object/windows have defined fractions; absent/invisible/unknown is not zero. Some
local coverage values slightly exceed one because source left-sample weighting and 10ms independent
visibility quadrature discretize entry/exit differently, especially for briefly visible objects.
Do not clip silently or interpret them as >100% observation. Exact interval/visibility integration
or an explicit numerical error budget is needed before a final coverage gate in Phase4.

## Transition robustness separated from unsmoothed jitter

`transition_stratified_stability.csv/parquet` separates fixed100ms spatial/time perturbations
from 60/100/150ms residence sensitivity. The original broad summary also includes the raw0ms
diagnostic; its large changes must not alone be interpreted as instability of the chosen100ms metric.
Report absolute changes with relative changes because a 20s window may contain only a few transitions.
Camera-driven label changes remain possible. No claim about neural strategies or saccades is made.

## Rendering transfer

The sky-mask method found no training anchors meeting its frozen .90 IoU/ambiguity criteria,
so no temporal/spatial transform was estimated. Fallback identity panels are candidate diagnostics,
not fitted transforms. This can reflect segmentation/material changes as well as true pose mismatch;
it does not prove that transfer is impossible. Contact sheets show plausible homologous content but
also boundary offsets. Geometry-specific scene correspondences at native frame precision would be
needed to validate direct, temporal or spatial transfer. No ROI or keyframe was modified.
''',encoding='utf-8')
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path.cwd().resolve();source=root/args.source
    out=new_run(root,'ismini','aoi-pilot-independent-review',args.output)
    try:result=run(root,source,out);finish_run(out,result)
    except Exception as exc:finish_run(out,{'error':str(exc)},'failed');raise
    print(result)


if __name__=='__main__':main()
