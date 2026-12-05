"""Bounded AOI phases 1-3, with separate reference and native-sample measurements."""
from pathlib import Path
from collections import Counter
import csv
import sys
import importlib.metadata
import numpy as np
import pandas as pd
from ip8.io.tables import load_json,write_json,export_rows,integer,sqlite_readonly
from ip8.io.studio_aoi import read_studio_aois
from ip8.provenance.store import fingerprint,sha256
from ip8.surveys.sources import file_guard,verify_guard
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records
from ip8.features.aoi import memberships,states,state_transitions,polygon_at
from ip8.features.spatial import fuse,support_weights
from ip8.features.episodes import learning_arrays
from ip8.studies import Study


def write(path,rows):
    if isinstance(rows,pd.DataFrame):rows=records(rows)
    if rows:write_table(path,rows)


def extract_reference(root,out,cfg,track):
    ref=root/cfg['reference'];track(ref/'reference_manifest.json')
    meta=[m for m in load_json(ref/'reference_manifest.json')['segments'] if m['part']=='Part1']
    data={};identities={}
    dbpath=root/'Ismini/data/ismini_original_data/database.db3';track(dbpath)
    with sqlite_readonly(dbpath) as db:
        for m in meta:
            p=ref/m['file'];track(p)
            with np.load(p) as z:data[m['recording_id']]={'meta':m,**{k:z[k].copy() for k in z.files}}
            row=db.execute('SELECT p.Tag,r.Name,t.Name AS TestName FROM Recording r JOIN Participant p USING(ParticipantId) JOIN Test t USING(TestId) WHERE RecordingId=?',(m['recording_id'],)).fetchone()
            identities[tuple(row)]=m['recording_id']
    path=root/'Ismini/data/IsminiLokkaExperiment1_03-Part1-DE_P1M.avi.xlsx';track(path)
    counts=Counter();columns=None;total=0
    for row in export_rows(path):
        total+=1
        if columns is None:
            columns=[k for k in row if k.startswith('AOI[') and k.endswith(']Hit')]
            for d in data.values():d['aoi_reference']=np.full((len(d['clock']),len(columns)),-9,np.int8)
        if not row['GazePointIndex'] or not row['EyeTrackerTimestamp']:continue
        rid=identities[tuple(row[k] for k in ['ParticipantName','RecordingName','StudioTestName'])]
        d=data[rid];i=counts[rid]
        if i>=len(d['clock']) or integer(row['EyeTrackerTimestamp'])!=d['clock'][i]:raise ValueError('Reference clock mismatch')
        d['aoi_reference'][i]=[int(row[c]) if row[c] else -9 for c in columns];counts[rid]+=1
    if any(counts[rid]!=len(d['clock']) for rid,d in data.items()):raise ValueError('Incomplete source coverage')
    (out/'references').mkdir()
    for rid,d in data.items():
        np.savez_compressed(out/'references'/(d['meta']['recording_alias']+'.npz'),clock=d['clock'],
            recording_time_us=d['recording_time_us'],AOI_reference=d['aoi_reference'],names=np.array([c[4:-4] for c in columns]))
    write_json(out/'references'/'source_summary.json',{'rows':total,'exact_matched_gaze_rows':sum(counts.values()),
        'recordings':len(data),'people':len({d['meta']['candidate_person'] for d in data.values()}),'column_names':columns})
    return data


def reference_validation(out,data,objects,links,probe,cfg):
    metrics=[];diagnostics=[]
    for rid,d in data.items():
        link=links[(links.RecordingId==rid)&(links.stimulus=='P1M.avi')].iloc[0]
        time=d['recording_time_us']-int(link.start_us)+int(link.movie_start_us)
        xy=np.column_stack([d['FixationPointX (MCSpx)'],d['FixationPointY (MCSpx)']])
        finite=np.isfinite(xy).all(axis=1);fix=d['type']==1
        for offset in cfg['temporal_offsets_ms']:
            hit,seen,active=memberships(objects,time+offset*1000,xy,(320,180,1600,900),probe*1e6)
            predicted=hit & fix[:,None]
            for j,o in enumerate(objects):
                source=d['aoi_reference'][:,j];known=source!=-9
                active_source=source>=0;compare=known & active_source & active[:,j] & (finite | ~fix)
                a=source==1;b=predicted[:,j]
                tp=int((compare&a&b).sum());fp=int((compare&~a&b).sum());fn=int((compare&a&~b).sum());tn=int((compare&~a&~b).sum())
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
                spec=tn/(tn+fp) if tn+fp else None
                agree=float(np.mean(active_source[known]==active[known,j]))
                metrics.append({'recording_alias':d['meta']['recording_alias'],'person_alias':d['meta']['candidate_person'],
                    'recording_id':rid,'aoi_name':o['name'],'offset_ms':offset,'source_rows':len(time),
                    'activation_agreement':agree,'compared_active_rows':int(compare.sum()),
                    'source_positive_rows':int(a.sum()),'TP':tp,'FP':fp,'FN':fn,'TN':tn,'positive_F1':f1,'specificity':spec,
                    'positive_without_finite_fixation_point':int((a&~finite).sum()),
                    'primary_fixed_time_map':offset==0,
                    'screen_pass':bool(agree>=cfg['reference_activation_target'] and
                        (f1 is None or f1>=cfg['reference_positive_F1_target']) and (spec is None or spec>=cfg['reference_specificity_target']))})
            if offset==0:
                diagnostics += [{'recording_alias':d['meta']['recording_alias'],'time_seconds':float(time[i]/1e6),
                    'source_positive_AOIs':int((d['aoi_reference'][i]==1).sum()),'predicted_positive_AOIs':int(predicted[i].sum())}
                    for i in np.flatnonzero(np.any((d['aoi_reference']==1)!=predicted,axis=1))[::max(1,len(time)//100)][:20]]
        print('Reference checked '+d['meta']['recording_alias'],flush=True)
        write(out/'reference_agreement',metrics)
    write(out/'reference_mismatch_examples',diagnostics)
    return metrics


def measure_case(context,t,xy,supported,weights,movie_time,objects,rect,end,cfg,folder):
    """All source rows kept. Windows are a technical pilot, not a selected analytical cohort."""
    metrics=[];sensitivity=[];transition_rows=[];events=[];labels=[]
    for window,(start,stop) in enumerate(cfg['windows_seconds'],1):
        selected=(movie_time>=start*1e6)&(movie_time<stop*1e6)
        tt=t[selected];mt=movie_time[selected];point=xy[selected];ok=supported[selected]
        ww=np.minimum(weights[selected],stop*1e6-mt)
        if not len(tt):raise ValueError('Pilot window not captured')
        base_hit,seen,active=memberships(objects,mt,point,rect,end)
        measured=base_hit & ok[:,None]
        quadrature=np.arange(start*1e6,stop*1e6,10000,dtype=float)+5000
        full_visible=[]
        from ip8.features.aoi import visible
        for obj in objects:
            polygon,on=polygon_at(obj,quadrature)
            full_visible.append(float((on & visible(polygon,rect) & (quadrature<end)).sum()*.01))
        for j,o in enumerate(objects):
            visible_seconds=float(ww[seen[:,j]].sum()/1e6)
            observed=float(ww[seen[:,j]&ok].sum()/1e6)
            dwell=float(ww[measured[:,j]].sum()/1e6)
            metrics.append({**context,'window':window,'start_movie_s':start,'stop_movie_s':stop,
                'aoi_name':o['name'],'source_rows':len(tt),'dwell_seconds':dwell,
                'observed_visible_seconds':observed,'sampled_visible_seconds':visible_seconds,
                'full_visible_seconds_10ms_quadrature':full_visible[j],
                'dwell_fraction':dwell/observed if observed>0 else None,
                'local_observed_coverage':observed/full_visible[j] if full_visible[j]>0 else None,
                'status':'observed' if observed>0 else 'not_visible_or_unobserved',
                'overlap_positive_rows':int(((measured.sum(axis=1)>1)&measured[:,j]).sum())})
        for dx,dy in cfg['spatial_offsets_px']:
            for offset in ([0] if dx or dy else cfg['temporal_offsets_ms']):
                if not dx and not dy and offset==0:hit=base_hit;vis=seen
                else:hit,vis,_=memberships(objects,mt+offset*1000,point+np.array([dx,dy]),rect,end)
                for j,o in enumerate(objects):
                    obs=float(ww[vis[:,j]&ok].sum());dw=float(ww[hit[:,j]&ok].sum())
                    sensitivity.append({**context,'window':window,'aoi_name':o['name'],'dx_px':dx,'dy_px':dy,
                        'offset_ms':offset,'dwell_fraction':dw/obs if obs>0 else None})
                state=states(hit,ok)
                for minimum in cfg['residence_ms']:
                    ev,runs=state_transitions(tt,state,ww,minimum)
                    n=sum(e['direct_object_to_object'] for e in ev)
                    exposed=float(ww[ok & (state>=0)].sum()/1e6)
                    transition_rows.append({**context,'window':window,'dx_px':dx,'dy_px':dy,'offset_ms':offset,
                        'residence_ms':minimum,'observed_object_to_object_count':n,'including_other_count':len(ev),
                        'observed_exclusive_seconds':exposed,'object_transitions_per_observed_minute':n/exposed*60 if exposed else None,
                        'unknown_rows':int((state==-1).sum()),'overlap_rows':int((state==-2).sum())})
                    if not dx and not dy and offset==0 and minimum==cfg['primary_residence_ms']:
                        events += [{**context,'window':window,**e} for e in ev]
        labels.append({'window':window,'t':tt,'movie_time_us':mt,'xy':point,'supported':ok,
                       'weights_us':ww,'memberships':base_hit,'visible':seen,'active':active,
                       'state':states(base_hit,ok)})
    name=context['recording_alias']+'_'+context['policy']
    for l in labels:
        np.savez_compressed(folder/(name+'_W'+str(l.pop('window'))+'.npz'),**l)
    return metrics,sensitivity,transition_rows,events


def run(root,out,cfgpath):
    root,out=Path(root),Path(out);cfg=load_json(cfgpath);guard=file_guard(root);inputs={}
    def track(p):
        p=Path(p);inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    track(cfgpath);write_json(out/'protocol_before_measurement.json',cfg)
    write_json(out/'preservation_before.json',guard)
    # No previous run is edited; consumed outputs are independently hashed.
    imagery=root/cfg['imagery'];track(imagery/'all_movie_interval_linkage.parquet');track(imagery/'movie_probes.parquet')
    links=pd.read_parquet(imagery/'all_movie_interval_linkage.parquet');probes=pd.read_parquet(imagery/'movie_probes.parquet')
    definitions={}
    for s,path in cfg['definitions'].items():track(root/path);definitions[s]=read_studio_aois(root/path)
    data=extract_reference(root,out,cfg,track)
    duration={s:float(probes[probes.file==links[links.stimulus==s+'.avi'].FileName.iloc[0]].source_duration_s.iloc[0]) for s in definitions}
    agreement=reference_validation(out,data,definitions['P1M'],links,duration['P1M'],cfg)
    study=Study(root,'ismini');registries={}
    for v in cfg['policies']:
        p=root/'runs/2026-11-16_ismini_rq1_phase5_v1'/v/'episode_registry.parquet';track(p);registries[v]=pd.read_parquet(p).set_index('media_interval_id')
    ridset=set(data)
    registry=registries['Strict'].reset_index()
    selected=registry[((registry.recording_id.isin(ridset))&(registry.stimulus=='P1M')) |
                      (registry.person_alias.isin(cfg['extra_people']) & registry.stimulus.isin(['P1M','P2M']))]
    if len(selected)!=11:raise ValueError('Expected seven reference plus four transfer-check episodes')
    write(out/'pilot_episode_registry',selected)
    (out/'sample_labels').mkdir()
    metric_rows=[];sensitive=[];transitions=[];event_rows=[]
    for episode,record,native in learning_arrays(study,records(selected),track):
        s=episode['stimulus'];link=links[links.media_interval_id==episode['media_interval_id']].iloc[0]
        t=native['recording_time_us'];weights,_=support_weights(t,episode['start_us'],episode['stop_us'])
        mt=t-int(link.start_us)+int(link.movie_start_us)
        g=record.geometry;rect=(-float(link.media_x_px),-float(link.media_y_px),
            -float(link.media_x_px)+g['display_width_px'],-float(link.media_y_px)+g['display_height_px'])
        for policy,code in cfg['policies'].items():
            xy,valid,on,_,_=fuse(native,g,max_validity=code)
            point=xy*np.array([g['display_width_px'],g['display_height_px']])-np.array([link.media_x_px,link.media_y_px])
            context={'policy':policy,'recording_alias':record.alias,'recording_id':record.recording_id,
                'person_alias':episode['person_alias'],'age_group':episode['age_group'],'stimulus':s,
                'media_interval_id':episode['media_interval_id'],
                'original_episode_eligible':bool(registries[policy].loc[episode['media_interval_id'],'eligible'])}
            a,b,c,d=measure_case(context,t,point,on,weights,mt,definitions[s],rect,duration[s]*1e6,cfg,out/'sample_labels')
            metric_rows+=a;sensitive+=b;transitions+=c;event_rows+=d
        print('Native pilot '+record.alias+' '+s,flush=True)
        write(out/'dwell',pd.DataFrame(metric_rows));write(out/'dwell_sensitivity',pd.DataFrame(sensitive))
        write(out/'transitions',pd.DataFrame(transitions));write(out/'transition_events',pd.DataFrame(event_rows))
    from ip8.analysis.aoi_transfer import run_transfer
    transfer=run_transfer(root,out,cfg,links,probes,definitions,track)
    from ip8.analysis.aoi_pilot_report import generate
    summary=generate(out,cfg,agreement,metric_rows,sensitive,transitions,transfer)
    preserved=verify_guard(root,guard)
    if not preserved['passed']:raise ValueError('Protected source changed')
    if not all(fingerprint(root/p)==old for p,old in inputs.items()):raise ValueError('Consumed input changed')
    write_json(out/'inputs.json',inputs);write_json(out/'preservation.json',preserved)
    write_json(out/'environment.json',{'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','pyarrow','matplotlib']}})
    write_json(out/'summary.json',summary);return summary
