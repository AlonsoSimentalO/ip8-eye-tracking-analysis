"""Recalculate Gates 1 and 2 on raw inputs without quality-based selection."""
from pathlib import Path
import collections
import importlib.metadata
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pyarrow.parquet as pq
from ip8.studies import Study
from ip8.io.tables import load_json,write_json
from ip8.provenance.store import fingerprint,sha256
from ip8.surveys.sources import file_guard,verify_guard
from ip8.analysis.preparation import write_table
from ip8.features.events import classify,angle
from ip8.features.raw_diagnostics import raw_projection,raw_rms
from ip8.features.spatial import support_weights
from ip8.features.episodes import learning_arrays
from ip8.validation.event_metrics import reference_events,compare
from ip8.decoders.tgd import NATIVE


def diagnostic_counts(data,mask,xy):
    vl=data['validity_left'];vr=data['validity_right']
    return {'source_samples':len(mask),'numerically_computable_samples':int(mask.sum()),
            'uncomputable_samples_retained':int((~mask).sum()),
            'rows_either_eye_code2_4':int(((vl>1)|(vr>1)).sum()),
            'rows_neither_eye_code01':int(((vl>1)&(vr>1)).sum()),
            'rows_both_eyes_code4':int(((vl==4)&(vr==4)).sum()),
            'off_display_raw_rows_retained':int((mask&((xy<0).any(axis=1)|(xy>1).any(axis=1))).sum())}


def temporal_pilot(data,xy,episode,context):
    t=data['recording_time_us'];inside=(t>=episode['start_us'])&(t<episode['stop_us'])
    t=t[inside];xy=xy[inside];w,_=support_weights(t,episode['start_us'],episode['stop_us'],gap_limit=float('inf'))
    bad=((data['validity_left']>1)|(data['validity_right']>1))[inside]
    results=[]
    for n in [10,20]:
        edges=np.linspace(episode['start_us'],episode['stop_us'],n+1)
        for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
            weights=np.maximum(0,np.minimum(t+w,b)-np.maximum(t,a))
            value=raw_rms(xy,weights)
            results.append({**context,'bins':n,'bin':i+1,'rms_raw_unbounded':value,
                            'duration_seconds':(b-a)/1e6,'contains_raw_eye_code2_4':bool(np.any(bad&(weights>0))),
                            'status':'raw_numerical_candidate_not_quality_certified' if value is not None else 'undefined_no_finite_coordinates'})
    return results


def run(root,out,cfgpath):
    root=Path(root);out=Path(out);cfg=load_json(cfgpath);prior=root/cfg['previous_validation'];study=Study(root,'ismini')
    guard=file_guard(root);write_json(out/'preservation_before.json',guard);inputs={}
    def track(p):inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    track(Path(cfgpath));track(root/cfg['detector_config']);detcfg=load_json(root/cfg['detector_config'])
    protected={}
    for folder in [prior,root/cfg['phase4'],root/'runs/2026-11-16_ismini_rq1_phase5_v1']:
        track(folder/'run.json');seal=load_json(folder/'run.json')
        if seal['status']!='complete' or not all(sha256(folder/n)==h for n,h in seal['outputs'].items()):raise ValueError('Frozen source seal failed')
        protected[folder.relative_to(root).as_posix()]=seal['outputs']
    p=root/cfg['phase4']/'Strict/episodes_all.parquet';track(p)
    # Used solely as the complete interval registry: the stored eligible field is ignored.
    cohort=pq.read_table(p).to_pylist();byrid=collections.defaultdict(list)
    for e in cohort:byrid[e['recording_id']].append(e)
    if len(cohort)!=483:raise ValueError('Full episode registry changed')
    p=prior/'references/reference_manifest.json';track(p);manifest=load_json(p)
    pred_dir=out/'reference_predictions';pred_dir.mkdir();tables={k:[] for k in ['event_validation','event_matches','reference_events','candidate_events','amplitude_validation','temporal_reference_pilot','reference_input_diagnostics']}
    write_json(out/'protocol_before_execution.json',{'policy':cfg,'unchanged_detectors':detcfg['detectors']})
    write_json(out/'environment.json',{'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}})
    reference_rows=0
    for meta in manifest['segments']:
        p=prior/'references'/meta['file'];track(p)
        with np.load(p) as z:data={k:z[k] for k in z.files}
        t=data['recording_time_us'];reference_rows+=len(t)
        context={'part':meta['part'],'recording_alias':meta['recording_alias'],'person_alias':meta['candidate_person'],
                 'split':'discovery' if meta['candidate_person'] in detcfg['reference_discovery_people'] else 'heldout',
                 'processing':'raw_unfiltered'}
        gaze,eye,mask,state,xy,n=raw_projection(data,meta['geometry'])
        tables['reference_input_diagnostics'].append({**context,**diagnostic_counts(data,mask,xy)})
        refs=reference_events(data)
        tables['reference_events'].extend({**context,**r} for r in refs)
        for detector in detcfg['detectors']:
            name=detector['name'];options={k:v for k,v in detector.items() if k!='name'}
            labels,events,velocity,logs=classify(t,gaze,eye,mask,state,gap_us=float('inf'),**options)
            metrics,pairs=compare(labels,events,data['type'],refs,t,mask)
            tables['event_validation'].append({**context,'detector':name,**{k:v for k,v in metrics.items() if k!='confusion'},
                'pursuit_rows':int((labels==3).sum()),'warnings_errors':len(logs)})
            tables['event_matches'].extend({**context,'detector':name,**r} for r in pairs)
            for ev in events:
                a=ev['start'];b=ev['stop'];bad=(data['validity_left'][a:b]>1)|(data['validity_right'][a:b]>1)
                tables['candidate_events'].append({**context,'detector':name,**ev,
                    'includes_eye_code2_4':bool(bad.any()),'fraction_rows_either_eye_code2_4':float(bad.mean()),
                    'interpretation':'candidate derived from raw inputs, not physiological certification'})
            stem=context['part']+'_'+context['recording_alias']+'_'+name
            np.savez_compressed(pred_dir/(stem+'.npz'),labels=labels,velocity=velocity)
            write_json(pred_dir/(stem+'.json'),{'confusion_reference_UFS_candidate_UFSP':metrics['confusion'],'warnings_errors':logs})
            if name=='IVT_default_conservative':
                matched={r['reference_index']:r for r in pairs if r['type']=='fixation'}
                fixation_refs=[r for r in refs if r['type']==1]
                for previous,current in zip(fixation_refs[:-1],fixation_refs[1:]):
                    before=matched.get(previous['reference_index']);after=matched.get(current['reference_index'])
                    if before is None or after is None:continue
                    values=data['SaccadicAmplitude'][current['start']:current['stop']];values=values[np.isfinite(values)]
                    if not len(values):continue
                    c0=np.mean(gaze[before['candidate_start']:before['candidate_stop']],axis=0)
                    c1=np.mean(gaze[after['candidate_start']:after['candidate_stop']],axis=0)
                    e=np.mean(eye[before['candidate_start']:after['candidate_stop']],axis=0)
                    value=float(angle(c0-e,c1-e));target=float(np.median(values))
                    sl=slice(before['candidate_start'],after['candidate_stop'])
                    bad=(data['validity_left'][sl]>1)|(data['validity_right'][sl]>1)
                    tables['amplitude_validation'].append({**context,'reference_fixation_index':current['reference_index'],
                        'reference_centroid_amplitude_deg':target,'raw_candidate_centroid_angle_deg':value if np.isfinite(value) else None,
                        'absolute_error_deg':abs(value-target) if np.isfinite(value) else None,'includes_eye_code2_4':bool(bad.any())})
        episode=next(r for r in byrid[meta['recording_id']] if r['condition']=='M')
        tables['temporal_reference_pilot']+=temporal_pilot(data,xy,episode,context)
        print(f'Raw validation {meta["part"]} {meta["recording_alias"]}: all {len(t)} rows',flush=True)
        for key,rows in tables.items():
            if rows:write_table(out/key,rows)
    # Every registered episode contributes numerical/validity diagnostics, with no eligibility selection.
    population=[];bin_rows=[];raw=None;rid=None
    records={r.recording_id:r for r in study.recordings()}
    for index,(episode,record,data) in enumerate(learning_arrays(study,cohort,track),1):
        if record.recording_id!=rid:
            track(record.native);raw=np.memmap(record.native,dtype=NATIVE,mode='r',offset=1300,shape=(record.samples,));rid=record.recording_id
        t=data['recording_time_us'];pos=np.searchsorted(raw['recording_time_us'],t)
        if not np.array_equal(raw['recording_time_us'][pos],t):raise ValueError('Native/Parquet time mismatch')
        data['candidate_eye_positions']=raw['opaque'][pos].copy().view('<f4').reshape(-1,6)
        _,_,mask,_,xy,_=raw_projection(data,record.geometry)
        context={'media_interval_id':episode['media_interval_id'],'recording_alias':record.alias,
                 'person_alias':episode['person_alias'],'age_group':episode['age_group'],'condition':episode['condition']}
        diagnostics=diagnostic_counts(data,mask,xy)
        population.append({**context,**diagnostics,'retained':True,'quality_eligibility_applied':False})
        w,_=support_weights(t,episode['start_us'],episode['stop_us'],gap_limit=float('inf'))
        for i,(a,b) in enumerate(zip(np.linspace(episode['start_us'],episode['stop_us'],11)[:-1],np.linspace(episode['start_us'],episode['stop_us'],11)[1:])):
            weights=np.maximum(0,np.minimum(t+w,b)-np.maximum(t,a));bad=(data['validity_left']>1)|(data['validity_right']>1)
            bin_rows.append({**context,'bin':i+1,'numeric_time_fraction':float(weights[mask].sum()/(b-a)),
                             'raw_time_fraction_with_eye_code2_4':float(weights[mask&bad].sum()/(b-a)),
                             'note':'numerical availability, not valid-gaze support; no acceptance threshold'})
        if index%90==0:print(f'Unfiltered population audit {index}/483',flush=True)
    write_table(out/'population_input_diagnostics',population);write_table(out/'population_numeric_bins',bin_rows)
    from ip8.analysis.event_unfiltered_report import report
    result=report(out,prior,cfg,tables,population,bin_rows)
    track(root/'requirements-events.lock')
    preservation=verify_guard(root,guard);unchanged=all(fingerprint(root/n)==v for n,v in inputs.items())
    release_checks={folder:all(sha256(root/folder/n)==h for n,h in seal.items()) for folder,seal in protected.items()}
    checks={'passed':preservation['passed'] and unchanged and all(release_checks.values()),
        'historical_preservation':preservation,'sources_unchanged':unchanged,'frozen_outputs_unchanged':release_checks,
        'reference_rows_processed':reference_rows,'reference_segments':14,'detector_comparisons':len(tables['event_validation']),
        'all_483_episodes_retained':len(population)==483,'all_4830_numeric_bins_retained':len(bin_rows)==4830,
        'validity_screen_depth_or_episode_quality_filter_applied':False,
        'numerical_nonfinite_inputs_reported_not_imputed':True,'new_association_models':False,'gates3_4_executed':False}
    write_json(out/'source_manifest.json',inputs);write_json(out/'validation.json',checks)
    with ZipFile(out/'execution_code_snapshot.zip','w',compression=ZIP_DEFLATED) as archive:
        for p in sorted((root/'code/ip8').rglob('*.py')):archive.write(p,p.relative_to(root).as_posix())
        archive.write(Path(cfgpath),Path(cfgpath).relative_to(root).as_posix())
        archive.write(root/cfg['detector_config'],cfg['detector_config'])
    if not checks['passed']:raise ValueError('Unfiltered preservation check failed')
    return {'summary':result,'validation_passed':True,'new_models':False,'gates3_4_executed':False}
