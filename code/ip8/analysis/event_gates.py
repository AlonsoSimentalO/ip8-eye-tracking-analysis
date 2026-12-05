"""Gate 1/2 execution over exact references and population support, without models."""
from pathlib import Path
import collections
import importlib.metadata
import numpy as np
import pyarrow.parquet as pq
from ip8.studies import Study
from ip8.io.tables import load_json,write_json,export_rows,sqlite_readonly
from ip8.provenance.store import fingerprint,sha256,code_digest
from ip8.analysis.preparation import write_table
from ip8.features.events import projection,classify,continuity,angle
from ip8.validation.event_metrics import reference_events,compare
from ip8.features.spatial import support_weights,spatial_values
from ip8.features.episodes import learning_arrays
from ip8.decoders.tgd import NATIVE


def run(root,out,cfgpath):
    root=Path(root);out=Path(out);cfg=load_json(cfgpath);study=Study(root,'ismini')
    sources=load_json(out/'source_manifest.json')
    def track(p):sources[p.relative_to(root).as_posix()]=fingerprint(p)
    track(Path(cfgpath));track(root/'requirements-events.lock')
    for name in ['phase4','phase5']:
        prior=root/cfg[name];track(prior/'run.json');seal=load_json(prior/'run.json')
        if seal['status']!='complete' or not all(sha256(prior/n)==h for n,h in seal['outputs'].items()):raise ValueError('Frozen release hash failed')
    write_json(out/'protocol_before_detector_validation.json',cfg)
    write_json(out/'environment.json',{'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},'validation_code_sha256':code_digest()})
    manifest=load_json(out/'references/reference_manifest.json');segments=manifest['segments']
    geometries=[];event_results=[];matched=[];ref_summaries=[];amp_rows=[];temporal=[];prediction_dir=out/'reference_predictions';prediction_dir.mkdir(exist_ok=True)
    cohort=pq.read_table(root/cfg['phase4']/'Strict/episodes_all.parquet').to_pylist()
    byrid=collections.defaultdict(list)
    for r in cohort:byrid[r['recording_id']].append(r)
    media={}
    for part,relative in enumerate(study.config['references'],1):
        r=next(export_rows(study.base/relative));media[f'Part{part}']={k:float(r[k]) for k in ['MediaPosX (ADCSpx)','MediaPosY (ADCSpx)','MediaWidth','MediaHeight']}
    for meta in segments:
        with np.load(out/'references'/meta['file']) as z:data={k:z[k] for k in z.files}
        t=data['recording_time_us'];person=meta['candidate_person'];split='discovery' if person in cfg['reference_discovery_people'] else 'heldout'
        context={'part':meta['part'],'recording_alias':meta['recording_alias'],'person_alias':person,'split':split,
                 'age_group':byrid[meta['recording_id']][0]['age_group'],'condition':'M'}
        fields=[f'EyePos{s}{axis} (ADCSmm)' for s in ['Left','Right'] for axis in 'XYZ']
        for i,f in enumerate(fields):
            truth=data[f];native=data['candidate_eye_positions'][:,i].astype(float);finite=np.isfinite(truth)
            errors=abs(native[finite]-truth[finite]);code=data['validity_left' if i<3 else 'validity_right']
            geometries.append({**context,'field':f,'native_offset':32+4*i,'numeric_export_rows':int(finite.sum()),
                'exact_rounded_2dp':int(np.sum(np.round(native[finite],2)==truth[finite])),
                'maximum_raw_error_mm':float(errors.max()) if len(errors) else None,
                'export_defined_when_eye_code4':int((finite&(code==4)).sum()),
                'export_missing_when_eye_usable01':int((~finite&(code<=1)).sum())})
        refs=reference_events(data)
        ref_summaries.append({**context,'samples':len(t),'fixation_rows':int((data['type']==1).sum()),
            'saccade_rows':int((data['type']==2).sum()),'unclassified_rows':int((data['type']==0).sum()),
            'fixation_events':sum(r['type']==1 for r in refs),'saccade_events':sum(r['type']==2 for r in refs),
            'reference_censored_events':sum(r['censored'] for r in refs)})
        for version,maxval in [('Strict',0),('Flexible',1)]:
            gaze,eye,mask,eye_mask,xy=projection(data,meta['geometry'],maxval)
            for detector in cfg['detectors']:
                name=detector['name'];options={k:v for k,v in detector.items() if k!='name'}
                predicted,events,velocity,logs=classify(t,gaze,eye,mask,eye_mask,**options)
                metric,pairs=compare(predicted,events,data['type'],refs,t,mask)
                event_results.append({**context,'version':version,'detector':name,**{k:v for k,v in metric.items() if k!='confusion'},
                                      'pursuit_candidate_rows':int((predicted==3).sum()),'warnings_errors':len(logs)})
                matched.extend({**context,'version':version,'detector':name,**r} for r in pairs)
                save=prediction_dir/(meta['part']+'_'+meta['recording_alias']+'_'+version+'_'+name)
                np.savez_compressed(str(save)+'.npz',labels=predicted,velocity=velocity)
                write_json(Path(str(save)+'.json'),{'confusion_rows_reference_UFS_columns_candidate_UFSP':metric['confusion'],'warnings_errors':logs})
                if name=='IVT_default_conservative':
                    # Matched fixation centroids, not fast-saccade endpoints, match the export construct.
                    fixpairs={r['reference_index']:r for r in pairs if r['type']=='fixation'}
                    fixrefs=[r for r in refs if r['type']==1]
                    for prev,current in zip(fixrefs[:-1],fixrefs[1:]):
                        before=fixpairs.get(prev['reference_index']);after=fixpairs.get(current['reference_index'])
                        if before is None or after is None:continue
                        a=current['start'];b=current['stop'];values=data['SaccadicAmplitude'][a:b];values=values[np.isfinite(values)]
                        if not len(values):continue
                        c0=np.mean(gaze[before['candidate_start']:before['candidate_stop']],axis=0)
                        c1=np.mean(gaze[after['candidate_start']:after['candidate_stop']],axis=0)
                        e=np.nanmedian(eye[before['candidate_start']:after['candidate_stop']],axis=0)
                        amplitude=float(angle(c0-e,c1-e));target=float(np.median(values))
                        between=slice(before['candidate_stop'],after['candidate_start'])
                        contiguous=bool(mask[before['candidate_start']:after['candidate_stop']].all() and
                            len(np.unique(eye_mask[before['candidate_start']:after['candidate_stop']]))==1)
                        amp_rows.append({**context,'version':version,'reference_fixation_index':current['reference_index'],
                            'reference_amplitude_deg':target,'predicted_centroid_amplitude_deg':amplitude,
                            'absolute_error_deg':abs(amplitude-target),'contiguous_same_eye_pair':contiguous})
            # Temporal pilot restricted to these reference segments, not full-cohort feature extraction.
            episode=next((r for r in byrid[meta['recording_id']] if r['condition']=='M'),None)
            if episode:
                inside=(t>=episode['start_us'])&(t<episode['stop_us']);tt=t[inside];xx=xy[inside];mm=mask[inside]
                w,_=support_weights(tt,episode['start_us'],episode['stop_us'])
                for bin_count in [10,20]:
                    edges=np.linspace(episode['start_us'],episode['stop_us'],bin_count+1)
                    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
                        clipped=np.maximum(0,np.minimum(tt+w,b)-np.maximum(tt,a))
                        f=spatial_values(xx,mm,clipped)
                        temporal.append({**context,'version':version,'bins':bin_count,'bin':i+1,
                            'duration_seconds':(b-a)/1e6,'support_percent':float(100*clipped[mm].sum()/(b-a)),
                            'rms_spatial_dispersion':f['rms_spatial_dispersion']})
        print(f'Validated {meta["part"]} {meta["recording_alias"]} ({split})',flush=True)
        # Checkpoint after every complete reference segment.
        for name,values in [('geometry_validation',geometries),('event_validation',event_results),('event_matches',matched),('reference_summary',ref_summaries),('amplitude_validation',amp_rows),('temporal_reference_pilot',temporal)]:
            if values:write_table(out/name,values)
    # Population support/continuity audit, no full-cohort event detection or feature release.
    population=[];bins_by_version={}
    for v in ['Strict','Flexible']:
        p=root/cfg['phase4']/v/'episodes_all.parquet';track(p)
        rows=pq.read_table(p).to_pylist();bins=pq.read_table(root/cfg['phase4']/v/'temporal_bins_all.parquet').to_pylist()
        track(root/cfg['phase4']/v/'temporal_bins_all.parquet');group=collections.defaultdict(list)
        for b in bins:group[b['media_interval_id']].append(b)
        bins_by_version[v]=(rows,group)
    records={r.recording_id:r for r in study.recordings()};raw=None;rid=None
    for n,(episode,record,data) in enumerate(learning_arrays(study,cohort,track),1):
        if rid!=record.recording_id:
            track(record.native);raw=np.memmap(record.native,dtype=NATIVE,mode='r',offset=1300,shape=(record.samples,));rid=record.recording_id
        index=np.searchsorted(raw['recording_time_us'],data['recording_time_us'])
        if not np.array_equal(raw['recording_time_us'][index],data['recording_time_us']):raise ValueError('Population native/Parquet timestamp mismatch')
        data['candidate_eye_positions']=raw['opaque'][index].copy().view('<f4').reshape(-1,6)
        for v,maxval,threshold in [('Strict',0,80),('Flexible',1,50)]:
            gaze,eye,mask,em,xy=projection(data,record.geometry,maxval);t=data['recording_time_us'];w,_=support_weights(t,episode['start_us'],episode['stop_us'])
            spans=continuity(t,mask,em);period=float(np.median(np.diff(t)));dur=np.array([(t[b-1]-t[a]+period)/1000 for a,b in spans])
            fractions=sorted(bins_by_version[v][1][episode['media_interval_id']],key=lambda r:r['temporal_bin'])
            phase4=next(r for r in bins_by_version[v][0] if r['media_interval_id']==episode['media_interval_id'])
            adequate=all(r['support_percent']>=threshold for r in fractions[:3]+fractions[-3:])
            total=sum(w[mask]);lengths=np.array([sum(w[a:b]) for a,b in spans])
            population.append({'media_interval_id':episode['media_interval_id'],'person_alias':episode['person_alias'],
                'recording_alias':record.alias,'version':v,'age_group':episode['age_group'],'condition':episode['condition'],
                'phase4_eligible':phase4['eligible'],'source_samples':len(t),'native_geometry_usable_rows':int(mask.sum()),
                'continuity_spans':len(spans),'median_span_ms':float(np.median(dur)) if len(dur) else 0.,
                'support_in_spans_at_least_200ms_percent':float(100*lengths[dur>=200].sum()/total) if total else 0.,
                'eye_switches_with_consecutive_usable_rows':int(np.sum(mask[1:]&mask[:-1]&(em[1:]!=em[:-1]))),
                'eye_depth_median_mm':float(np.median(eye[mask,2])) if mask.any() else None,
                'early_late_bins_adequate':adequate,'temporal_candidate_eligible':bool(adequate and phase4['eligible']),
                'minimum_early_late_support_percent':min(r['support_percent'] for r in fractions[:3]+fractions[-3:]),
                'episode_duration_seconds':(episode['stop_us']-episode['start_us'])/1e6})
        if n%90==0:print(f'Population support audit {n}/483',flush=True)
    write_table(out/'population_support_audit',population)
    write_json(out/'source_manifest.json',sources)
    write_json(out/'media_geometry_reference.json',media)
    with sqlite_readonly(study.base/'data/ismini_original_data/database.db3') as db:
        db_audit={'PDFilter_rows':db.execute('SELECT COUNT(*) FROM PDFilter').fetchone()[0]}
    write_json(out/'filter_metadata_audit.json',{'database':db_audit,'export_settings':manifest['settings'],
        'historical_parameter_values_confirmed':False,'default_parameters_not_asserted_as_historical':True})
    return {'reference_segments':len(segments),'reference_people':len({m['candidate_person'] for m in segments}),
            'event_comparisons':len(event_results),'population_episode_policy_rows':len(population),'new_models':False,'gates3_4_executed':False}
