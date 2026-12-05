"""Separate missing exposure from detector disagreement without changing candidates."""
import numpy as np
from ip8.io.tables import load_json
from ip8.analysis.preparation import write_table
from ip8.features.events import projection,continuity,runs_of_labels,angle
from ip8.validation.event_metrics import reference_events,compare


def supplemental_checks(out,cfg):
    manifest=load_json(out/'references/reference_manifest.json');support=[];amplitudes=[];durations=[]
    media=load_json(out/'media_geometry_reference.json')
    for meta in manifest['segments']:
        with np.load(out/'references'/meta['file']) as z:data={k:z[k] for k in z.files}
        t=data['recording_time_us'];period=float(np.median(np.diff(t)));refs=reference_events(data)
        context={k:meta[k] for k in ['part','recording_alias']}
        context['person_alias']=meta['candidate_person'];context['split']='discovery' if meta['candidate_person'] in cfg['reference_discovery_people'] else 'heldout'
        for version,maxval in [('Strict',0),('Flexible',1)]:
            gaze,eye,mask,em,xy=projection(data,meta['geometry'],maxval)
            pieces=continuity(t,mask,em);safe=np.zeros(len(t),bool)
            for a,b in pieces:
                safe[a:b]=(t[a:b]>=t[a]+10000)&(t[a:b]<=t[b-1]-10000)
            qualified=[]
            for ev in refs:
                a=ev['start'];b=ev['stop']
                if not ev['censored'] and safe[a:b].all() and len(np.unique(em[a:b]))==1:
                    qualified.append(ev)
            for detector in cfg['detectors']:
                name=detector['name'];file=out/'reference_predictions'/(meta['part']+'_'+meta['recording_alias']+'_'+version+'_'+name+'.npz')
                with np.load(file) as z:labels=z['labels']
                events=[]
                for a,b in pieces:
                    for i,j,code in runs_of_labels(labels[a:b],t[a:b]):
                        i+=a;j+=a
                        events.append({'start':i,'stop':j,'type':code,'duration_ms':float((t[j-1]-t[i])/1000),
                            'censored':bool(i<=a+4 or j>=b-4)})
                good_events=[e for e in events if not e['censored']]
                metric,pairs=compare(labels,good_events,data['type'],qualified,t,safe)
                support.append({**context,'version':version,'detector':name,
                    'reference_fixations_qualified':sum(e['type']==1 for e in qualified),
                    'reference_saccades_qualified':sum(e['type']==2 for e in qualified),
                    **{k:v for k,v in metric.items() if k!='confusion'}})
                for code,eventname in [(1,'fixation'),(2,'saccade')]:
                    truth=[r['duration_ms'] for r in qualified if r['type']==code]
                    pred=[r['duration_ms'] for r in good_events if r['type']==code]
                    durations.append({**context,'version':version,'detector':name,'event_type':eventname,
                        'reference_qualified_events':len(truth),'candidate_uncensored_events':len(pred),
                        'reference_qualified_mean_ms':float(np.mean(truth)) if truth else None,
                        'candidate_uncensored_mean_ms':float(np.mean(pred)) if pred else None,
                        'candidate_minus_reference_mean_ms':float(np.mean(pred)-np.mean(truth)) if pred and truth else None,
                        'interpretation':'different event sets; not paired error or unbiased recovery'})
            # Geometry check under identical reference fixation labels; independent of detection.
            fix=[r for r in refs if r['type']==1]
            g=meta['geometry'];m=media[meta['part']]
            for previous,current in zip(fix[:-1],fix[1:]):
                a=current['start'];b=current['stop'];values=data['SaccadicAmplitude'][a:b];values=values[np.isfinite(values)]
                if not len(values):continue
                available=eye[mask & (np.arange(len(t))>=previous['start']) & (np.arange(len(t))<current['stop'])]
                if not len(available):continue
                eye0=np.median(available,axis=0)
                if not np.isfinite(eye0).all():continue
                pts=[];valid=True
                for ev in [previous,current]:
                    sl=slice(ev['start'],ev['stop']);x=data['FixationPointX (MCSpx)'][sl];y=data['FixationPointY (MCSpx)'][sl]
                    if not np.isfinite(x).any() or not np.isfinite(y).any():valid=False;break
                    x=float(np.nanmedian(x));y=float(np.nanmedian(y))
                    pts.append(np.array([(x+m['MediaPosX (ADCSpx)'])/g['display_width_px']*g['tracking_width_mm'],
                                         (1-(y+m['MediaPosY (ADCSpx)'])/g['display_height_px'])*g['tracking_height_mm'],0.]))
                if not valid:continue
                prediction=float(angle(pts[0]-eye0,pts[1]-eye0));target=float(np.median(values))
                amplitudes.append({**context,'version':version,'reference_index':current['reference_index'],
                    'export_amplitude_deg':target,'from_export_centroid_ray_angle_deg':prediction,
                    'absolute_error_deg':abs(prediction-target),
                    'note':'same reference centroids; angular convention not guaranteed identical to Studio'})
    write_table(out/'supported_reference_event_validation',support)
    write_table(out/'reference_duration_set_comparison',durations)
    write_table(out/'amplitude_geometry_under_reference_labels',amplitudes)
    return {'supported_comparisons':len(support),'angular_reference_pairs':len(amplitudes)}
