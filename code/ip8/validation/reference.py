"""Streaming independent-export comparison with recording-specific clock alignment."""
from collections import Counter
import functools
import struct
import numpy as np
from ip8.io.tables import export_rows,integer,sqlite_readonly
from ip8.decoders.tgd import NATIVE,FLOATS
from ip8.provenance.store import fingerprint

CORE={'GazePointLeftX (ADCSmm)':('gaze_left_x_mm',2),'GazePointLeftY (ADCSmm)':('gaze_left_y_mm',2),
    'GazePointRightX (ADCSmm)':('gaze_right_x_mm',2),'GazePointRightY (ADCSmm)':('gaze_right_y_mm',2),
    'PupilLeft':('pupil_left_mm',2),'PupilRight':('pupil_right_mm',2),'ValidityLeft':('validity_left',0),
    'ValidityRight':('validity_right',0),'EyeTrackerTimestamp':('eye_tracker_timestamp_us',0),'RecordingTimestamp':('recording_timestamp_ms',0)}


def metric(pred,truth,decimals):
    pred=np.asarray(pred);truth=np.asarray(truth);p=np.isfinite(pred);t=np.isfinite(truth);both=p&t
    errors=np.abs(pred[both].astype(float)-truth[both].astype(float));exact=np.round(pred[both].astype(float),decimals)==truth[both]
    return {'samples':len(pred),'numeric':int(both.sum()),'exact':int(exact.sum()),'missingness_matches':int((p==t).sum()),
        'absolute_error_sum':float(errors.sum()),'max_raw_error':float(errors.max()) if len(errors) else 0.}


def validate_exports(study, recordings, per_reference_limit=None, progress=None):
    identities={};selected={r.recording_id:r for r in recordings};states={};unknown=Counter();sources=[]
    for project,base in study.config['native_projects'].items():
        with sqlite_readonly(study.base/base/'database.db3') as db:
            for row in db.execute('SELECT r.RecordingId,p.Tag,r.Name,t.Name AS TestLabel FROM Recording r JOIN Participant p USING(ParticipantId) JOIN Test t USING(TestId)'):
                if row['RecordingId'] not in selected: continue
                key=(row['Tag'],row['Name'],row['TestLabel'])
                identities.setdefault(key,[]).append(row['RecordingId'])
    @functools.lru_cache(maxsize=None)
    def clock_bounds(rid):
        r=selected[rid]
        with r.native.open('rb') as stream:
            stream.seek(1308);first=struct.unpack('<q',stream.read(8))[0]
            stream.seek(1308+68*(r.samples-1));last=struct.unpack('<q',stream.read(8))[0]
        return first,last
    @functools.lru_cache(maxsize=1)
    def native(rid):
        r=selected[rid]
        return np.memmap(r.native,dtype=NATIVE,mode='r',offset=1300,shape=(r.samples,))
    current=None;buffer=[]
    def flush():
        nonlocal buffer
        if not buffer:return
        a=native(current);s=states.setdefault(current,{'samples':0,'fields':{},'seen':np.zeros(len(a),dtype=bool)})
        clocks=np.array([row['EyeTrackerTimestamp'] for row in buffer],dtype=np.int64);pos=np.searchsorted(a['eye_tracker_timestamp_us'],clocks)
        if np.any(pos>=len(a)) or not np.array_equal(a['eye_tracker_timestamp_us'][pos],clocks):raise ValueError('Reference clock alignment failed')
        if len(np.unique(pos))!=len(pos) or s['seen'][pos].any():raise ValueError('Duplicate reference samples')
        s['seen'][pos]=True;s['samples']+=len(pos);flags=a['raw_validity_word'][pos];vl=(flags>>4)&15;vr=flags&15
        for field,(key,decimals) in CORE.items():
            if key=='recording_timestamp_ms':pred=np.rint(a['recording_time_us'][pos]/1000).astype(np.int64)
            elif key=='validity_left':pred=vl
            elif key=='validity_right':pred=vr
            else:pred=a[key][pos].astype(np.float64 if decimals==2 else np.int64)
            if decimals==2:pred=np.where((vl if 'left' in key else vr)==4,np.nan,pred)
            truth=np.array([row[field] for row in buffer],dtype=np.float64 if decimals==2 else np.int64)
            m=metric(pred,truth,decimals);total=s['fields'].setdefault(field,Counter())
            for k in ['samples','numeric','exact','missingness_matches','absolute_error_sum']:total[k]+=m[k]
            total['max_raw_error']=max(total['max_raw_error'],m['max_raw_error'])
        buffer=[]
    for relative in study.config['references']:
        path=study.base/relative;before=fingerprint(path);included=0
        for n,row in enumerate(export_rows(path),1):
            candidates=identities.get(tuple(row.get(k,'') for k in ['ParticipantName','RecordingName','StudioTestName']),[])
            if not candidates:
                if row.get('GazePointIndex'):unknown[relative]+=1
                continue
            if not row.get('GazePointIndex') or not row.get('EyeTrackerTimestamp'):continue
            if len(candidates)>1:
                clock=integer(row['EyeTrackerTimestamp']);candidates=[rid for rid in candidates if clock_bounds(rid)[0]<=clock<=clock_bounds(rid)[1]]
            if len(candidates)!=1:raise ValueError('Reference identity remains ambiguous after independent clock bounds')
            rid=candidates[0]
            if rid!=current:flush();current=rid
            parsed={k:float(row[k].replace(',','.')) if row[k] else np.nan for k,(key,d) in CORE.items() if d==2}
            parsed.update({k:integer(row[k]) for k,(key,d) in CORE.items() if d==0})
            buffer.append(parsed);included+=1
            if len(buffer)>=32768:flush()
            if progress and n%1000000==0:progress({'reference':path.name,'rows_streamed':n})
            if per_reference_limit and included>=per_reference_limit:break
        flush()
        if fingerprint(path)!=before:raise ValueError('Reference changed during validation')
        sources.append({'path':relative,'fingerprint':before,'matched_rows':included,'bounded':per_reference_limit is not None})
    native.cache_clear();results=[]
    for rid,state in states.items():
        fields={k:dict(v) for k,v in state['fields'].items()};passed=all(m['exact']==m['numeric'] and m['missingness_matches']==m['samples'] for m in fields.values())
        results.append({'recording':selected[rid].alias,'samples':state['samples'],'complete_native_coverage':bool(state['seen'].all()),'passed':passed,'fields':fields,'origin_fitted':False})
    return {'passed':bool(results) and all(r['passed'] for r in results),'recordings':results,'sources':sources,'unmatched_gaze_rows':dict(unknown),
        'precision':'six mm/pupil fields at2 decimals; two validity codes and two clocks exact; export comparison masking only'}
