"""Streaming, exact-clock reference extraction for event validation only."""
from collections import Counter
from pathlib import Path
import numpy as np
from ip8.io.tables import export_rows, integer, sqlite_readonly, write_json
from ip8.decoders.tgd import NATIVE

FIELDS = ['RecordingTimestamp','FixationIndex','SaccadeIndex','GazeEventDuration',
          'FixationPointX (MCSpx)','FixationPointY (MCSpx)','SaccadicAmplitude',
          *[f'EyePos{s}{axis} (ADCSmm)' for s in ['Left','Right'] for axis in 'XYZ'],
          'DistanceLeft','DistanceRight',
          *[f'GazePoint{s}{axis} (ADCSmm)' for s in ['Left','Right'] for axis in 'XY'],
          'ValidityLeft','ValidityRight']


def extract(study, out, track):
    out.mkdir(parents=True); identities = {}; records = {r.recording_id:r for r in study.recordings()}
    for base in study.config['native_projects'].values():
        with sqlite_readonly(study.base/base/'database.db3') as db:
            for row in db.execute('SELECT r.RecordingId,p.Tag,r.Name,t.Name AS TestLabel FROM Recording r JOIN Participant p USING(ParticipantId) JOIN Test t USING(TestId)'):
                identities.setdefault((row['Tag'],row['Name'],row['TestLabel']),[]).append(row['RecordingId'])
    manifests=[];settings={}; cached={};media_audit={}
    def bounds(rid):
        if rid not in cached:
            a=np.memmap(records[rid].native,dtype=NATIVE,mode='r',offset=1300,shape=(records[rid].samples,))
            cached[rid]=(int(a['eye_tracker_timestamp_us'][0]),int(a['eye_tracker_timestamp_us'][-1]))
        return cached[rid]
    for part,relative in enumerate(study.config['references'],1):
        path=study.base/relative;track(path);buffers={};counter=Counter();names=Counter();non=0;media_counts=Counter()
        for row in export_rows(path):
            counter['total_rows']+=1;names[row['FixationFilter']]+=1
            if not row['EyeTrackerTimestamp'] or not row['GazePointIndex']:
                non+=1;continue
            clock=integer(row['EyeTrackerTimestamp'])
            media_counts[tuple(row[k] for k in ['MediaPosX (ADCSpx)','MediaPosY (ADCSpx)','MediaWidth','MediaHeight','RecordingResolution'])]+=1
            ids=identities.get(tuple(row[k] for k in ['ParticipantName','RecordingName','StudioTestName']),[])
            ids=[rid for rid in ids if bounds(rid)[0]<=clock<=bounds(rid)[1]]
            if len(ids)!=1:raise ValueError('Reference linkage ambiguous or absent')
            rid=ids[0];b=buffers.setdefault(rid,{'clock':[],'type':[],**{f:[] for f in FIELDS}})
            b['clock'].append(clock);b['type'].append({'Unclassified':0,'Fixation':1,'Saccade':2}[row['GazeEventType']])
            for f in FIELDS:b[f].append(float(row[f].replace(',','.')) if row[f] else np.nan)
        settings[f'Part{part}']={'filters':dict(names),**dict(counter),'non_gaze_rows':non}
        media_audit[relative]=[{'values':list(k),'rows':n} for k,n in media_counts.items()]
        for rid,b in buffers.items():
            record=records[rid];track(record.native);track(record.parquet)
            a=np.memmap(record.native,dtype=NATIVE,mode='r',offset=1300,shape=(record.samples,))
            data={k:np.asarray(v,dtype=np.int64 if k=='clock' else np.int8 if k=='type' else float) for k,v in b.items()}
            pos=np.searchsorted(a['eye_tracker_timestamp_us'],data['clock'])
            if np.any(pos>=len(a)) or not np.array_equal(a['eye_tracker_timestamp_us'][pos],data['clock']):raise ValueError('Exact native clock alignment failed')
            if np.any(np.diff(pos)!=1):raise ValueError('Reference native sequence is not contiguous')
            data['native_index']=pos;data['recording_time_us']=a['recording_time_us'][pos].copy()
            for f in ['gaze_left_x_mm','gaze_left_y_mm','gaze_right_x_mm','gaze_right_y_mm']:
                data[f]=a[f][pos].astype(float)
            data['validity_left']=((a['raw_validity_word'][pos]>>4)&15).astype(np.uint8)
            data['validity_right']=(a['raw_validity_word'][pos]&15).astype(np.uint8)
            opaque=a['opaque'][pos].copy().view('<f4').reshape(-1,6)
            data['candidate_eye_positions']=opaque
            file=f'Part{part}_{record.alias}.npz';np.savez_compressed(out/file,**data)
            manifests.append({'part':f'Part{part}','recording_id':rid,'recording_alias':record.alias,
                'participant_id':record.participant_id,'candidate_person':record.metadata.get('candidate_person_key'),
                'file':file,'samples':len(pos),'first_native_index':int(pos[0]),'last_native_index':int(pos[-1]),
                'geometry':record.geometry,'alignment':'all exact eye-tracker clock, contiguous native indices'})
        print(f'Extracted Part{part}: {sum(len(v["clock"]) for v in buffers.values())} gaze rows, {len(buffers)} recordings',flush=True)
    write_json(out/'reference_manifest.json',{'segments':manifests,'settings':settings,'fields':FIELDS,
        'event_type_codes':{'0':'Unclassified','1':'Fixation','2':'Saccade'}})
    write_json(out.parent/'reference_media_geometry_audit.json',{'fields':['MediaPosX (ADCSpx)','MediaPosY (ADCSpx)','MediaWidth','MediaHeight','RecordingResolution'],'workbooks':media_audit})
    return manifests
