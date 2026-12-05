"""Deterministic cross-design trace checks, not independent accuracy validation."""
import numpy as np
import pyarrow.parquet as pq
from ip8.features.episodes import learning_arrays
from ip8.features.events import projection,classify
from ip8.decoders.tgd import NATIVE
from ip8.io.tables import load_json,write_json
from ip8.analysis.preparation import write_table
from ip8.visualization.phase4 import setup


def transfer_examples(study,out,cfg,track):
    population=pq.read_table(out/'population_support_audit.parquet').to_pylist()
    cohort=pq.read_table(study.root/cfg['phase4']/'Strict/episodes_all.parquet').to_pylist()
    reference_people=set(cfg['reference_discovery_people']+cfg['reference_heldout_people'])
    selected=[]
    for age in ['Younger','Older']:
        for style in ['A','M','R']:
            group=[r for r in population if r['version']=='Strict' and r['phase4_eligible']
                   and r['age_group']==age and r['condition']==style and r['person_alias'] not in reference_people]
            group.sort(key=lambda r:(r['minimum_early_late_support_percent'],r['media_interval_id']))
            selected.append(group[len(group)//2])
    ids={r['media_interval_id'] for r in selected};episodes=[r for r in cohort if r['media_interval_id'] in ids]
    path=out/'transfer_examples';path.mkdir(exist_ok=True);summaries=[]
    plt,save=setup(out);fig,axes=plt.subplots(6,2,figsize=(15,15))
    default={k:v for k,v in cfg['detectors'][0].items() if k!='name'}
    for row_index,(episode,record,data) in enumerate(learning_arrays(study,episodes,track)):
        track(record.native);raw=np.memmap(record.native,dtype=NATIVE,mode='r',offset=1300,shape=(record.samples,))
        pos=np.searchsorted(raw['recording_time_us'],data['recording_time_us'])
        data['candidate_eye_positions']=raw['opaque'][pos].copy().view('<f4').reshape(-1,6)
        t=data['recording_time_us'];relative=(t-t[0])/1e6
        for col,(version,maxval) in enumerate([('Strict',0),('Flexible',1)]):
            gaze,eye,mask,em,xy=projection(data,record.geometry,maxval)
            labels,events,velocity,logs=classify(t,gaze,eye,mask,em,**default)
            np.savez_compressed(path/(episode['media_interval_id']+'_'+version+'.npz'),
                time_us=t,gaze_normalized=xy,mask=mask,eye_mask=em,labels=labels,velocity=velocity)
            summaries.append({'media_interval_id':episode['media_interval_id'],'recording_alias':record.alias,
                'person_alias':episode['person_alias'],'age_group':episode['age_group'],'condition':episode['condition'],
                'version':version,'samples':len(t),'warnings_errors':len(logs),
                'status':'executed_without_reference_labels_no_accuracy_claim',
                'selection':'median minimum-early-late support among Strict-eligible nonreference people within age/style'})
            ax=axes[row_index,col];show=relative<5
            ax.step(relative[show],labels[show],where='post',lw=.6)
            ax.set(title=episode['age_group']+' '+episode['condition']+' '+record.alias+' '+version,
                   ylim=(-.2,2.2),xlabel='First five seconds of selected episode')
            ax.set_yticks([0,1,2],['U','F','S'])
    fig.suptitle('Six nonreference episode checks: all age/style cells; no independent event labels')
    save(fig,'07_nonreference_transfer_traces')
    write_table(out/'transfer_example_manifest',summaries)
    write_json(path/'scope.json',{'purpose':'bounded detector traces, not cohort feature extraction or accuracy validation',
                                 'episodes':6,'random_subsampling':False})
    return summaries
