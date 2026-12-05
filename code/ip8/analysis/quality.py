import collections
import numpy as np
import pyarrow.parquet as pq
from ip8.decoders.tgd import FLOATS
from ip8.quality.metrics import states,rates,Runs,distribution


def summarize_record(record, gap_markers, chunk=65536):
    """Shared bounded count/rate engine; declared study thresholds stay separate.

    This common view does not silently replace historical histogram definitions.
    Historical detailed EDA tables remain available through the study adapters.
    """
    totals=collections.Counter(); hist={k:collections.Counter() for k in ['recording_time_us','eye_tracker_timestamp_us']};previous={};starts={};ends={}
    bad_runs=Runs();moments={}
    columns=['recording_time_us','eye_tracker_timestamp_us','validity_left','validity_right',*FLOATS]
    for batch in pq.ParquetFile(record.parquet,page_checksum_verification=True).iter_batches(batch_size=chunk,columns=columns):
        data={k:batch.column(batch.schema.get_field_index(k)).to_numpy().astype(np.float64 if k in FLOATS else np.int64) for k in columns}
        masks,values=states(data,record.geometry);totals['samples']+=batch.num_rows
        totals.update({k:int(v.sum()) for k,v in masks.items()});bad_runs.update(masks['no_code0'],data['recording_time_us'])
        for key in hist:
            times=data[key];delta=np.diff(times if key not in previous else np.r_[previous[key],times]);keys,counts=np.unique(delta,return_counts=True)
            hist[key].update({int(k):int(c) for k,c in zip(keys,counts)});starts.setdefault(key,int(times[0]));ends[key]=previous[key]=int(times[-1])
        for eye in ['left','right']:
            key='pupil_'+eye+'_mm';a=values[key];a=a[np.isfinite(a)];m=moments.setdefault(key,{'n':0,'sum':0.,'sumsq':0.})
            m['n']+=len(a);m['sum']+=float(a.sum());m['sumsq']+=float(np.square(a).sum())
    result={'study':record.study,'recording_alias':record.alias,'recording_id':record.recording_id,'recording_key':record.key,
        'database_valid':record.database_valid,**rates(dict(totals))}
    if result['samples']!=record.samples: raise ValueError('Quality sample count regression')
    for key,counter in hist.items():
        label='relative' if key=='recording_time_us' else 'tracker';stats=distribution(counter);span=ends[key]-starts[key]
        result[label+'_effective_hz']=(record.samples-1)*1e6/span if span else None
        result[label+'_median_interval_us']=stats.get('p50');result[label+'_nonpositive']=sum(v for k,v in counter.items() if k<=0)
        for threshold in gap_markers: result[label+'_gap_gt'+str(threshold)+'us']=sum(v for k,v in counter.items() if k>threshold)
    period=result['relative_median_interval_us'] or 0;run_summary=bad_runs.finish(period)
    result.update(no_code0_runs=run_summary['runs'],longest_no_code0_run_s=run_summary['duration_us_distribution'].get('max',0)/1e6)
    for key,m in moments.items():
        result[key+'_n']=m['n'];result[key+'_mean']=m['sum']/m['n'] if m['n'] else None
    return result


ISMINI_COUNT_MAP={'left_code0':'left_code0_gaze','right_code0':'right_code0_gaze','any_code0':'code0_any','both_code0':'code0_both',
    'left_only':'code0_left_only','right_only':'code0_right_only','no_code0':'code0_neither','neither_eye_found':'both_code4',
    'uncertain_pair':'identity_uncertain_pair','sensitivity_code01':'code01_any','export_compatible':'export_any',
    'left_on_display':'left_code0_on_screen','right_on_display':'right_code0_on_screen','any_on_display':'code0_any_on_screen',
    'left_off_display':'left_code0_off_screen','right_off_display':'right_code0_off_screen',
    'pupil_left_available':'left_pupil_code0_positive','pupil_right_available':'right_pupil_code0_positive',
    'pupil_left_nonpositive_code0':'left_pupil_code0_nonpositive','pupil_right_nonpositive_code0':'right_pupil_code0_nonpositive',
    'pupil_left_below1':'left_pupil_code0_lt1mm','pupil_right_below1':'right_pupil_code0_lt1mm',
    'pupil_left_above10':'left_pupil_code0_gt10mm','pupil_right_above10':'right_pupil_code0_gt10mm'}


def compare_historical(study, rows):
    reference=study.quality_rows();index={r['recording_id'] if study.name=='ismini' else r['recording_alias']:r for r in reference};checks=[]
    for row in rows:
        old=index[row['recording_id'] if study.name=='ismini' else row['recording_alias']];compared=0;errors=[]
        keys=['samples',*ISMINI_COUNT_MAP] if study.name=='ismini' else ['samples',*ISMINI_COUNT_MAP,'extreme_normalized_gaze']
        for key in keys:
            oldkey=ISMINI_COUNT_MAP.get(key,key) if study.name=='ismini' else key
            if int(old[oldkey])!=row[key]: errors.append(key)
            compared+=1
        if study.name!='ismini':
            if int(old['no_code0_runs'])!=row['no_code0_runs']:errors.append('no_code0_runs')
            if abs(float(old['longest_no_code0_run_s'])-row['longest_no_code0_run_s'])>1e-9: errors.append('longest_no_code0_run_s')
            for eye in ['left','right']:
                key='pupil_'+eye+'_mm_mean'
                if old[key] and row[key] is not None and not np.isclose(float(old[key]),row[key],rtol=1e-12,atol=1e-12):errors.append(key)
        checks.append({'recording':row['recording_alias'],'count_fields_compared':compared,'passed':not errors,'differences':errors})
    return checks
