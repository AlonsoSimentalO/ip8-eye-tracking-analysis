"""Reference event extraction and one-to-one overlap validation."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def reference_events(data):
    events=[];t=data['recording_time_us'];period=float(np.median(np.diff(t)))
    for code,field in [(1,'FixationIndex'),(2,'SaccadeIndex')]:
        ids=data[field];good=(data['type']==code)&np.isfinite(ids)
        cuts=np.r_[0,np.flatnonzero((good[1:]!=good[:-1])|(ids[1:]!=ids[:-1]))+1,len(t)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            if not good[a]:continue
            duration=float(np.nanmedian(data['GazeEventDuration'][a:b]))
            events.append({'start':int(a),'stop':int(b),'type':code,'reference_index':int(ids[a]),
                'duration_ms':duration,'observed_span_ms':float((t[b-1]-t[a]+period)/1000),
                'censored':bool(a==0 or b==len(t) or duration>(t[b-1]-t[a]+2*period)/1000)})
    return sorted(events,key=lambda r:r['start'])


def compare(predicted,events,truth,refs,t,mask):
    confusion=np.zeros((3,4),int)
    np.add.at(confusion,(truth,predicted),1)
    metrics={'samples':len(t),'supported_samples':int(mask.sum()),
        'all_row_agreement':float(np.mean(predicted==truth)),
        'supported_row_agreement':float(np.mean(predicted[mask]==truth[mask])) if mask.any() else None,
        'confusion':confusion.tolist()}
    matches=[]
    for code,name in [(1,'fixation'),(2,'saccade')]:
        tp=int(np.sum((predicted==code)&(truth==code)));p=int(np.sum(predicted==code));r=int(np.sum(truth==code))
        metrics[name+'_sample_precision']=tp/p if p else None
        metrics[name+'_sample_recall']=tp/r if r else None
        metrics[name+'_sample_F1']=2*tp/(p+r) if p+r else None
        a=[x for x in events if x['type']==code];b=[x for x in refs if x['type']==code]
        overlaps=np.zeros((len(a),len(b)))
        period=float(np.median(np.diff(t)))
        for i,ev in enumerate(a):
            a0=t[ev['start']];a1=t[ev['stop']-1]+period
            for j,ref in enumerate(b):
                b0=t[ref['start']];b1=t[ref['stop']-1]+period
                overlaps[i,j]=max(0,min(a1,b1)-max(a0,b0))/(max(a1,b1)-min(a0,b0))
        matched=[]
        if overlaps.size:
            # Maximize number of admissible matches first, then overlap.
            ii,jj=linear_sum_assignment(-((overlaps>=.5)*1000+overlaps))
            for i,j in zip(ii,jj):
                if overlaps[i,j]<.5:continue
                ev=a[i];ref=b[j]
                record={'type':name,'IoU':float(overlaps[i,j]),'censored_reference':ref['censored'],
                    'censored_candidate':ev['censored'],'reference_index':ref['reference_index'],
                    'candidate_start':ev['start'],'candidate_stop':ev['stop'],
                    'reference_start':ref['start'],'reference_stop':ref['stop'],
                    'onset_error_ms':float((t[ev['start']]-t[ref['start']])/1000),
                    'offset_error_ms':float((t[ev['stop']-1]-t[ref['stop']-1])/1000),
                    'duration_error_ms':ev['duration_ms']-ref['duration_ms'],
                    'reference_duration_ms':ref['duration_ms'],'candidate_duration_ms':ev['duration_ms']}
                matched.append(record);matches.append(record)
        uncensored=[x for x in matched if not x['censored_reference'] and not x['censored_candidate']]
        metrics.update({name+'_reference_events':len(b),name+'_predicted_events':len(a),
            name+'_matched_events':len(matched),name+'_unmatched_reference':len(b)-len(matched),
            name+'_unmatched_candidate':len(a)-len(matched),
            name+'_event_precision':len(matched)/len(a) if a else None,
            name+'_event_recall':len(matched)/len(b) if b else None,
            name+'_uncensored_matched':len(uncensored),
            name+'_candidate_censored_fraction':sum(x['censored'] for x in a)/len(a) if a else None})
        for field in ['onset_error_ms','offset_error_ms','duration_error_ms']:
            errors=[abs(x[field]) for x in uncensored]
            metrics[name+'_median_absolute_'+field]=float(np.median(errors)) if errors else None
            metrics[name+'_p95_absolute_'+field]=float(np.quantile(errors,.95)) if errors else None
    fs=[metrics['fixation_sample_F1'],metrics['saccade_sample_F1']]
    metrics['macro_F1_fixation_saccade']=float(np.mean(fs)) if all(x is not None for x in fs) else None
    return metrics,matches
