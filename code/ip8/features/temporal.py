"""Lossless-for-RMS moment ledgers: retain every validity stratum before analysis."""
import numpy as np


def moment_row(xy,weights):
    finite=np.isfinite(xy).all(axis=1)&np.isfinite(weights)&(weights>0)
    x=xy[finite];w=weights[finite]
    total=float(w.sum());center=np.average(x,axis=0,weights=w) if total>0 else None
    return {'numeric_rows':int(finite.sum()),'weight_us':total,
            'weighted_x':float(np.dot(w,x[:,0])),'weighted_y':float(np.dot(w,x[:,1])),
            'weighted_square_norm':float(np.dot(w,np.sum(x*x,axis=1))),
            'mean_x':float(center[0]) if center is not None else None,
            'mean_y':float(center[1]) if center is not None else None,
            'centered_square_sum':float(np.dot(w,np.sum((x-center)**2,axis=1))) if center is not None else 0.}


def rms_from_moments(rows):
    weight=sum(r['weight_us'] for r in rows)
    if weight<=0:return None
    rows=[r for r in rows if r['weight_us']>0]
    center=np.average([[r['mean_x'],r['mean_y']] for r in rows],axis=0,weights=[r['weight_us'] for r in rows])
    # Parallel centered-moment identity avoids cancellation in nearly constant gaze.
    square=sum(r['centered_square_sum']+r['weight_us']*((r['mean_x']-center[0])**2+(r['mean_y']-center[1])**2) for r in rows)
    return float(np.sqrt(max(0.,square/weight)))


def ledger(data,geometry,start,stop,weights,resolutions):
    """No validity, screen or episode rejection: both domains are stored, not selected."""
    t=data['recording_time_us'];vl=data['validity_left'];vr=data['validity_right']
    left=np.column_stack([np.asarray(data['gaze_left_x_mm'],dtype=float)/geometry['tracking_width_mm'],1-np.asarray(data['gaze_left_y_mm'],dtype=float)/geometry['tracking_height_mm']])
    right=np.column_stack([np.asarray(data['gaze_right_x_mm'],dtype=float)/geometry['tracking_width_mm'],1-np.asarray(data['gaze_right_y_mm'],dtype=float)/geometry['tracking_height_mm']])
    projections={'left':left,'right':right,'both':(left+right)/2}
    pairs=sorted(set(zip(vl.tolist(),vr.tolist())))
    rows=[]
    for n in resolutions:
        edges=np.linspace(start,stop,n+1)
        for index,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
            # A predecessor can contribute forward across the bin edge.
            lo=max(0,int(np.searchsorted(t,a))-1);hi=int(np.searchsorted(t,b))
            local=slice(lo,hi);w=np.maximum(0,np.minimum(t[local]+weights[local],b)-np.maximum(t[local],a))
            for l,r in pairs:
                pair=(vl[local]==l)&(vr[local]==r)
                if not np.any(pair&(w>0)):continue
                for projection,xy in projections.items():
                    x=xy[local];screen=np.isfinite(x).all(axis=1)&(x>=0).all(axis=1)&(x<=1).all(axis=1)
                    for domain,m in [('all',pair),('on_display',pair&screen)]:
                        rows.append({'bins':n,'bin':index+1,'bin_duration_us':float(b-a),
                            'validity_left':int(l),'validity_right':int(r),'projection':projection,'domain':domain,
                            'source_overlap_rows':int((pair&(w>0)).sum()),
                            **moment_row(x,np.where(m,w,0))})
    return rows


def assemble(rows,bins,max_validity=None):
    """Analysis view only: choose validity/projection/domain from a complete ledger."""
    selected={i:[] for i in range(1,bins+1)}
    durations={r['bin']:r['bin_duration_us'] for r in rows if r['bins']==bins}
    for r in rows:
        if r['bins']!=bins:continue
        if max_validity is None:
            wanted='both';domain='all'
        else:
            left=r['validity_left']<=max_validity;right=r['validity_right']<=max_validity
            if not left and not right:continue
            wanted='both' if left and right else 'left' if left else 'right';domain='on_display'
        if r['projection']==wanted and r['domain']==domain:selected[r['bin']].append(r)
    result=[]
    for index,local in selected.items():
        weight=sum(r['weight_us'] for r in local)
        result.append({'bin':index,'rms':rms_from_moments(local),
                       'support_percent':100*weight/durations[index], 'weight_us':weight,
                       'duration_us':durations[index]})
    return result


def change(bins):
    n=len(bins);size=int(round(.3*n));early=bins[:size];late=bins[-size:]
    values=[r['rms'] for r in early+late]
    return float(np.mean(values[size:])-np.mean(values[:size])) if all(v is not None for v in values) else None
