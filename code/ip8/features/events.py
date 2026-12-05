"""Explicit validation detectors; no claim of exact historical Tobii reproduction."""
import warnings
import logging
import numpy as np
from scipy.ndimage import median_filter


def spans(mask):
    """Half-open runs of true values."""
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def continuity(t,mask,eye_mask,gap_us=5000):
    """Never join across unavailable gaze, source gaps or eye-selection switches."""
    starts=mask.copy()
    starts[1:] &= (~mask[:-1]) | (np.diff(t)>gap_us) | (eye_mask[1:]!=eye_mask[:-1])
    labels=np.cumsum(starts);labels[~mask]=0
    result=[]
    for a,b in spans(mask):
        cut=np.r_[a,np.flatnonzero(labels[a+1:b]!=labels[a:b-1])+a+1,b]
        result.extend(zip(cut[:-1],cut[1:]))
    return result


def projection(data,geometry,max_validity):
    """Use candidate native eye positions only in the technical-validation derivative."""
    from ip8.features.spatial import fuse
    xy,_,screen,eye_mask,_=fuse(data,geometry,max_validity)
    eyes=np.asarray(data['candidate_eye_positions'],float).reshape(-1,2,3)
    left=(eye_mask&1)>0;right=(eye_mask&2)>0
    count=left.astype(int)+right.astype(int)
    eye=(np.where(left[:,None],eyes[:,0],0)+np.where(right[:,None],eyes[:,1],0))/np.maximum(count,1)[:,None]
    good=screen & np.isfinite(eye).all(axis=1) & (eye[:,2]>100) & (eye[:,2]<10000)
    gaze=np.column_stack([xy[:,0]*geometry['tracking_width_mm'],(1-xy[:,1])*geometry['tracking_height_mm'],np.zeros(len(xy))])
    return gaze,eye,good,eye_mask,xy


def angle(a,b):
    an=np.linalg.norm(a,axis=-1);bn=np.linalg.norm(b,axis=-1)
    denominator=an*bn
    cosine=np.divide(np.sum(a*b,axis=-1),denominator,
                     out=np.full_like(denominator,np.nan,dtype=float),where=denominator>0)
    return np.degrees(np.arccos(np.clip(cosine,-1,1)))


def runs_of_labels(labels,t):
    edges=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
    return [(int(a),int(b),int(labels[a])) for a,b in zip(edges[:-1],edges[1:]) if labels[a]>0]


def classify(t,gaze,eye,mask,eye_mask,kind='ivt',threshold=30.,window_us=20000,min_fix_ms=60.,merge=True,gap_us=5000):
    """Conservative no-interpolation detector with I-VT, I-DT and REMoDNaV baselines.

    REMoDNaV receives tangent-plane angular coordinates with px2deg=1. It is an
    approximation to its constant angular pixel model, not Tobii filter emulation.
    """
    labels=np.zeros(len(t),np.int8);velocity=np.full(len(t),np.nan);logs=[]
    segments=continuity(t,mask,eye_mask,gap_us)
    for a,b in segments:
        n=b-a
        if n<5:continue
        local=t[a:b];p=gaze[a:b].copy();e=eye[a:b]
        p=median_filter(p,size=(3,1),mode='nearest')
        reference=np.median(e,axis=0)
        rays=p-reference
        angular=np.degrees(np.arctan2(rays[:,:2],abs(reference[2])))
        if kind=='remodnav':
            if local[-1]-local[0]<200000:continue
            import remodnav
            record=np.empty(n,dtype=[('x','f8'),('y','f8')]).view(np.recarray)
            record.x=angular[:,0];record.y=angular[:,1]
            rate=1e6/float(np.median(np.diff(local)))
            logger=logging.getLogger('remodnav');old_level=logger.level;logger.setLevel(logging.ERROR)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    clf=remodnav.EyegazeClassifier(1.,rate)
                    processed=clf.preproc(record,dilate_nan=0.)
                    events=clf(processed)
                logs.extend(str(w.message) for w in caught)
                for ev in events:
                    start=max(0,int(round(ev['start_time']*rate)));stop=min(n,int(round(ev['end_time']*rate)))
                    code=1 if ev['label']=='FIXA' else 2 if ev['label'] in ['SACC','ISAC'] else 3 if ev['label']=='PURS' else 0
                    labels[a+start:a+stop]=code
            except Exception as exc:logs.append(type(exc).__name__+': '+str(exc))
            finally:logger.setLevel(old_level)
            continue
        current=np.zeros(n,np.int8)
        if kind=='idt':
            i=1
            while i<n-1:
                j=int(np.searchsorted(local,local[i]+100000))
                if j>=n:break
                spread=np.ptp(angular[i:j+1],axis=0).sum()
                if spread>threshold:i+=1;continue
                while j+1<n and np.ptp(angular[i:j+2],axis=0).sum()<=threshold:j+=1
                current[i:j+1]=1;i=j+1
            # Complement is unclassified, not automatically asserted to be a saccade.
        else:
            l=np.searchsorted(local,local-window_us/2,side='left');r=np.searchsorted(local,local+window_us/2,side='right')-1
            complete=(local-window_us/2>=local[0])&(local+window_us/2<=local[-1])&(r>l)
            v=angle(rays[l],rays[r])/np.maximum((local[r]-local[l])/1e6,1e-9)
            complete &= np.isfinite(v)
            complete[[0,-1]]=False
            velocity[a:b]=np.where(complete,v,np.nan)
            current[complete]=np.where(v[complete]<threshold,1,2)
            if merge:
                fix=spans(current==1)
                if fix:
                    pa,pb=fix[0]
                    for ca,cb in fix[1:]:
                        gap=(local[ca]-local[pb-1])/1000
                        if gap<=75 and angle(np.mean(p[pa:pb],axis=0)-reference,np.mean(p[ca:cb],axis=0)-reference)<=.5:
                            current[pb:ca]=1;pb=cb
                        else:pa,pb=ca,cb
            for fa,fb in spans(current==1):
                if (local[fb-1]-local[fa])/1000 < min_fix_ms:current[fa:fb]=0
        labels[a:b]=current
    # Event IDs must also break at eye switches even when the class stays identical.
    events=[]
    for a,b in segments:
        for i,j,code in runs_of_labels(labels[a:b],t[a:b]):
            i+=a;j+=a
            events.append({'start':i,'stop':j,'type':code,'duration_ms':float((t[j-1]-t[i])/1000),
                           'censored':bool(i<=a+4 or j>=b-4),
                           'amplitude_normalized':None})
    return labels,events,velocity,logs
