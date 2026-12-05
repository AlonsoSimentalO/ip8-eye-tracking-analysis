"""Explicit dynamic polygon and observed-state measurements, without event detection."""
import numpy as np


def polygon_at(obj, times_us):
    times = np.asarray(times_us, dtype=float)
    frames = obj['keyframes']; knots = np.array([f['time_us'] for f in frames], float)
    vertices = np.array([f['vertices'] for f in frames], float)
    left = np.clip(np.searchsorted(knots, times, side='right')-1, 0, len(knots)-1)
    right = np.minimum(left+1, len(knots)-1)
    span = knots[right]-knots[left]
    fraction = np.divide(times-knots[left], span, out=np.zeros_like(times), where=span>0)
    fraction = np.clip(fraction, 0, 1)
    poly = vertices[left]+fraction[:,None,None]*(vertices[right]-vertices[left])
    active = np.array([f['active'] for f in frames], bool)[left] & (times>=knots[0])
    return poly, active


def contains(poly, xy):
    """Even-odd polygon membership, including boundaries within 1e-7 pixel."""
    xy = np.asarray(xy, float); x, y = xy[:,0,None], xy[:,1,None]
    a = poly; b = np.roll(poly,-1,axis=1)
    dx, dy = b[:,:,0]-a[:,:,0], b[:,:,1]-a[:,:,1]
    den = np.where(dy == 0, 1., dy)
    crossed = ((a[:,:,1]>y)!=(b[:,:,1]>y)) & (x < dx*(y-a[:,:,1])/den+a[:,:,0])
    inside = np.sum(crossed, axis=1)%2 == 1
    cross = (x-a[:,:,0])*dy-(y-a[:,:,1])*dx
    boundary = (abs(cross) <= 1e-7*np.maximum(1,np.hypot(dx,dy))) & (
        x>=np.minimum(a[:,:,0],b[:,:,0])-1e-7) & (x<=np.maximum(a[:,:,0],b[:,:,0])+1e-7) & (
        y>=np.minimum(a[:,:,1],b[:,:,1])-1e-7) & (y<=np.maximum(a[:,:,1],b[:,:,1])+1e-7)
    return (inside | boundary.any(axis=1)) & np.isfinite(xy).all(axis=1)


def visible(poly, rect):
    """Polygon/rectangle intersection, without treating bounding-box overlap as visibility."""
    x0,y0,x1,y1 = rect
    vertex = ((poly[:,:,0]>=x0)&(poly[:,:,0]<=x1)&(poly[:,:,1]>=y0)&(poly[:,:,1]<=y1)).any(axis=1)
    for corner in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]:
        vertex |= contains(poly,np.tile(corner,(len(poly),1)))
    # Liang-Barsky segment clipping handles thin crossings with no vertices/corners inside.
    a=poly; d=np.roll(poly,-1,axis=1)-a
    lo=np.zeros(a.shape[:2]); hi=np.ones_like(lo); ok=np.ones_like(lo,dtype=bool)
    for p,q in [(-d[:,:,0],a[:,:,0]-x0),(d[:,:,0],x1-a[:,:,0]),
                (-d[:,:,1],a[:,:,1]-y0),(d[:,:,1],y1-a[:,:,1])]:
        parallel=abs(p)<1e-12; ok &= ~(parallel & (q<0))
        r=np.divide(q,p,out=np.zeros_like(q),where=~parallel)
        lo=np.where(p<0,np.maximum(lo,r),lo); hi=np.where(p>0,np.minimum(hi,r),hi)
    return vertex | (ok & (lo<=hi)).any(axis=1)


def memberships(objects, times_us, xy, rect, movie_end_us):
    hit=np.zeros((len(times_us),len(objects)),bool); seen=np.zeros_like(hit); active=np.zeros_like(hit)
    within=(times_us>=0)&(times_us<movie_end_us)
    for j,obj in enumerate(objects):
        poly,on=polygon_at(obj,times_us); on &= within
        active[:,j]=on; seen[:,j]=on & visible(poly,rect)
        hit[:,j]=on & contains(poly,xy)
    return hit,seen,active


def states(hit, supported):
    """0 valid-other, positive object ID, -1 unknown gaze, -2 overlapping memberships."""
    count=hit.sum(axis=1); result=np.zeros(len(hit),np.int16)
    result[count==1]=hit[count==1].argmax(axis=1)+1
    result[count>1]=-2; result[~supported]=-1
    return result


def state_transitions(t, state, weights_us, minimum_ms):
    """Observed adjacent runs only; never bridge missing, overlap or brief visits."""
    if not len(t): return [],[]
    split=np.r_[True,(state[1:]!=state[:-1]) | (np.diff(t)>5000)]
    starts=np.flatnonzero(split); ends=np.r_[starts[1:],len(t)]
    runs=[{'start':int(a),'stop':int(b),'state':int(state[a]),
           'duration_ms':float(weights_us[a:b].sum()/1000),
           'left_censored':bool(a==0 or t[a]-t[a-1]>5000),
           'right_censored':bool(b==len(t) or (b<len(t) and t[b]-t[b-1]>5000))} for a,b in zip(starts,ends)]
    events=[]
    for a,b in zip(runs,runs[1:]):
        if a['state']<0 or b['state']<0 or a['duration_ms']<minimum_ms or b['duration_ms']<minimum_ms: continue
        if t[b['start']]-t[a['stop']-1]>5000: continue
        events.append({'time_us':int(t[b['start']]),'from_state':a['state'],'to_state':b['state'],
                       'direct_object_to_object':bool(a['state']>0 and b['state']>0)})
    return events,runs
