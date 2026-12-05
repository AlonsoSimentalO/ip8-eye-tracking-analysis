"""Small, explicit screen-coordinate representations and temporal support."""
import numpy as np


def fuse(data, geometry, max_validity=0, eye='both'):
    coords = []; masks = []
    w = float(geometry['tracking_width_mm']); h = float(geometry['tracking_height_mm'])
    if w <= 0 or h <= 0: raise ValueError('Invalid tracking geometry')
    for side in ['left', 'right']:
        x = np.asarray(data['gaze_'+side+'_x_mm'], dtype=float)/w
        y = 1-np.asarray(data['gaze_'+side+'_y_mm'], dtype=float)/h
        ok = (data['validity_'+side] <= max_validity) & np.isfinite(x) & np.isfinite(y)
        if eye != 'both' and side != eye: ok = np.zeros(len(x), dtype=bool)
        coords.append(np.column_stack([x,y])); masks.append(ok)
    count = masks[0].astype(int)+masks[1].astype(int)
    xy = (np.where(masks[0][:,None],coords[0],0)+np.where(masks[1][:,None],coords[1],0))/np.maximum(count,1)[:,None]
    valid = count > 0; xy[~valid] = np.nan
    screen = valid & (xy[:,0]>=0) & (xy[:,0]<=1) & (xy[:,1]>=0) & (xy[:,1]<=1)
    any_eye_screen = np.zeros(len(xy),dtype=bool)
    for c,m in zip(coords,masks): any_eye_screen |= m & (c[:,0]>=0) & (c[:,0]<=1) & (c[:,1]>=0) & (c[:,1]<=1)
    return xy, valid, screen, masks[0].astype('uint8')+2*masks[1].astype('uint8'), any_eye_screen


def support_weights(t, start, stop, gap_limit=5000):
    t = np.asarray(t,dtype=np.int64)
    if not len(t) or np.any(np.diff(t)<=0) or t[0]<start or t[-1]>=stop: raise ValueError('Invalid interval clock')
    dt = np.diff(t); period = float(np.median(dt)) if len(dt) else 1e6/300
    if period > gap_limit: raise ValueError('Native period exceeds gap policy')
    forward = np.r_[dt,period].astype(float)
    forward[forward>gap_limit] = period
    weights = np.minimum(forward,stop-t)
    if np.sum(weights)>stop-start+1e-6: raise ValueError('Support exceeds interval')
    return weights, period


def spatial_values(xy, mask, weights, grid=4):
    x = xy[mask]; w = np.asarray(weights,dtype=float)[mask]
    positive = w>0; x=x[positive]; w=w[positive]
    if not len(x): return {'rms_spatial_dispersion':None,'normalized_grid_entropy':None}
    if np.any(x<0) or np.any(x>1): raise ValueError('Features require on-display coordinates')
    center = np.average(x,axis=0,weights=w)
    rms = float(np.sqrt(np.average(np.sum((x-center)**2,axis=1),weights=w)))
    cell = np.minimum((x*grid).astype(int),grid-1)
    counts = np.bincount(cell[:,1]*grid+cell[:,0],weights=w,minlength=grid*grid)
    p = counts[counts>0]/w.sum(); entropy=float(-np.sum(p*np.log2(p))/np.log2(grid*grid))
    if rms>np.sqrt(.5)+1e-10 or not -1e-10<=entropy<=1+1e-10: raise ValueError('Feature bounds violated')
    return {'rms_spatial_dispersion':rms,'normalized_grid_entropy':entropy}


def temporal_support(t, weights, mask, start, stop, bins=10):
    starts=t[mask].astype(float); ends=starts+weights[mask]
    if len(starts): longest=max(starts[0]-start,stop-ends[-1],float(np.max(starts[1:]-ends[:-1])) if len(starts)>1 else 0)
    else: longest=stop-start
    edges=np.linspace(start,stop,bins+1); values=[]
    for a,b in zip(edges[:-1],edges[1:]):values.append(float(np.maximum(0,np.minimum(ends,b)-np.maximum(starts,a)).sum()/(b-a)))
    if abs(sum(v*(stop-start)/bins for v in values)-weights[mask].sum())>1e-5:raise ValueError('Temporal support bins do not reconcile')
    return values,float(longest/1e6)
