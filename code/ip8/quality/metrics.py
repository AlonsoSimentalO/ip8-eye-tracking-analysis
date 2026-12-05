"""Pure verified numerical functions extracted from frozen Tobias F.
No study paths, file I/O or legacy imports. Historical source remains immutable.
"""
import collections
import math
import numpy as np

COUNTS = ['samples','left_code0','right_code0','any_code0','both_code0','left_only','right_only','no_code0',
          'neither_eye_found','uncertain_pair','sensitivity_code01','export_compatible',
          'left_on_display','right_on_display','any_on_display','left_off_display','right_off_display',
          'pupil_left_available','pupil_right_available','pupil_left_nonpositive_code0','pupil_right_nonpositive_code0',
          'pupil_left_below1','pupil_right_below1','pupil_left_above10','pupil_right_above10','extreme_normalized_gaze']

VARIABLES = ['pupil_left_mm','pupil_right_mm','binocular_disparity_px','fused_x_norm','fused_y_norm']

EDGES = {'pupil_left_mm':np.linspace(0,15,1501),'pupil_right_mm':np.linspace(0,15,1501),
         'binocular_disparity_px':np.linspace(0,500,501),'fused_x_norm':np.linspace(-1,2,601),'fused_y_norm':np.linspace(-1,2,601)}

def runs(mask, times, period):
    changes=np.diff(np.concatenate(([False],mask,[False])).astype(np.int8))
    starts=np.flatnonzero(changes==1);stops=np.flatnonzero(changes==-1)
    return (times[stops-1]-times[starts]+period)/1e6

def numeric(a):
    a=a[np.isfinite(a)].astype(np.float64)
    if not len(a): return {'n':0,'mean':None,'sd':None,'min':None,'max':None,**{q:None for q in ['p01','p25','p50','p75','p99']}}
    q=np.quantile(a,[.01,.25,.5,.75,.99])
    return {'n':len(a),'mean':float(a.mean()),'sd':float(a.std()),'min':float(a.min()),'max':float(a.max()),
            **dict(zip(['p01','p25','p50','p75','p99'],map(float,q)))}

def rates(row):
    n=row['samples']
    for k in ['left_code0','right_code0','any_code0','both_code0','no_code0','neither_eye_found','uncertain_pair',
              'sensitivity_code01','export_compatible','any_on_display','pupil_left_available','pupil_right_available']:
        row[k+'_percent']=100*row[k]/n if n else None
    row['left_off_display_percent_of_eligible']=100*row['left_off_display']/row['left_code0'] if row['left_code0'] else None
    row['right_off_display_percent_of_eligible']=100*row['right_off_display']/row['right_code0'] if row['right_code0'] else None
    return row

def states(data, record):
    vl=data['validity_left'];vr=data['validity_right']; lx=data['gaze_left_x_mm'];ly=data['gaze_left_y_mm']
    rx=data['gaze_right_x_mm'];ry=data['gaze_right_y_mm'];pl=data['pupil_left_mm'];pr=data['pupil_right_mm']
    lf=np.isfinite(lx)&np.isfinite(ly);rf=np.isfinite(rx)&np.isfinite(ry)
    l=(vl==0)&lf;r=(vr==0)&rf;any0=l|r;both=l&r
    lxnorm=lx/record['tracking_width_mm'];lynorm=1-ly/record['tracking_height_mm']
    rxnorm=rx/record['tracking_width_mm'];rynorm=1-ry/record['tracking_height_mm']
    lon=l&(lxnorm>=0)&(lxnorm<=1)&(lynorm>=0)&(lynorm<=1)
    ron=r&(rxnorm>=0)&(rxnorm<=1)&(rynorm>=0)&(rynorm<=1)
    lp=(vl==0)&np.isfinite(pl)&(pl>0);rp=(vr==0)&np.isfinite(pr)&(pr>0)
    masks={'left_code0':l,'right_code0':r,'any_code0':any0,'both_code0':both,'left_only':l&~r,'right_only':r&~l,'no_code0':~any0,
           'neither_eye_found':(vl==4)&(vr==4),'uncertain_pair':((vl==1)&(vr==3))|((vl==3)&(vr==1))|((vl==2)&(vr==2)),
           'sensitivity_code01':((vl<=1)&lf)|((vr<=1)&rf),'export_compatible':((vl<4)&lf)|((vr<4)&rf),
           'left_on_display':lon,'right_on_display':ron,'any_on_display':lon|ron,'left_off_display':l&~lon,'right_off_display':r&~ron,
           'pupil_left_available':lp,'pupil_right_available':rp,
           'pupil_left_nonpositive_code0':(vl==0)&np.isfinite(pl)&(pl<=0),'pupil_right_nonpositive_code0':(vr==0)&np.isfinite(pr)&(pr<=0),
           'pupil_left_below1':lp&(pl<1),'pupil_right_below1':rp&(pr<1),'pupil_left_above10':lp&(pl>10),'pupil_right_above10':rp&(pr>10),
           'extreme_normalized_gaze':(l&((lxnorm < -1)|(lxnorm>2)|(lynorm < -1)|(lynorm>2)))|(r&((rxnorm < -1)|(rxnorm>2)|(rynorm < -1)|(rynorm>2)))}
    fx=np.where(both,(lxnorm+rxnorm)/2,np.where(l,lxnorm,np.where(r,rxnorm,np.nan)))
    fy=np.where(both,(lynorm+rynorm)/2,np.where(l,lynorm,np.where(r,rynorm,np.nan)))
    disparity=np.where(both,np.hypot((lxnorm-rxnorm)*record['display_width_px'],(lynorm-rynorm)*record['display_height_px']),np.nan)
    values={'pupil_left_mm':np.where(lp,pl,np.nan),'pupil_right_mm':np.where(rp,pr,np.nan),
            'binocular_disparity_px':disparity,'fused_x_norm':fx,'fused_y_norm':fy}
    return masks,values

def count_summary(masks, select):
    n=select.stop-select.start if isinstance(select,slice) else int(select.sum())
    return {'samples':n,**{k:int(v[select].sum()) for k,v in masks.items()}}

def detail(masks, values, select, times, period):
    result=rates(count_summary(masks,select))
    for key,a in values.items():
        for stat,v in numeric(a[select]).items(): result[key+'_'+stat]=v
    durations=runs(select&masks['no_code0'],times,period)
    result.update(no_code0_runs=len(durations),longest_no_code0_run_s=float(durations.max()) if len(durations) else 0,
                  no_code0_runs_ge_100ms=int((durations>=.1).sum()),no_code0_runs_ge_500ms=int((durations>=.5).sum()),
                  no_code0_runs_ge_1s=int((durations>=1).sum()),no_code0_runs_ge_5s=int((durations>=5).sum()))
    return result

def pool_update(pool, key, masks, values, select):
    row=pool.setdefault(key,{'counts':collections.Counter(),'numeric':{},'spatial':np.zeros((50,80),dtype=np.int64)})
    row['counts'].update(count_summary(masks,select))
    for var,a in values.items():
        v=a[select];v=v[np.isfinite(v)].astype(np.float64);edges=EDGES[var]
        s=row['numeric'].setdefault(var,{'n':0,'sum':0.,'sumsq':0.,'min':None,'max':None,'hist':np.zeros(len(edges)-1,dtype=np.int64),'under':0,'over':0})
        if not len(v):continue
        s['n']+=len(v);s['sum']+=float(v.sum());s['sumsq']+=float(np.square(v).sum())
        s['min']=float(v.min()) if s['min'] is None else min(s['min'],float(v.min()))
        s['max']=float(v.max()) if s['max'] is None else max(s['max'],float(v.max()))
        s['hist']+=np.histogram(v,bins=edges)[0];s['under']+=int((v<edges[0]).sum());s['over']+=int((v>edges[-1]).sum())
    x=values['fused_x_norm'][select];y=values['fused_y_norm'][select]
    ok=np.isfinite(x)&np.isfinite(y)&(x>=0)&(x<=1)&(y>=0)&(y<=1)
    row['spatial']+=np.histogram2d(y[ok],x[ok],bins=[np.linspace(0,1,51),np.linspace(0,1,81)])[0].astype(np.int64)

def histogram_quantile(s, edges, q):
    if not s['n']: return None
    weights=np.concatenate(([s['under']],s['hist'],[s['over']]))
    cumulative=np.cumsum(weights);rank=q*(s['n']-1)
    def at(i):
        cell=int(np.searchsorted(cumulative,i,side='right'))
        return None if cell==0 or cell==len(weights)-1 else float((edges[cell-1]+edges[cell])/2)
    lo=at(math.floor(rank));hi=at(math.ceil(rank))
    return None if lo is None or hi is None else lo+(hi-lo)*(rank-math.floor(rank))


def distribution(counter, quantiles=(.01, .05, .25, .5, .75, .95, .99)):
    """Exact NumPy-style linear quantiles from a value->count histogram."""
    if not counter or not sum(counter.values()):
        return {'n': 0}
    keys = np.array(sorted(counter), dtype=np.float64)
    counts = np.array([counter[k] for k in sorted(counter)], dtype=np.int64)
    cum = counts.cumsum()
    n = int(cum[-1])
    result = {'n': n, 'min': float(keys[0]), 'max': float(keys[-1])}
    for q in quantiles:
        rank = (n - 1) * q
        lo, hi = int(np.floor(rank)), int(np.ceil(rank))
        a, b = keys[np.searchsorted(cum, [lo, hi], side='right')]
        result[f'p{int(q * 100):02d}'] = float(a + (b - a) * (rank - lo))
    return result


class Runs:
    """Consecutive unavailable source rows, with continuity across Arrow batches."""
    def __init__(self):
        self.open = None
        self.runs = []

    def update(self, bad, times):
        if not len(bad):
            return
        edges = np.diff(np.r_[False, bad, False].astype(np.int8))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if self.open is not None and not bad[0]:
            self.runs.append(self.open)
            self.open = None
        for i, (start, stop) in enumerate(zip(starts, stops)):
            item = [int(stop - start), int(times[start]), int(times[stop - 1])]
            if i == 0 and start == 0 and self.open is not None:
                item[0] += self.open[0]
                item[1] = self.open[1]
                self.open = None
            if stop == len(bad):
                self.open = item
            else:
                self.runs.append(item)

    def finish(self, period):
        if self.open is not None:
            self.runs.append(self.open)
            self.open = None
        # Integer half-microseconds allow an exactly .5-us median period.
        durations = collections.Counter(round(2 * (max(0, b - a) + period)) for _, a, b in self.runs)
        lengths = collections.Counter(n for n, _, _ in self.runs)
        return {'runs': len(self.runs), 'samples': sum(n for n, _, _ in self.runs),
            'length_distribution': distribution(lengths),
            'duration_us_distribution': {k: (v / 2 if k not in ('n',) else v) for k, v in distribution(durations).items()},
            'duration_half_us_hist': dict(durations)}
