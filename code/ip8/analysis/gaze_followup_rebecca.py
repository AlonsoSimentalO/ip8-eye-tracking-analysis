"""Trial-level discrimination and response-bias follow-up on matched routes."""

import numpy as np
import pandas as pd
from scipy.special import ndtr
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from ip8.analysis.rebecca_rq3_age import AGE
from ip8.analysis.rebecca_rq3_phase3 import design
from ip8.analysis.rebecca_rq3_recognition import link_trials
from ip8.models.statistical.association import collinearity
from ip8.models.statistical.recall import interval


def run(reader, source):
    prepared = reader('rebecca_prepared','route_features.parquet')
    ledger = reader('stage_b','rebecca_analytical_ledger.parquet')
    cols = ['segment_id','policy','rms_spatial_dispersion','normalized_grid_entropy','eligible']
    registry = ledger.rename(columns={'media_interval_id':'segment_id','person_alias':'study_alias',
                                      'condition':'condition_code','route':'route_number'})
    data = registry.merge(prepared[cols],on=['segment_id','policy'],validate='one_to_one')
    if len(data)!=472:
        raise ValueError('Incomplete route eligibility registry')
    trials, _ = link_trials(source,reader('rebecca_prepared','route_outcomes.parquet'))
    trials = trials[trials.has_gaze & ~trials.timeout][['segment_id','foil','answer_code']]
    trials = trials.rename(columns={'answer_code':'answer'})
    results, diagnostics = [], []
    for policy, view in data.groupby('policy'):
        eligible = view[view.eligible & view.amplitude_eligible]
        for spatial, step, label in [('rms_spatial_dispersion',.05,'Global RMS'),
                                     ('normalized_grid_entropy',.10,'Grid Entropy sensitivity')]:
            for spec in ('joint','within_between'):
                route = eligible.copy()
                features = []
                for key, name, increment in [(spatial,'spatial',step),('median_amplitude_deg','amplitude',1.)]:
                    value = (route[key]-route[key].mean())/increment
                    if spec=='within_between':
                        mean = value.groupby(route.study_alias).transform('mean')
                        route[name+'_between'],route[name+'_within'] = mean,value-mean
                        features.extend([name+'_between',name+'_within'])
                    else:
                        route[name]=value
                        features.append(name)
                for model in (('covariates','spatial_only','amplitude_only','joint') if spec=='joint' else ('joint',)):
                    active = features
                    if model=='covariates':
                        active = []
                    elif model.endswith('_only'):
                        active = [model.removesuffix('_only')]
                    s = trials.merge(route,on='segment_id',validate='many_to_one')
                    s['original'] = np.where(s.foil,-.5,.5)
                    yes = s.answer.eq(0).astype(int)
                    x = design(s)
                    x[AGE] = (s.age_years-25)/5
                    x['original'] = s.original
                    for name in active:
                        x[name] = s[name]
                        x['sensitivity_'+name] = s[name]*s.original
                    matrix = x.to_numpy(float)
                    if np.linalg.matrix_rank(matrix)!=matrix.shape[1]:
                        raise ValueError('Recognition sensitivity design lost rank')
                    fitted = sm.GLM(yes,matrix,family=sm.families.Binomial(sm.families.links.Probit())).fit(
                        cov_type='cluster',cov_kwds={'groups':s.study_alias.to_numpy(),'use_correction':True})
                    if not fitted.converged or not np.isfinite(np.asarray(fitted.cov_params())).all():
                        raise ValueError('Recognition discrimination fit failed')
                    n = s.study_alias.nunique()
                    meta = dict(policy=policy,spatial_feature=label,specification=spec,model=model,
                                people=n,routes=s.segment_id.nunique(),trials=len(s))
                    diagnostics.append({**meta,'observed_hit_rate':yes[~s.foil].mean(),'observed_false_alarm':yes[s.foil].mean(),
                                        'max_vif':max(v['VIF'] for v in collinearity(matrix,x.columns)),
                                        'max_leverage':float(fitted.get_hat_matrix_diag().max()),
                                        'min_fitted':float(fitted.fittedvalues.min()),'max_fitted':float(fitted.fittedvalues.max())})
                    for name in active:
                        for term, direction in [(name,'criterion'),('sensitivity_'+name,'discrimination')]:
                            i = x.columns.get_loc(term)
                            gradient = np.eye(x.shape[1])[i]
                            if direction=='criterion':
                                gradient *= -1
                            estimate = interval(gradient@fitted.params,gradient,fitted.cov_params(),n-1)
                            results.append({**meta,'feature':name,'effect_type':direction,
                                            'spatial_amplitude_route_correlation':eligible[spatial].corr(eligible.median_amplitude_deg),
                                            **estimate})
                        # Derivatives on the probability scale, averaged over common design rows.
                        for original in (.5,-.5):
                            other = x.copy()
                            other['original'] = original
                            for key in active:
                                other['sensitivity_'+key] = other[key]*original
                            a = other.to_numpy(float)
                            eta = a@fitted.params
                            density = np.exp(-.5*eta**2)/np.sqrt(2*np.pi)
                            v = np.eye(x.shape[1])[x.columns.get_loc(name)]
                            v += original*np.eye(x.shape[1])[x.columns.get_loc('sensitivity_'+name)]
                            b = v@fitted.params
                            effect = 100*b*density.mean()
                            gradient = 100*(v*density.mean() - b*((eta*density)@a)/len(a))
                            estimate = interval(effect,gradient,fitted.cov_params(),n-1)
                            results.append({**meta,'feature':name,'effect_type':'hit_pp' if original>0 else 'false_alarm_pp',
                                            'standardized_response_probability':ndtr(eta).mean(),**estimate})
    out = pd.DataFrame(results)
    primary = out.query('policy == "Strict" and spatial_feature == "Global RMS" and specification == "joint" and model == "joint"')
    mask = primary[primary.effect_type.isin(['criterion','discrimination'])]
    out.loc[mask.index,'holm_p'] = multipletests(mask.p_value,method='holm')[1]
    return out,pd.DataFrame(diagnostics)
