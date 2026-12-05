"""Repeated-observation association models with explicit numerical diagnostics."""
import warnings
import numpy as np
from scipy.stats import norm, t
import statsmodels.api as sm


BASE = ['Intercept', 'Older', 'Mixed', 'Realistic', 'Route_P2', 'Part2']
ABILITY = ['MRT_z', 'VSM_z']
QUALITY = ['Support_between_10pp', 'Support_within_10pp']


def design(data, model):
    """Fixed design with Younger/Abstract/P1/Part1 reference categories."""
    names = list(BASE)
    if model != 'M1_design':
        names += ABILITY
    if model not in ['M1_design', 'M2_abilities']:
        names += QUALITY
    if model == 'M4_age_MRT': names += ['Older_x_MRT']
    if model == 'M5_age_VSM': names += ['Older_x_VSM']
    if model == 'M6_age_rendering': names += ['Older_x_Mixed', 'Older_x_Realistic']
    values = {'Intercept': np.ones(len(data)),
              'Older': np.array([r['age_group'] == 'Older' for r in data], dtype=float),
              'Mixed': np.array([r['condition'] == 'M' for r in data], dtype=float),
              'Realistic': np.array([r['condition'] == 'R' for r in data], dtype=float),
              'Route_P2': np.array([r['route'] == 'P2' for r in data], dtype=float),
              'Part2': np.array([r['phase'] == 'Part2' for r in data], dtype=float)}
    for term in ABILITY + QUALITY:
        values[term] = np.array([r[term] for r in data], dtype=float)
    for term in ['MRT', 'VSM', 'Mixed', 'Realistic']:
        source = term + '_z' if term in ['MRT', 'VSM'] else term
        values['Older_x_' + term] = values['Older'] * values[source]
    # The omitted column is structurally zero in the no-Realistic diagnostic.
    if model == 'S_no_realistic_M3': names.remove('Realistic')
    return np.column_stack([values[n] for n in names]), names


def collinearity(x, names):
    records = []
    for j in range(1, x.shape[1]):
        y = x[:, j]; other = np.delete(x, j, axis=1)
        error = y - other @ np.linalg.lstsq(other, y, rcond=None)[0]
        total = np.sum((y - y.mean())**2)
        vif = total / np.sum(error**2) if total > 0 and np.sum(error**2) > 1e-20 else None
        records.append({'term': names[j], 'VIF': float(vif) if vif is not None else None,
                        'VIF_above_10': bool(vif is None or vif > 10)})
    return records


def gls_equations(x, y, groups, residual_variance, intercept_variance):
    """Exact inverse of each sigma^2 I + tau^2 11' block; no dense n-by-n matrix."""
    a = np.zeros((x.shape[1], x.shape[1])); b = np.zeros(x.shape[1])
    for g in np.unique(groups):
        xi = x[groups == g]; yi = y[groups == g]
        factor = intercept_variance / (residual_variance + len(yi)*intercept_variance)
        vx = (xi - factor*xi.sum(axis=0)) / residual_variance
        vy = (yi - factor*yi.sum()) / residual_variance
        a += xi.T @ vx; b += xi.T @ vy
    return a, b


def cluster_ols(x, y, groups):
    """OLS point estimates, participant-cluster CR1 covariance and G-1 t reference."""
    fit = sm.OLS(y, x).fit()
    robust = fit.get_robustcov_results(cov_type='cluster', groups=groups,
                                     use_correction=True, df_correction=True, use_t=True)
    return {'beta': np.asarray(robust.params), 'cov': np.asarray(robust.cov_params()),
            'critical': float(t.ppf(.975, len(np.unique(groups))-1)),
            'marginal': np.asarray(fit.fittedvalues), 'conditional': np.asarray(fit.fittedvalues),
            'residual': np.asarray(fit.resid), 'random': {}, 'residual_variance': float(fit.scale),
            'intercept_variance': 0., 'icc': None, 'method': 'OLS_cluster_CR1_t_Gminus1',
            'converged': True, 'valid_covariance': bool(np.linalg.eigvalsh(robust.cov_params()).min() > 0)}


def fit_association(x, y, groups, cfg):
    """Try a fixed optimizer sequence; preserve every warning and fallback decision."""
    attempts = []
    if np.linalg.matrix_rank(x) != x.shape[1]:
        return None, [{'status': 'rank_deficient', 'rank': int(np.linalg.matrix_rank(x))}]
    for optimizer in cfg['optimizers']:
        recorded = []
        try:
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter('always')
                # Scaling avoids an absolute small-variance warning driven solely by feature units.
                fit = sm.MixedLM(y*100, x, groups=groups).fit(
                    reml=True, method=optimizer, maxiter=cfg['maximum_iterations'], disp=False)
            beta = np.asarray(fit.fe_params)/100
            cov = np.asarray(fit.cov_params())[:x.shape[1], :x.shape[1]]/10000
            tau = float(np.asarray(fit.cov_re)[0, 0])/10000
            sigma = float(fit.scale)/10000
            icc = tau/(tau+sigma)
            hessian, singular = fit.model.hessian(fit.params_object)
            negative_hessian = bool(np.linalg.eigvalsh(-hessian).min() > 0)
            valid = bool(np.isfinite(beta).all() and np.isfinite(cov).all()
                         and np.linalg.eigvalsh(cov).min() > 0)
            usable = bool(fit.converged and valid and not singular and negative_hessian
                          and icc > cfg['boundary_icc'])
            attempts.append({'optimizer': optimizer, 'converged': bool(fit.converged),
                             'valid_covariance': valid, 'icc': icc,
                             'negative_hessian_positive_definite': negative_hessian,
                             'hessian_singular': bool(singular), 'usable': usable,
                             'warnings': [str(w.message) for w in recorded]})
            if usable:
                marginal = x @ beta
                random = {str(g): float(np.asarray(value)[0])/100 for g, value in fit.random_effects.items()}
                conditional = marginal + np.array([random[str(g)] for g in groups])
                return {'beta': beta, 'cov': cov, 'critical': float(norm.ppf(.975)),
                        'marginal': marginal, 'conditional': conditional,
                        'residual': y-conditional, 'random': random,
                        'residual_variance': sigma, 'intercept_variance': tau, 'icc': icc,
                        'method': 'MixedLM_REML_random_intercept_Wald_normal',
                        'converged': True, 'valid_covariance': valid,
                        'log_likelihood_reml_scaled_y': float(fit.llf)}, attempts
        except Exception as exc:
            attempts.append({'optimizer': optimizer, 'error': type(exc).__name__ + ': ' + str(exc),
                             'usable': False, 'warnings': [str(w.message) for w in recorded]})
    fallback = cluster_ols(x, y, groups)
    attempts.append({'optimizer': 'declared_cluster_OLS_fallback',
                     'usable': fallback['valid_covariance'], 'reason': 'No numerically adequate interior random-intercept fit'})
    return fallback if fallback['valid_covariance'] else None, attempts


def estimates(fit, names):
    result = []
    for j, name in enumerate(names):
        vector = np.zeros(len(names)); vector[j] = 1
        result.append(contrast(fit, vector, name))
    return result


def contrast(fit, vector, name):
    estimate = float(vector @ fit['beta']); se = float(np.sqrt(max(0, vector @ fit['cov'] @ vector)))
    return {'term': name, 'estimate': estimate, 'standard_error': se,
            'lower_95': estimate-fit['critical']*se, 'upper_95': estimate+fit['critical']*se,
            'estimator': fit['method']}


def influence(fit, x, y, groups, names):
    """Delete each participant, holding fitted variance components fixed; never exclude."""
    output = []
    sigma = fit['residual_variance']; tau = fit['intercept_variance']
    se = np.sqrt(np.diag(fit['cov']))
    for g in np.unique(groups):
        mask = groups != g
        a, b = gls_equations(x[mask], y[mask], groups[mask], sigma, tau)
        if np.linalg.matrix_rank(a) < len(names):
            output.append({'participant': str(g), 'term': 'ALL', 'status': 'rank_deficient_after_deletion',
                           'estimate_deleted': None, 'change_in_full_SE': None}); continue
        beta = np.linalg.solve(a, b)
        for j, name in enumerate(names):
            output.append({'participant': str(g), 'term': name, 'status': 'conditional_fixed_variance_GLS',
                           'estimate_deleted': float(beta[j]),
                           'change_in_full_SE': float((beta[j]-fit['beta'][j])/se[j])})
    return output
