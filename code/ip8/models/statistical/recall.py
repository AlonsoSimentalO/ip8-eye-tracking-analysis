"""Bounded recall mean model with participant-aware uncertainty."""

import warnings

import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import t


def fractional_logit(x, y, groups, clustered):
    """Fit an unweighted fractional mean and estimate an empirical sandwich."""
    group_labels, index = np.unique(groups, return_inverse=True)
    n, p = x.shape
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always")
        model = sm.GLM(y, x, family=sm.families.Binomial()).fit(maxiter=100)
    beta = np.asarray(model.params)
    mu = expit(x @ beta)
    weights = mu * (1 - mu)
    fisher = x.T @ (weights[:, None] * x)
    condition = float(np.linalg.cond(fisher))
    diagnostics = {
        "converged": bool(model.converged),
        "iterations": int(model.fit_history["iteration"]),
        "fisher_condition": condition,
        "minimum_weight": float(weights.min()),
        "warnings": " | ".join(dict.fromkeys(str(w.message) for w in logs)),
    }
    if (not model.converged or logs or not np.isfinite(beta).all()
            or weights.min() < 1e-8 or condition > 1e7):
        return diagnostics, None
    bread = np.linalg.inv(fisher)
    leverage = weights * np.sum((x @ bread) * x, axis=1)
    diagnostics["max_leverage"] = float(leverage.max())
    if leverage.max() >= .98:
        return diagnostics, None
    scores = x * (y - mu)[:, None]
    influence_scores = np.zeros((len(group_labels), p))
    np.add.at(influence_scores, index, scores)
    if clustered:
        g = len(group_labels)
        correction = g / (g - 1) * (n - 1) / (n - p)
        adjusted = influence_scores * np.sqrt(correction)
        df = g - 1
    else:
        if len(group_labels) != n:
            raise ValueError("AOI HC3 requires one row per participant")
        adjusted = scores / (1 - leverage[:, None])
        df = n - p
    covariance = bread @ (adjusted.T @ adjusted) @ bread
    if not np.isfinite(covariance).all():
        return diagnostics, None
    return diagnostics, (beta, mu, covariance, df, influence_scores @ bread)


def interval(effect, gradient, cov, df):
    variance = float(gradient @ cov @ gradient)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Undefined contrast uncertainty")
    se = np.sqrt(variance)
    margin = t.ppf(.975, df) * se
    return {"effect": effect, "se": se, "lower_95": effect - margin,
            "upper_95": effect + margin, "p_value": 2 * t.sf(abs(effect / se), df)}


def fraction_effect(x, result, term, scale):
    """Average local marginal change for a one-unit predictor increment."""
    beta, mu, covariance, df, influence = result
    weight = mu * (1 - mu)
    effect = scale * beta[term] * weight.mean()
    gradient = scale * beta[term] * ((weight * (1 - 2 * mu)) @ x) / len(x)
    gradient[term] += scale * weight.mean()
    summary = interval(effect, gradient, covariance, df)
    # First-order deletion approximation with the observed standardization set fixed.
    summary["max_first_order_deletion_change"] = float(np.max(np.abs(influence @ gradient)))
    return summary
