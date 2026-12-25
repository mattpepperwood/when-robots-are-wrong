"""Failure rate from few real trials and many simulated ones (chapter 4).

y      : (..., n) outcomes of real trials
f      : (..., n) simulator's prediction for the same n trials, any numbers
f_many : (..., N) simulator's prediction for N further trials, or its mean and variance as a pair
combine: estimate, half-width and weight. weight None = estimated from the data (PPI++ style), 1 = plain PPI, 0 = real only
"""
import numpy as np
from scipy import stats


def combine(y, f, f_many, N=None, weight=None, alpha=.05):
    y, f = np.asarray(y, float), np.asarray(f, float); n = y.shape[-1]
    if isinstance(f_many, tuple): mean, var = f_many
    else: f_many = np.asarray(f_many, float); N = f_many.shape[-1]; mean, var = f_many.mean(-1), f_many.var(-1, ddof=1)
    dy, df = y - y.mean(-1, keepdims=True), f - f.mean(-1, keepdims=True)
    if weight is None:
        ss = (df**2).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(ss > 0, (dy * df).sum(-1) / ss, 0) / (1 + n / N)
        dof = n - 2
    else: dof = n - 1
    b = np.asarray(weight, float)
    est = y.mean(-1) + b * (mean - f.mean(-1))
    resid = ((dy - b[..., None] * df)**2).sum(-1) / dof
    half = stats.t.ppf(1 - alpha / 2, dof) * np.sqrt(resid / n + b**2 * var / N)
    return est, half, b
