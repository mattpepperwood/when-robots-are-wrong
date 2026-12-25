"""Confidence intervals for a failure rate.

wald, wilson, clopper_pearson : independent trials
session_t                     : one value per session, Student t across sessions
session_wilson                : Wilson interval on an effective number of trials
All functions broadcast over arrays of failure counts.
"""
import numpy as np
from scipy import stats


def _z(alpha):
    return stats.norm.ppf(1 - alpha / 2)


def wald(k, n, alpha=0.05):
    k = np.asarray(k, float)
    p = k / n
    half = _z(alpha) * np.sqrt(p * (1 - p) / n)
    return np.clip(p - half, 0, 1), np.clip(p + half, 0, 1)


def wilson_p(p, n, crit):
    """Wilson interval from a rate p, a (possibly fractional) n and a critical value."""
    p, n = np.asarray(p, float), np.asarray(n, float)
    denom = 1 + crit**2 / n
    centre = (p + crit**2 / (2 * n)) / denom
    half = crit * np.sqrt(p * (1 - p) / n + crit**2 / (4 * n**2)) / denom
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def wilson(k, n, alpha=0.05):
    return wilson_p(np.asarray(k, float) / n, n, _z(alpha))


def clopper_pearson(k, n, alpha=0.05):
    k = np.asarray(k, float)
    lo = np.where(k == 0, 0.0, stats.beta.ppf(alpha / 2, np.maximum(k, 1e-12), n - k + 1))
    hi = np.where(k == n, 1.0, stats.beta.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1e-12)))
    return lo, hi


def session_t(fails, m, alpha=0.05):
    """fails: (..., S) failures in each of S sessions of m trials."""
    r = np.asarray(fails, float) / m
    S = r.shape[-1]
    half = stats.t.ppf(1 - alpha / 2, S - 1) * r.std(-1, ddof=1) / np.sqrt(S)
    return np.clip(r.mean(-1) - half, 0, 1), np.clip(r.mean(-1) + half, 0, 1)


def effective_trials(fails, m):
    """n_eff = p(1-p) / Var(mean of session rates), kept between S and S*m.

    With no failures, or only failures, the sessions carry no information about
    how alike their trials are, so the cautious value S is used.
    """
    r = np.asarray(fails, float) / m
    S = r.shape[-1]
    p = r.mean(-1)
    var = r.var(-1, ddof=1) / S
    with np.errstate(divide="ignore", invalid="ignore"):
        n_eff = np.where(var > 0, p * (1 - p) / var, S * m)
    n_eff = np.where((p == 0) | (p == 1), S, n_eff)
    return np.clip(n_eff, S, S * m)


def session_wilson(fails, m, alpha=0.05):
    f = np.asarray(fails, float)
    S = f.shape[-1]
    crit = stats.t.ppf(1 - alpha / 2, S - 1)
    return wilson_p(f.sum(-1) / (S * m), effective_trials(f, m), crit)
