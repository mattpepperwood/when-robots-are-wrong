"""Split conformal prediction (chapter 6). alpha = tolerated error rate, scores s = how far a prediction fell short.

threshold(scores, alpha)        : q-hat, the ceil((n+1)(1-alpha))-th smallest score; infinity if n is too small
smallest_n(alpha)               : fewest calibration scores that give a finite threshold
one_per_day(scores, rng)        : keeps one random score from each day, so that shared days cost no validity
coverage_law(n, alpha)          : the Beta distribution of the coverage of one calibration set (independent scores, no ties)
"""
import math
import numpy as np
from scipy import stats


def rank(n, alpha):
    return math.ceil((n + 1) * (1 - alpha) - 1e-9)


def threshold(scores, alpha):
    s = np.asarray(scores, float); n = s.shape[-1]; k = rank(n, alpha)
    if k > n: return np.full(s.shape[:-1], np.inf)
    return np.partition(s, k - 1, axis=-1)[..., k - 1]


def smallest_n(alpha):
    n = 1
    while rank(n, alpha) > n: n += 1
    return n


def one_per_day(scores, rng):
    """scores: (..., days, stops per day) -> (..., days)."""
    s = np.asarray(scores)
    k = rng.integers(0, s.shape[-1], s.shape[:-1])
    return np.take_along_axis(s, k[..., None], -1)[..., 0]


def coverage_law(n, alpha):
    k = rank(n, alpha)
    return stats.beta(k, n + 1 - k)
