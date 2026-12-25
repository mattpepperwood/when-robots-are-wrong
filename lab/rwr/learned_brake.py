"""The cart's braking, learned from readings that stop at a certain speed (chapters 1 and 10).

A reading is one full braking at speed v: the deceleration that came out, b*(v) + noise, |noise| <= E_MAX.
Learners: 'net' is rwr.ensemble on outputs with their mean removed; 'raw' is the same without that step;
'line' is a straight line per bootstrap sample. Each returns M predicted curves on NODES.
"""
import numpy as np
from . import safeset as ss
from .ensemble import Ensemble

NODES = np.arange(401) * 0.01            # speeds 0 to 4 m/s
V_DATA = (0.2, 2.2)                      # speeds at which full braking was recorded
N_DATA, M = 60, 10
scale = lambda v: ((np.asarray(v, float) - 2) / 2)[:, None]


def readings(rng, n=N_DATA, lo=V_DATA[0], hi=V_DATA[1], truth=ss.fading_brake):
    v = rng.uniform(lo, hi, n)
    return v, truth(v) + rng.uniform(-ss.E_MAX, ss.E_MAX, n)


def fit(v, y, rng, learner="net", members=M):
    if learner == "line":
        k = rng.integers(0, len(v), (members, len(v)))
        return np.stack([np.polyval(np.polyfit(v[i], y[i], 1), NODES) for i in k])
    shift = y.mean() if learner == "net" else 0.0
    return Ensemble(rng, M=members).fit(scale(v), y - shift, rng).members(scale(NODES)) + shift


def edges(curves):
    """Worst-case stopping distances at MID speeds for assumed braking curves on NODES (disturbance already taken off)."""
    s = ss.stop_integral(curves, NODES)
    with np.errstate(invalid="ignore"):
        return np.where(np.isinf(s[..., 1:]), np.inf, (s[..., 1:] + np.where(np.isinf(s[..., :-1]), 0, s[..., :-1])) / 2)


def distance_to_data(v):
    return np.abs(NODES[:, None] - v).min(1)
