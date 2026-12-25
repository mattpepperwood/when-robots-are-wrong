"""Policies for the rover's wavy path, learned from laps of driving (chapters 9 and 11; same recipe as chapter 7).

A lap is 6 m, 120 steps. laps(rng, n) records the demonstrator; learn() fits an ensemble of small networks to the
recorded turns; corrected() lets the learned policy drive a lap, asks the demonstrator what they would have done,
adds the answers and learns again (DAgger). A policy is a function (reading, step) -> turn rate.
"""
import numpy as np
from . import rover as rv
from .ensemble import Ensemble

BUMPS = np.array([.004, .004, .01])      # ordinary floor: size of the random push per step in p_x, p_y (m), heading (rad)
SMOOTH, LAP, HAND, LOST = .05, 120, .05, .5


def features(o):
    k = 2 * np.pi / rv.PATH_L
    return np.stack([np.sin(k * o[..., 0]), np.cos(k * o[..., 0]), 2 * o[..., 1], o[..., 2]], -1)


def offset(s):
    return s[..., 1] - rv.path_y(s[..., 0])


def starts(rng, n):
    x = rng.uniform(0, rv.PATH_L, n)
    return np.stack([x, rv.path_y(x) + rng.normal(0, .0015, n), rv.path_heading(x) + rng.normal(0, .0015, n)], 1)


def drive(policy, rng, n, steps, floor=1.0, **kw):
    """floor: share of BUMPS felt (1 = ordinary, SMOOTH = the floor the laps were recorded on). The post is absent."""
    return rv.rollout(policy, starts(rng, n), steps, push=rng.normal(size=(steps, n, 3)) * BUMPS * floor, post=False, **kw)


def label(r, rng):
    s = r["s"][:-1].reshape(-1, 3)
    return s, rv.path_expert(s) + rng.normal(0, HAND, len(s))


def laps(rng, n=3):
    return label(drive(rv.path_expert, rng, n, LAP, SMOOTH), rng)


def quick(e):
    """The mean prediction of a fitted Ensemble with one output, about ten times faster than e.members on some machines:
    tanh by way of exp. Agrees to rounding error (tested)."""
    M = [(a.T, b, c[0], c[1:1 + a.shape[1]], c[1 + a.shape[1]:]) for a, b, c in zip(e.a, e.b, e.c)]
    def f(x):
        total = 0.
        for a, b, c0, c1, c2 in M:
            total = total + c0 + x @ c1 + (1 - 2 / (1 + np.exp(2 * np.clip(x @ a + b, -300, 300)))) @ c2
        return total / len(M)
    return f


def learn(rng, s, u, M=1):
    e = Ensemble(rng, dim=4, M=M, width=60, scale=1.0, lam=1e-6).fit(features(s), u, rng)
    f = quick(e)
    return e, lambda o, t: f(features(o))


def corrected(rng, s, u, rounds=3, M=1):
    for _ in range(rounds):
        a, b = label(drive(learn(rng, s, u, M)[1], rng, 1, LAP, SMOOTH), rng)
        s, u = np.r_[s, a], np.r_[u, b]
    return s, u


def lost(r):
    """Did the trip ever leave the path by more than LOST metres?"""
    return (np.abs(offset(r["s"])) > LOST).any(0)
