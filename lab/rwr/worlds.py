"""The cart in worlds that differ in floor grip, reaction delay and sensor noise (chapter 4).

SIM  : the cart of chapters 2 and 3, now in the role of the team's simulator.
REAL : a second simulator that plays the part of reality. It is a stand-in, not a real robot.
A trial has a day's grip mu, a start speed v and a reading error e in standard units, so that the
same e can be replayed in a world with a different noise level.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy import stats
from . import cart


@dataclass(frozen=True)
class World:
    grip: float = cart.MU_NOM       # average grip over days
    noise: float = cart.EPS_SD      # relative error of the speed reading
    delay: float = 0.0              # seconds between the decision to brake and the brakes acting
    grip_sd: float = cart.MU_SD


SIM = World()
REAL = World(grip=.47, noise=.07, delay=.03)


def draw_grip(rng, shape, w):
    """The whole distribution moves with the average, limits included."""
    return cart.draw_mu(rng, shape, w.grip_sd) + w.grip - cart.MU_NOM


def crash(policy, mu, v, e, w):
    return cart.final_distance(policy, mu, v, e * w.noise) - v * w.delay < 0


def _quantiles(q_mu, q_v, q_e, w):
    s = w.grip_sd
    mu = stats.truncnorm.ppf(q_mu, (cart.MU_LO - cart.MU_NOM) / s, (cart.MU_HI - cart.MU_NOM) / s, w.grip, s)
    return mu, cart.V_LO + q_v * (cart.V_HI - cart.V_LO), stats.norm.ppf(q_e)


def grid(w, n_mu=81, n_v=300, n_e=48):
    q = lambda n: (np.arange(n) + .5) / n
    mu, v, e = _quantiles(q(n_mu), q(n_v), q(n_e), w)
    return mu[:, None, None], v[None, :, None], e[None, None]


def table(policy, w, **kw):
    """Crash (True or False) at every point of the grid (grip, speed, reading error)."""
    return crash(policy, *grid(w, **kw), w)


_POINTS = {}


def points(n, sd):
    """n evenly scattered conditions (additive recurrence with the generalised golden ratio), at average grip 0.5.

    A plain grid is inaccurate here: the cart moves in steps of 0.01 s, so the crash
    boundary has teeth in the speed direction that a coarse grid lines up with.
    """
    if (n, sd) not in _POINTS:
        g = 1.2207440846057596
        _POINTS[n, sd] = _quantiles(*(.5 + np.outer(1 / g ** np.arange(1, 4), np.arange(1, n + 1))) % 1, World(grip_sd=sd))
    return _POINTS[n, sd]


def rate(policy, w, n=200_000):
    """Failure rate to about 0.0005 (checked against direct simulation in tests/test_ch04.py)."""
    mu, v, e = points(n, w.grip_sd)
    return float(crash(policy, mu + w.grip - cart.MU_NOM, v, e, w).mean())
