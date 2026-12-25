"""A cart that must stop before a wall, driven by a braking policy learned from demonstrations.

State: distance to the wall d (m) and speed v (m/s). Time step DT.
A session (a day of testing) has one floor friction mu, shared by every trial in it.
A trial has its own start speed v0 and its own relative error eps in the speed reading.
"""
import numpy as np

DT, G, D0 = 0.01, 9.81, 4.0
V_LO, V_HI = 1.5, 3.0
EPS_SD = 0.05
MU_NOM, MU_SD, MU_LO, MU_HI = 0.50, 0.055, 0.30, 0.70
DEMO_MARGIN, DEMO_SD, N_DEMOS = 0.12, 0.04, 40


def demonstrations(rng):
    """A person brakes a little early, on the nominal floor, with some scatter."""
    v = rng.uniform(V_LO, V_HI, N_DEMOS)
    d = v**2 / (2 * MU_NOM * G) + DEMO_MARGIN + rng.normal(0, DEMO_SD, N_DEMOS)
    return v, d


def fit_policy(v, d):
    """Least squares: braking distance as w0 + w1 v + w2 v^2."""
    return np.linalg.lstsq(np.stack([np.ones_like(v), v, v**2], 1), d, rcond=None)[0]


def draw_mu(rng, size, sd=MU_SD):
    mu = rng.normal(MU_NOM, sd, size)
    bad = (mu < MU_LO) | (mu > MU_HI)
    while bad.any():
        mu[bad] = rng.normal(MU_NOM, sd, bad.sum())
        bad = (mu < MU_LO) | (mu > MU_HI)
    return mu


def draw_trials(rng, size):
    return rng.uniform(V_LO, V_HI, size), rng.normal(0, EPS_SD, size)


def rollout(w, mu, v0, eps, trace=False):
    """Final distance to the wall; below zero means the cart reached it.

    The cart coasts until its (misread) speed says "brake now", then brakes
    as hard as the floor allows until it stops.
    """
    mu, v0, eps = np.broadcast_arrays(*(np.asarray(a, float) for a in (mu, v0, eps)))
    d, v = np.full(mu.shape, D0), v0.copy()
    braking = np.zeros(mu.shape, bool)
    vr = v0 * (1 + eps)
    trigger = w[0] + w[1] * vr + w[2] * vr**2
    path = [(d.copy(), v.copy())]
    for _ in range(2000):
        braking |= d <= trigger
        v = np.where(braking, np.maximum(v - mu * G * DT, 0.0), v)
        d = d - v * DT
        if trace:
            path.append((d.copy(), v.copy()))
        if not v.any():
            break
    else:
        raise RuntimeError("cart did not stop")
    return (d, path) if trace else d


def final_distance(w, mu, v0, eps):
    """Same answer as rollout(), summed in closed form instead of stepped.

    The cart coasts for the smallest whole number of steps that brings it to the
    trigger, then loses mu*G*DT of speed per step until it stops.
    """
    vr = v0 * (1 + eps)
    trigger = w[0] + w[1] * vr + w[2] * vr**2
    coast = np.maximum(np.ceil((D0 - trigger) / (v0 * DT)), 0)
    dv = mu * G * DT
    steps = np.floor(v0 / dv)
    return D0 - DT * (coast * v0 + steps * v0 - dv * steps * (steps + 1) / 2)
