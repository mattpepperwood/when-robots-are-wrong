"""Safety filters for the cart and the rover (chapter 9; reused by chapters 11 and 12).

A filter receives the state and the action u_pi that a policy proposes. It returns the closest action for which the
barrier h cannot fall too fast, whatever the bounded disturbance does:

    h(next state) >= (1 - kappa) h(state)          0 < kappa <= 1

Interface. Everything is vectorised over states (kappa, c and b may be arrays too) and returns a pair:
    u_safe, ok = cart_filter(d, v, u_pi, kappa=1, c=0, b=BRAKE)      acceleration in [-B0, U_GO]
    u_safe, ok = rover_filter(s, u_pi, kappa=1, c=0, grip=GRIP)      turn rate in +-TURN_MAX, fixed speed 1 m/s
    h = cart_barrier(d, v, c, b)     h = rover_barrier(s, c, grip)   h >= 0 means inside the permitted set
ok is False where no action satisfies the condition, which can only happen where h < 0. There the filter returns the
best it has: full braking, or a full turn away from the edge.  c is a safety margin in metres.

What each filter assumes. Cart: full braking delivers at least b, disturbance included (b = B0 - E_MAX). Rover: the
floor delivers between `grip` and all of the commanded turn; only the cliff edge is known to it, not the post, and
no sideways push is allowed for except through c. Neither filter knows that a reading may be late or wrong.
"""
import numpy as np
from . import rover as rv, safeset as ss
from .cart import DT

BRAKE = ss.B0 - ss.E_MAX         # worst-case braking of the cart (m/s^2)
GRIP = 0.8                       # smallest share of a commanded turn that the floor is assumed to deliver
TOL = 1e-9


# ---------- cart ----------
def fastest_stoppable(floor, b=BRAKE):
    """Highest speed from which the cart stops within `floor` metres: the inverse of safeset.stop_constant. About sqrt(2 b floor)."""
    g = np.maximum(np.asarray(floor, float), 0) / (b * DT**2)
    n = np.floor((1 + np.sqrt(1 + 8 * g)) / 2)
    return b * DT * (n + (g - n * (n - 1) / 2) / n)


def cart_barrier(d, v, c=0.0, b=BRAKE):
    return np.asarray(d, float) - c - ss.stop_constant(v, b)


def cart_limit(d, v, kappa=1.0, c=0.0, b=BRAKE, e=ss.E_MAX):
    """Largest acceleration the condition allows, before the limits of the motor and the brakes."""
    floor = ss.stop_constant(v, b) + kappa * cart_barrier(d, v, c, b)      # the floor that may be used from now on
    return (fastest_stoppable(floor, b) - b * DT - v) / DT - e


def cart_filter(d, v, u_pi, kappa=1.0, c=0.0, b=BRAKE):
    ok = cart_barrier(d, v, c, b) >= -TOL
    u = np.minimum(u_pi, np.where(ok, cart_limit(d, v, kappa, c, b), -ss.B0))
    return np.clip(u, -ss.B0, ss.U_GO), ok


def distance_filter(d, v, u_pi, kappa=1.0):
    """The tempting version that fails: h = d alone. Here ok is often False with h > 0."""
    need = (kappa * np.maximum(d, 0) / DT - v) / DT - ss.E_MAX
    ok = (need >= -ss.B0 - TOL) | (v <= BRAKE * DT)
    return np.clip(np.minimum(u_pi, need), -ss.B0, ss.U_GO), ok


# ---------- rover ----------
def rover_drop(theta, grip=GRIP, speed=rv.SPEED):
    """How much closer to the edge the rover still gets while it turns away as hard as the floor allows."""
    return np.where(np.sin(theta) < 0, speed / (grip * rv.TURN_MAX) * (1 - np.abs(np.cos(theta))), 0.0)


def rover_barrier(s, c=0.0, grip=GRIP):
    return rv.edge_distance(s) - c - rover_drop(s[..., 2], grip)


def rover_worst(s, u, c=0.0, grip=GRIP):
    """Smallest barrier value after one step with turn command u."""
    return np.minimum(*(rover_barrier(rv.step(s, u, gain=g), c, grip) for g in (grip, 1.0)))


def rover_filter(s, u_pi, kappa=1.0, c=0.0, grip=GRIP, halvings=16):
    s = np.asarray(s, float); h = rover_barrier(s, c, grip); goal = (1 - kappa) * h - TOL; c = np.broadcast_to(c, h.shape)
    u = np.clip(np.broadcast_to(u_pi, h.shape), -rv.TURN_MAX, rv.TURN_MAX).astype(float)
    away = np.where(np.cos(s[..., 2]) >= 0, 1.0, -1.0) * rv.TURN_MAX       # the full turn that leaves the edge soonest
    ok = h >= -TOL
    change = ok & ~(rover_worst(s, u, c, grip) >= goal)
    if change.any():                                                       # look for the nearest allowed turn on each side
        z, g, k, start, best = s[change], goal[change], c[change], u[change], away[change]
        for side in (best.copy(), -best):
            allowed = lambda x: rover_worst(z, x, k, grip) >= g
            bad, good, can = start.copy(), side.copy(), allowed(side)
            if not can.any(): continue
            for _ in range(halvings):
                mid = (bad + good) / 2; a = allowed(mid)
                good, bad = np.where(a, mid, good), np.where(a, bad, mid)
            best = np.where(can & (np.abs(good - start) < np.abs(best - start)), good, best)
        u[change] = best
    return np.where(ok, u, away), ok
