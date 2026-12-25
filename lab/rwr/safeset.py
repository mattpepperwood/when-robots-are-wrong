"""Safe sets for the cart: exact answers by braking rollouts, and value iteration on a grid.

State (d, v): distance to the wall (m) and speed towards it (m/s). One step of length DT:
    v' = max(v + (u + e) DT, 0),   d' = d - v' DT
u is the commanded acceleration, e a disturbance with |e| <= E_MAX. The same update as rwr.cart,
with the acceleration as the action. The cart fails when d < 0.

Exact answer: braking fully now is always the best action and e = +E_MAX always the worst
disturbance, so a state is safe when d is at least the worst-case stopping distance.

Grid answer (works for any small system): V = min(d, max over u of min over e of V(next state)),
repeated until nothing changes. V at a point between nodes is read by one of three rules:
  linear  : weighted average of the surrounding nodes
  nearest : the closest node
  worst   : the surrounding corner that is closest to the wall, fastest and with least brake
"""
import numpy as np
from scipy import sparse
from .cart import DT, G

B0 = 0.5 * G            # full braking at low speed (m/s^2)
B1 = 0.3 * G            # full braking once the wheels slide at high speed
V_SLIDE, W_SLIDE = 2.8, 0.2
E_MAX = 0.5             # disturbance bound (m/s^2)
U_GO = 2.0              # largest forward acceleration
D_MAX, V_MAX = 3.0, 4.0 # the region X: 0 <= d <= 3 m, 0 <= v <= 4 m/s
D_LO = -2.0             # grids reach this far behind the wall, so that a crash can be scored in full


def fading_brake(v):
    """True full braking of the cart whose wheels start to slide near 2.8 m/s. Invented for the book."""
    return B1 + (B0 - B1) / (1 + np.exp((np.asarray(v, float) - V_SLIDE) / W_SLIDE))


# ---------- exact answers ----------
def stop_constant(v, b, dt=DT):
    """Stopping distance with constant braking b, summed in closed form."""
    v = np.asarray(v, float); dv = b * dt; n = np.floor(v / dv + 1e-12)
    return dt * (n * v - dv * n * (n + 1) / 2)


def stop_distance(v, brake, dt=DT, limit=4000):
    """Stopping distance when full braking gives brake(v). Stepped. inf if the cart does not stop.

    brake maps an array of the shape of v to decelerations of the same shape.
    """
    v = np.array(v, float); s = np.zeros_like(v)
    for _ in range(limit):
        v = np.maximum(v - brake(v) * dt, 0.0)
        s = s + v * dt
        if not v.any():
            return s
    return np.where(v > 0, np.inf, s)


def stop_table(curves, nodes, v, limit=1500):
    """Stopping distances for many tabulated brake curves at once. curves (K, len(nodes)), nodes uniform from 0."""
    curves = np.atleast_2d(curves); K = len(curves)
    v = np.broadcast_to(np.asarray(v, float), (K, len(v))).copy(); s = np.zeros_like(v)
    h, row = nodes[1] - nodes[0], np.arange(K)[:, None]
    for _ in range(limit):
        i = np.minimum((v / h).astype(int), len(nodes) - 2); f = v / h - i
        v = np.maximum(v - ((1 - f) * curves[row, i] + f * curves[row, i + 1]) * DT, 0.0)
        s += v * DT
        if not v.any():
            return s
    s[v > 0] = np.inf
    return s


def stop_integral(curves, nodes):
    """Stopping distance from every node speed, for many brake curves at once: integral of v / b(v), less v DT / 2.

    The small factor on b allows for steps of DT that use the braking of the speed at their start.

    A fast stand-in for stop_table, within a millimetre of it for
    smooth curves such as the book's. Not for curves that jump from node to node: use stop_table. curves (..., len(nodes)), nodes uniform from 0.
    Where the curve is not positive at or below a speed, the cart never stops from there: inf.
    """
    b = np.asarray(curves, float); h = nodes[1] - nodes[0]
    ok = np.logical_and.accumulate(b > 1e-3, -1); b = b * np.maximum(1 + DT / 2 * np.gradient(b, h, axis=-1), .5)
    f = nodes / np.where(ok, b, 1.0)
    s = np.concatenate([np.zeros(b.shape[:-1] + (1,)), np.cumsum((f[..., 1:] + f[..., :-1]) * h / 2, -1)], -1) - nodes * DT / 2
    return np.where(ok, np.maximum(s, 0), np.inf)


def stop_with_lag(v, a, brake, build, e=E_MAX, dt=DT, limit=4000):
    """As stop_distance, but brake effort a (0 to 1) climbs to 1 in `build` seconds."""
    v, a = np.broadcast_arrays(np.asarray(v, float), np.asarray(a, float)); v, a = v.copy(), a.copy(); s = np.zeros_like(v)
    for _ in range(limit):
        a = np.minimum(a + dt / build, 1.0)
        v = np.maximum(v + (e - a * brake(v)) * dt, 0.0)
        s = s + v * dt
        if (a >= 1).all() and not v.any():
            return s
    return np.where(v > 0, np.inf, s)


# ---------- value iteration on a grid ----------
def weights(axes, x, rule, towards):
    """Sparse matrix that reads a grid function at points x (n, dims). towards: +1/-1 per axis, used by 'worst'."""
    shape = [len(a) for a in axes]; stride = np.cumprod([1] + shape[::-1])[:-1][::-1]
    n = len(x); lows, fracs = [], []
    for j, a in enumerate(axes):
        q = np.clip((x[:, j] - a[0]) / (a[1] - a[0]), 0, len(a) - 1)
        r = np.round(q); q = np.where(np.abs(q - r) < 1e-9, r, q)
        if rule == "nearest": q = np.floor(q + 0.5)
        if rule == "worst": q = np.ceil(q) if towards[j] > 0 else np.floor(q)
        i = np.minimum(q.astype(int), len(a) - 2); lows.append(i); fracs.append(q - i)
    M = sparse.csr_matrix((n, int(np.prod(shape))))
    for c in range(2 ** len(axes)):
        bits = [(c >> j) & 1 for j in range(len(axes))]
        w = np.prod([f if b else 1 - f for f, b in zip(fracs, bits)], axis=0)
        k = sum((i + b) * s for i, b, s in zip(lows, bits, stride)); keep = w > 0
        M = M + sparse.csr_matrix((w[keep], (np.nonzero(keep)[0], k[keep])), shape=M.shape)
    return M


def value_iteration(axes, step, actions, disturbances, rule="linear", towards=(-1, 1, -1), tol=1e-9, max_iter=5000, keep=()):
    """axes[0] is distance. step(X, u, e) -> next states. Returns V on the grid and the number of sweeps.
    keep: sweep numbers whose V is also wanted; then a dict of those comes third."""
    X = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], 1)
    P = [[weights(axes, step(X, u, e), rule, towards) for e in disturbances] for u in actions]
    margin = X[:, 0]; V = margin.copy(); kept, shape = {}, [len(a) for a in axes]
    for k in range(1, max_iter + 1):
        best = np.max([np.min([p @ V for p in row], axis=0) for row in P], axis=0)
        new = np.minimum(margin, best); change = np.abs(new - V).max(); V = new
        if k in keep: kept[k] = V.reshape(shape)
        if change < tol: break
    else:
        raise RuntimeError("value iteration did not settle")
    return (V.reshape(shape), k, kept) if keep else (V.reshape(shape), k)


def cart_step(brake=lambda v: B0, hold=1):
    """One decision held for `hold` steps of DT. u = -1 is full braking, u >= 0 an acceleration."""
    def step(X, u, e):
        d, v = X[:, 0].copy(), X[:, 1].copy()
        for _ in range(hold):
            v = np.maximum(v + ((-brake(v) if u < 0 else u) + e) * DT, 0.0); d = d - v * DT
        return np.stack([d, v], 1)
    return step


def lag_step(brake, build):
    """State (d, v, a): the brake effort a moves by at most DT/build per step. u = 1 press, 0 release."""
    def step(X, u, e):
        d, v, a = X.T
        a = np.clip(a + (1 if u else -1) * DT / build, 0, 1)
        v = np.maximum(v + (e - a * brake(v)) * DT, 0.0)
        return np.stack([d - v * DT, v, a], 1)
    return step


def grid(cell, lo, hi):
    return lo + cell * np.arange(int(round((hi - lo) / cell)) + 1)


def solve_cart(cell, rule="linear", brake=lambda v: B0, hold=1, e_max=E_MAX, d_lo=D_LO):
    axes = [grid(cell, d_lo, D_MAX), grid(cell, 0, V_MAX)]
    V, k = value_iteration(axes, cart_step(brake, hold), (-1, 0.0, U_GO), (-e_max, e_max), rule)
    return axes, V, k


def read(axes, V, x, rule="linear", towards=(-1, 1, -1)):
    return weights(axes, np.asarray(x, float), rule, towards) @ V.ravel()


# ---------- comparing sets ----------
def midpoints(nd=600, nv=800):
    """Centres of a fine, even tiling of X, used to measure shares of X."""
    return (np.arange(nd) + .5) * D_MAX / nd, (np.arange(nv) + .5) * V_MAX / nv


def shares(claimed, true):
    """(FSV, FUV): shares of X called safe but unsafe, and called unsafe but safe."""
    return float((claimed & ~true).mean()), float((~claimed & true).mean())


def shares_from_stops(claimed, true):
    """The same two shares, exactly, for sets of the form d >= stop(v). Last axis: even midpoints of speed."""
    a, b = np.minimum(claimed, D_MAX), np.minimum(true, D_MAX)
    return np.maximum(b - a, 0).mean(-1) / D_MAX, np.maximum(a - b, 0).mean(-1) / D_MAX
