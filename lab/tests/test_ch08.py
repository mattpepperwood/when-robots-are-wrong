import json
from pathlib import Path
import numpy as np
from scipy import integrate
from rwr import cart, safeset as ss
R = json.loads((Path(__file__).parents[1] / "results/ch08/results.json").read_text())
B = ss.B0 - ss.E_MAX


def test_closed_form_stop_equals_stepping_and_chapter2_cart():
    v = np.linspace(0, 4, 401)
    np.testing.assert_allclose(ss.stop_constant(v, B), ss.stop_distance(v, lambda x: B + 0 * x), atol=1e-9)
    w, v = np.array([1.5, 0, 0]), np.array([1.6, 2.2, 2.9])      # chapter 2's cart, braking from a fixed trigger
    d, path = cart.rollout(w, .5, v, 0., trace=True)
    for i, vi in enumerate(v):
        start = [p[0][i] for p in path if p[1][i] == vi][-1]
        assert abs(start - d[i] - ss.stop_constant(vi, .5 * cart.G)) < 1e-9


def test_table_and_function_agree():
    n = np.linspace(0, 4, 161); v = np.linspace(.01, 3.99, 77)
    np.testing.assert_allclose(ss.stop_table(ss.fading_brake(n), n, v)[0], ss.stop_distance(v, lambda x: np.interp(x, n, ss.fading_brake(n))), atol=1e-9)


def test_grid_converges_to_exact_and_worst_corner_is_never_false_safe():
    d, v = ss.midpoints(); D, V = np.meshgrid(d, v, indexing="ij"); pts = np.stack([D.ravel(), V.ravel()], 1)
    for b in (lambda x: ss.B0 + 0 * x, ss.fading_brake):
        true = D >= ss.stop_distance(v, lambda x: b(x) - ss.E_MAX); last = 1
        for cell in (.2, .1, .05):
            ax, W, _ = ss.solve_cart(cell, brake=b); err = sum(ss.shares(ss.read(ax, W, pts).reshape(D.shape) >= 0, true)); assert err < last; last = err
            ax, W, _ = ss.solve_cart(cell, "worst", brake=b, hold=20); assert ss.shares(ss.read(ax, W, pts, "worst").reshape(D.shape) >= 0, true)[0] == 0
        assert last < .002


def test_negative_control_nearest_node_freezes():
    ax, W, k = ss.solve_cart(.1, "nearest")
    assert k == 1 and (W == ax[0][:, None]).all()


def test_value_is_invariant():
    """From every node with V >= 0 (worst corner), some action keeps V >= 0 for a range of disturbances, not only the two tried."""
    ax, W, _ = ss.solve_cart(.05, "worst", hold=20)
    X = np.stack([g.ravel() for g in np.meshgrid(*ax, indexing="ij")], 1)[W.ravel() >= 0]
    step = ss.cart_step(hold=20)
    keeps = [np.min([ss.read(ax, W, step(X, u, e), "worst") for e in np.linspace(-.5, .5, 7)], 0) >= 0 for u in (-1, 0., ss.U_GO)]
    assert np.any(keeps, 0).all()


def test_exact_shares_match_counting():
    d, v = ss.midpoints(); a, b = ss.stop_constant(v, B), ss.stop_distance(v, lambda x: ss.fading_brake(x) - .5)
    np.testing.assert_allclose(ss.shares_from_stops(a, b), ss.shares(d[:, None] >= a, d[:, None] >= b), atol=2e-3)


def test_unsafe_share_by_integration():
    area = integrate.quad(lambda v: v**2 / (2 * B) - v * ss.DT / 2, 0, 4)[0] / 12
    assert abs(area - R["exact"]["unsafe"]) < 2e-3


def test_probe_controls():
    assert R["probe"]["inside"]["crashes"] == 0 and R["probe"]["outside"]["crashes"] == R["probe"]["outside"]["n"]


# ---- answers, second route ----
def test_ex1():
    A = R["answers"]["ex1"]
    assert abs(A["need"] - ss.stop_constant(2.5, B)) < .02 and A["need"] < .75 < min(A["need_weak"], ss.stop_constant(2.5, ss.B0 - 1))
    g = np.linspace(0, 4, 40001); assert abs(g[ss.stop_constant(g, B) <= .5].max() - A["vmax"]) < .03


def test_ex2():
    ax = [np.arange(-8., 5), np.arange(0., 4)]
    step = lambda X, u, e: np.stack([X[:, 0] - np.maximum(X[:, 1] - 1, 0), np.maximum(X[:, 1] - 1, 0)], 1)
    V, k, kept = ss.value_iteration(ax, step, (0,), (0,), "nearest", keep=(1, 2, 3))
    np.testing.assert_allclose(V[8:], R["answers"]["ex2"])
    assert [kept[j][11, 3] for j in (1, 2, 3)] == [1, 0, 0]


def test_ex3():
    A = R["answers"]["ex3"]
    for v in (2.49, 2.51):
        assert (abs(round(v * .01 / .05)) == 0) == (v < A["freeze"])
    assert round(.5 * (A["hold"] * 1.01) / .05) == 1 and round(.5 * A["hold"] * .99 / .05) == 0


def test_ex4():
    d, v = ss.midpoints(); s0, s1 = (ss.stop_distance(v, lambda x, e=e: ss.B0 - e + 0 * x) for e in (.5, 1.))
    A = R["answers"]["ex4"]; D = d[:, None]
    assert abs((D < s1).mean() - A["unsafe"]) < 1e-9 and abs(((D >= s0) & (D < s1)).mean() - A["fsv"]) < 2e-3
