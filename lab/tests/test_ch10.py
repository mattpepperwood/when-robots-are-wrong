import json
from pathlib import Path
import numpy as np
from scipy import integrate, optimize
from rwr import learned_brake as lb, safeset as ss
R = json.loads((Path(__file__).parents[1] / "results/ch10/results.json").read_text())
E = ss.E_MAX


def test_integral_matches_stepping_for_learned_curves():
    r = np.random.default_rng(1); v, y = lb.readings(r)
    c = lb.fit(v, y, r).mean(0)[None] - E
    np.testing.assert_allclose(ss.stop_integral(c, lb.NODES), ss.stop_table(c, lb.NODES, lb.NODES), atol=2e-3)


def test_learned_map_agrees_with_value_iteration():
    r = np.random.default_rng(2); v, y = lb.readings(r); m = lb.fit(v, y, r).mean(0)
    d, w = ss.midpoints(300, 400); D, W = np.meshgrid(d, w, indexing="ij"); pts = np.stack([D.ravel(), W.ravel()], 1)
    ax, V, _ = ss.solve_cart(.025, brake=lambda q: np.interp(q, lb.NODES, m))
    grid = ss.read(ax, V, pts).reshape(D.shape) >= 0
    true = ss.stop_integral(ss.fading_brake(lb.NODES) - E, lb.NODES); mine = lb.edges(m - E)
    a = ss.shares(grid, D >= np.interp(w, lb.NODES, true)); b = ss.shares_from_stops(mine, lb.edges(ss.fading_brake(lb.NODES) - E))
    np.testing.assert_allclose(a, b, atol=2e-3)


def test_guarantee_when_condition_holds():
    """If the assumed braking is nowhere better than the truth, FSV is exactly zero. (Smooth curves: stop_integral is for those.)"""
    t = ss.fading_brake(lb.NODES) - E; r = np.random.default_rng(3)
    c = t - np.abs(r.normal(0, .5, (50, 1))) * np.sin(np.outer(r.uniform(.5, 4, 50), lb.NODES) + r.uniform(0, 6, (50, 1)))**2
    assert (ss.shares_from_stops(lb.edges(c), lb.edges(t))[0] < 1e-8).all()


def test_positive_control_perfect_model_and_true_map():
    t = lb.edges(ss.fading_brake(lb.NODES) - E)
    assert ss.shares_from_stops(t, t) == (0, 0) and R["loop"]["truth"]["count"] == 0 and R["inside"]["crash_worst"] == 1


def test_negative_control_reversed_world_and_full_data():
    assert R["worlds"]["stronger"]["0"]["fsv"]["mean"] < .1 * R["learners"]["net"]["0"]["fsv"]["mean"]
    q = R["data"]["full"]["0"]; assert q["fsv"]["mean"] < .003 and q["fuv"]["mean"] < .003


def test_more_margin_never_adds_false_safe():
    for c in R["curves"].values():
        assert (np.diff(c["fsv"]) <= 1e-12).all() and (np.diff(c["fuv"]) >= -1e-12).all()


def test_interval_by_bootstrap_over_draws():
    m = np.array(R["sample"]["fsv0"]).mean(1); r = np.random.default_rng(4)
    b = np.quantile(m[r.integers(0, 60, (20000, 60))].mean(1), [.025, .975]); q = R["at"]["0"]["fsv"]
    np.testing.assert_allclose(b, [q["lo"], q["hi"]], atol=4e-4)


# ---- answers, second route ----
def test_ex1():
    f = lambda q, hi: q / (4.4 if q < 3 else hi)
    A = R["answers"]["ex1"]
    assert abs(integrate.quad(f, 0, 4, args=(4.4,), points=[3])[0] - A["model"]) < 1e-9 and abs(integrate.quad(f, 0, 4, args=(2.4,), points=[3])[0] - A["truth"]) < 1e-9
    assert A["model"] < 2 < A["truth"]


def test_ex2():
    A = R["answers"]["ex2"]
    for m, s, k in ((4.7, .8, "net"), (4.9, .17, "line")):
        assert abs(optimize.brentq(lambda r: m - r * s - 2.95, 0, 50) - A[k]) < 1e-9


def test_ex3_by_simulation():
    r = np.random.default_rng(5)
    for D, K, k in ((10, 10, "few"), (50, 2, "many"), (10, 50, "seeds")):
        x = r.normal(0, 1.1, (20000, D)) + r.normal(0, .4 / np.sqrt(K), (20000, D))
        assert abs(x.mean(1).var() / R["answers"]["ex3"][k] - 1) < .05


def test_ex4_fresh_random_numbers():
    r = np.random.default_rng(6); t = lb.edges(ss.fading_brake(lb.NODES) - E); f = []
    for _ in range(150):
        v, y = lb.readings(r, hi=2.6); f.append(ss.shares_from_stops(lb.edges(lb.fit(v, y, r).mean(0) - E), t)[0])
    assert abs(np.mean(f) - R["answers"]["ex4"]["0"]["fsv"]["mean"]) < .004
