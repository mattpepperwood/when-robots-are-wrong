import json, sys
from itertools import permutations
from pathlib import Path
import numpy as np
import pytest
LAB = Path(__file__).parents[1]
sys.path.insert(0, str(LAB))
from rwr import cart, conformal as cf
import importlib.util
spec = importlib.util.spec_from_file_location("ch06run", LAB / "ch06/run.py"); run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
R = json.loads((LAB / "results/ch06/results.json").read_text())


def test_threshold_by_sorting():
    g = np.random.default_rng(1); s = g.normal(size=(50, 37))
    for a in (.05, .1, .3): np.testing.assert_allclose(cf.threshold(s, a), np.sort(s, 1)[:, int(np.ceil(38 * (1 - a) - 1e-9)) - 1])
    assert np.isinf(cf.threshold(s[:, :8], .1)).all() and [cf.smallest_n(a) for a in (.1, .05, .01)] == [9, 19, 99]


def test_guarantee_for_any_shape_of_error():
    """Coverage is j/(n+1) for skewed and heavy-tailed scores alike, with no model of either."""
    g = np.random.default_rng(2)
    for draw in (g.standard_cauchy, g.exponential, lambda size: g.lognormal(0, 2, size)):
        for n, a in ((9, .1), (30, .1), (30, .2)):
            c = (draw(size=60000) <= cf.threshold(draw(size=(60000, n)), a)).mean()
            assert c == pytest.approx(cf.rank(n, a) / (n + 1), abs=.006) and c >= 1 - a - .006


def test_negative_control_shift_breaks_it():
    g = np.random.default_rng(3)
    assert (g.normal(1, 1, 20000) <= cf.threshold(g.normal(size=(20000, 50)), .1)).mean() < .75


def test_quadrature_against_simulated_stops():
    g = np.random.default_rng(4); w = np.array([.45, .3, .06]); q = .1
    for centre in (.5, .42):
        x, y = (a.ravel() for a in run.stops(g, (400_000, 1), centre))
        U = run.predict(w, x) + q * x**2 / 5
        assert run.covered(run.predict(w, run.VR) + q * run.VR**2 / 5, centre).mean() == pytest.approx((y <= U).mean(), abs=.004)


def test_formula_for_stopping_distance_is_the_carts():
    v, mu = np.array([1.6, 2.4, 3.0]), np.array([.4, .5, .6])
    d = cart.rollout(np.array([2., 0, 0]), mu, v, 0.)
    np.testing.assert_allclose(2 - d, v**2 / (2 * mu * cart.G), atol=.032)


def test_marginal_coverage_holds_and_flexible_model_alone_does_not():
    L = R["reliability"]
    for k in ("flexible", "simple"):
        for lv, c in zip(L["level"], L[k]["conformal"]): assert lv - 3 * c["se"] <= c["mean"] <= lv + 1 / 101 + 3 * c["se"]
    assert L["flexible"]["raw"][4]["mean"] < .86


def test_group_wise_promise_holds_by_reading():
    assert all(g["mean"] >= .9 - 3 * g["se"] for g in R["speed"]["groups"]["reading"])


def test_beta_law_matches_simulation():
    for d in R["law"].values():
        for k in ("mean", "q05", "q95"): assert d["sim"][k] == pytest.approx(d["exact"][k], abs=.012)


def test_one_stop_per_day_is_valid():
    for d in R["days"]:
        if "one_per_day" in d: assert d["one_per_day"]["mean"] >= .9 - 3 * d["one_per_day"]["se"]
    assert R["days"][0]["pooled"]["mean"] < .85                       # negative control: one shared day


def test_crash_rate_equals_stated_risk():
    for a, d in R["brake"].items(): assert d["value"] == pytest.approx(float(a), abs=.006)


# Exercises, a second way
def test_ex1_by_counting():
    s = R["answers"]["ex1"]["scores"]; q = R["answers"]["ex1"]["q20"]
    assert sum(x <= q for x in s) == 11 and 11 / 13 >= .8 > 10 / 13 and 12 / 13 < .95


def test_ex2_by_listing_every_order():
    P = list(permutations(range(6)))                                 # ranks of 5 calibration scores and the new one
    held = lambda j: np.mean([p[5] <= sorted(p[:5])[j - 1] for p in P])
    assert cf.rank(5, .2) == 5 and held(5) == pytest.approx(5 / 6)
    assert int(np.ceil(5 * .8)) == 4 and held(4) == pytest.approx(4 / 6)


def test_ex3_by_counting_trials():
    fast = R["answers"]["ex3"]["fast"]
    assert 700 * .97 + 300 * fast == pytest.approx(900)


def test_ex4_by_fresh_simulation():
    """One stop per independent cart, no quadrature."""
    g = np.random.default_rng(9); n = 6000
    for nm, sc, st in (("both", .10, .10), ("test", .055, .10)):
        x, y = (a[..., 0] for a in run.stops(g, (n, 30, 1))); w, _ = run.fit(x, y, 2)
        cx, cy = (a[..., 0] for a in run.stops(g, (n, 100, 1), sd=sc)); nx, ny = (a[..., 0] for a in run.stops(g, (n, 1, 1), sd=st))
        q = cf.threshold((cy - run.predict(w, cx)) / cx**2, .1)
        assert (ny[:, 0] <= run.predict(w, nx)[:, 0] + q * nx[:, 0]**2).mean() == pytest.approx(R["answers"]["ex4"][nm]["coverage"]["mean"], abs=.02)
