import json, sys
from pathlib import Path
import numpy as np
import pytest
LAB = Path(__file__).parents[1]; sys.path.insert(0, str(LAB))
from rwr import cart, worlds as W
from rwr.predpower import combine
R = json.loads((LAB / "results/ch04/results.json").read_text())
P = {k: np.array(v) for k, v in R["policies"].items()}


def simulate(g, w, x, n=1_000_000):
    return W.crash(w, W.draw_grip(g, n, x), g.uniform(cart.V_LO, cart.V_HI, n), g.normal(size=n), x).mean()


def test_rates_by_direct_simulation():
    g = np.random.default_rng(1)
    for k, w in P.items():
        assert R["parts"][k]["sim"] == pytest.approx(simulate(g, w, W.SIM), abs=.0015)
        assert R["parts"][k]["real"] == pytest.approx(simulate(g, w, W.REAL), abs=.002)


def test_simulator_is_the_cart_of_the_earlier_chapters():
    g = np.random.default_rng(2); mu, (v, e) = cart.draw_mu(g, 5000), cart.draw_trials(g, 5000)
    assert (W.crash(P["B"], mu, v, e / cart.EPS_SD, W.SIM) == (cart.rollout(P["B"], mu, v, e) < 0)).all()


def test_delay_costs_speed_times_delay():
    """Step the cart by hand with a delay of three time steps."""
    for v0 in (1.7, 2.9):
        d, v, t_b = cart.D0, v0, None; trig = 1.0; step = 0
        while v > 0:
            if t_b is None and d <= trig: t_b = step + 3
            if t_b is not None and step >= t_b: v = max(v - .5 * cart.G * cart.DT, 0)
            d -= v * cart.DT; step += 1
        assert cart.final_distance(np.array([trig, 0, 0]), .5, v0, 0.) - v0 * .03 == pytest.approx(d, abs=1e-9)


def test_combined_estimate_is_honest_whatever_the_simulator_says():
    """Coverage with a helpful, a useless and a backwards simulator, on made-up trials."""
    g = np.random.default_rng(3); reps, n, N, p = 20000, 100, 2000, .3
    def world(shape): x = g.random(shape); return x, (g.random(shape) < np.clip(2 * p * x, 0, 1)).astype(float)
    x, y = world((reps, n)); many = g.random((reps, N))
    for f in (lambda q: q, lambda q: 5 - 3 * q, lambda q: 0 * q + .1):
        for wt in (None, np.ones(reps)):
            est, h, b = combine(y, f(x), f(many), weight=wt)
            assert (np.abs(est - p) <= h).mean() == pytest.approx(.95, abs=.012)
    assert combine(y, x, many)[1].mean() < combine(y, x, many, weight=np.zeros(reps))[1].mean() * .97   # positive control


def test_negative_control_different_conditions_break_it():
    """If the simulated conditions are not drawn like the real ones, the promise is gone."""
    g = np.random.default_rng(4); x = g.random((5000, 200)); y = (g.random((5000, 200)) < x).astype(float)
    est, h, _ = combine(y, x, g.random((5000, 2000))**2)
    assert (np.abs(est - .5) <= h).mean() < .5


def test_variance_formula():
    """Measured scatter of the combined estimate against Var(Y)(1 - corr^2)/n."""
    c, r = R["combine"]["200"], R["copy"]["speed and reading"]["sim"]["corr"]; p = R["parts"]["B"]["real"]
    assert c["tuned"]["rmse"]**2 == pytest.approx(p * (1 - p) * (1 - r * r) / 200, rel=.06)


def test_pooling_fails_and_corrected_methods_do_not():
    for n in ("50", "100", "200"):
        assert R["combine"][n]["pooled"]["value"] < .01
        for k in ("ppi", "tuned", "perfect", "useless_ppi", "useless_tuned"): assert R["combine"][n][k]["value"] > .938


# Exercises, a second way
def test_ex1_by_adding_up_trials():
    y = np.r_[np.ones(8), np.zeros(42)]; f = np.r_[np.ones(5), np.zeros(45)]; many = np.r_[np.ones(60), np.zeros(940)]
    for b, k in ((1., "ppi"), (.5, "half")): assert float(combine(y, f, many, weight=b)[0]) == pytest.approx(R["answers"]["ex1"][k])


def test_ex2_by_simulation():
    g = np.random.default_rng(5); a = g.normal(size=(2, 200000)); 
    for r, s in zip(R["answers"]["ex2"]["corr"], R["answers"]["ex2"]["saving"]):
        y = r * a[0] + np.sqrt(1 - r * r) * a[1]; b = np.cov(y, a[0])[0, 1]
        assert 1 - (y - b * a[0]).var() / y.var() == pytest.approx(s, abs=.01)


def test_ex4_by_simulation():
    """Fresh trials replayed in each repaired simulator with 400 random days, no grid."""
    g = np.random.default_rng(6); n = 40000; v, e = g.uniform(cart.V_LO, cart.V_HI, n), g.normal(size=n)
    y = W.crash(P["B"], W.draw_grip(g, n, W.REAL), v, e, W.REAL)
    for k, w in (("none", W.SIM), ("grip", W.World(grip=.47)), ("delay", W.World(delay=.03)), ("noise", W.World(noise=.07))):
        f = np.mean([W.crash(P["B"], W.draw_grip(g, n, w), v, e, w) for _ in range(400)], 0)
        assert np.corrcoef(y, f)[0, 1] == pytest.approx(R["answers"]["ex4"][k]["corr"], abs=.015)
        assert f.mean() == pytest.approx(R["answers"]["ex4"][k]["rate"], abs=.004)
