import json
from pathlib import Path
import numpy as np
from rwr import learned_brake as lb, safeset as ss
from ch01 import run as c1
R = json.loads((Path(__file__).parents[1] / "results/ch01/results.json").read_text())


def test_line_by_normal_equations():
    v, y = np.array(R["model"]["v"]), np.array(R["model"]["y"]); assert v.max() < 2.2
    k = np.cov(v, y)[0, 1] / v.var(ddof=1); np.testing.assert_allclose(R["model"]["line"], [k, y.mean() - k * v.mean()], atol=1e-9)


def test_the_crash_state_is_false_safe_and_slow_state_is_not():
    C = R["crash"]; assert C["believed"] < C["d"] < C["need"] and abs(C["imagined"]["end"][0] - .10) < 1e-6 and C["real"]["end"][0] < 0
    assert R["slow"]["worst"]["end"][0] > 0


def test_false_safe_share_by_counting():
    d, v = ss.midpoints(); b = c1.believed(R["model"]["line"], v); t = ss.stop_distance(v, lambda q: ss.fading_brake(q) - .5)
    np.testing.assert_allclose(ss.shares(d[:, None] >= b, d[:, None] >= t), (R["model"]["fsv"], R["model"]["fuv"]), atol=1.5e-3)


def test_controls_with_the_true_model():
    """Positive control: a cart that knows its brakes and its speed never crashes. Negative control: one that believes too much does."""
    r = np.random.default_rng(1); v = r.uniform(.6, 4, 400); e = r.uniform(-.5, .5, 400); fit = c1.believed
    try:
        c1.believed = lambda line, q: ss.stop_distance(q, lambda z: ss.fading_brake(z) - .5)
        k, d, _ = c1.rollouts(None, .05, v, np.zeros(400), e); assert (k != 0).all() and d.min() > 0
    finally: c1.believed = fit
    k, _, _ = c1.rollouts([0, 8.0], .0, v, np.zeros(400), e); assert (k == 0).mean() > .9


def test_outcomes_partition_and_rubrics_follow():
    for p in "AB":
        Q = R["rubric"][p]; c = Q["counts"]; assert sum(c.values()) == 1000
        assert Q["fail"]["touch"]["k"] == c["crash"] and Q["fail"]["close"]["k"] == c["crash"] + c["near"] and Q["fail"]["task"]["k"] == 1000 - c["good"]


def test_ex1_by_stepping():
    for q in R["answers"]["ex1"]:
        assert abs(ss.stop_constant(q["v"], 4.4) - q["need"]) < .02
        assert abs(float(ss.stop_distance(q["v"], lambda z: ss.fading_brake(z) - .5)) - q["true"]) < .03
    v = [(q["d"] >= q["need"], q["d"] >= q["true"]) for q in R["answers"]["ex1"]]
    assert v == [(1, 1), (1, 0), (0, 0), (1, 1)]


def test_every_team_has_a_false_safe_area():
    assert R["others"]["share"] == 1 and R["others"]["big_hi"] - R["others"]["big_lo"] < .5 * (R["others"]["hi"] - R["others"]["lo"])


def test_ex2(): assert (50 - 2) / 50 == .96 and 38 / 50 == .76 and 38 + 7 + 3 + 2 == 50


def test_ex4_fresh_random_numbers():
    r = np.random.default_rng(9); t = lb.edges(ss.fading_brake(lb.NODES) - .5)
    for hi, q in R["answers"]["ex4"].items():
        f = np.mean([ss.shares_from_stops(lb.edges(np.polyval(np.polyfit(*lb.readings(r, hi=float(hi)), 1), lb.NODES) - .5), t) for _ in range(300)], 0)
        np.testing.assert_allclose(f, [q["fsv"], q["fuv"]], atol=1.2e-3)
