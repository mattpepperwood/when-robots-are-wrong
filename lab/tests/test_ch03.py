import json
from pathlib import Path
import numpy as np
import pytest
from scipy import integrate, stats
from rwr import cart, compare as cp
R = json.loads((Path(__file__).parents[1] / "results/ch03/results.json").read_text())
W = {k: np.array(v) for k, v in R["policies"].items()}


def test_p_values_match_scipy():
    for a, b in ((0, 0), (0, 6), (2, 9), (7, 7), (12, 3)):
        assert cp.sign_p(a, b) == pytest.approx(stats.binomtest(a, a + b).pvalue if a + b else 1)
    P = cp.fisher_p(30, 12)
    for a, b in ((0, 0), (0, 6), (3, 9), (5, 5), (12, 4)):
        assert P[a, b] == pytest.approx(stats.fisher_exact([[a, 30 - a], [b, 30 - b]])[1])


def test_lookup_equals_direct():
    a, b = np.random.default_rng(1).integers(0, 9, (2, 5000))
    np.testing.assert_allclose(cp.sign_p(a, b), [cp.sign_p(x, y) for x, y in zip(a, b)])


def test_tests_never_exceed_five_percent_without_a_difference():
    """Negative control, exact: both tests keep their promise at every failure rate and size tried."""
    for n in (10, 50, 200):
        for p in (.02, .08, .3):
            assert sum(cp.fisher_power(n, p, p)) <= .05
            assert sum(cp.sign_power(n, p, p)) <= .05


def test_power_by_simulating_the_cart():
    """Positive control and second route: the exact power against fresh simulated trials."""
    g = np.random.default_rng(2); n, reps = 200, 4000
    def crash(w, mu, v): return cart.final_distance(w, mu, v, g.normal(0, cart.EPS_SD, v.shape)) < 0
    mu, mu2 = cart.draw_mu(g, (reps, n)), cart.draw_mu(g, (reps, n)); v, v2 = g.uniform(1.5, 3, (2, reps, n))
    a, b, b2 = crash(W["A"], mu, v), crash(W["B"], mu, v), crash(W["B"], mu2, v2)
    n10, n01 = (a & ~b).sum(1), (b & ~a).sum(1)
    i = R["power"]["n"].index(n); T = R["power"]["by_cm"]["5"]
    assert ((cp.sign_p(n10, n01) <= .05) & (n01 > n10)).mean() == pytest.approx(T["paired"][i][0], abs=.03)
    P = cp.fisher_p(n, 60); ka, kb = a.sum(1), b2.sum(1)
    assert ((P[ka, kb] <= .05) & (kb > ka)).mean() == pytest.approx(T["separate"][i][0], abs=.03)


def test_other_draws_of_policy_a_surround_ours():
    """The plan for our own A should lie inside the spread of plans for fifty redrawn ones."""
    O = R["other_A"]; assert len(O["pa"]) == 50
    assert min(O["pairs"]) < R["need"]["paired_formula"] < max(O["pairs"])
    assert np.mean(O["pa"]) == pytest.approx(R["training"]["40"]["early"]["mean"], abs=.003)


def test_truth_by_simulation():
    g = np.random.default_rng(3); n = 400_000
    mu, v = cart.draw_mu(g, n), g.uniform(1.5, 3, n)
    a, b, c = (cart.final_distance(W[k], mu, v, g.normal(0, cart.EPS_SD, n)) < 0 for k in "ABC")
    for got, want in ((a.mean(), R["AB"]["pa"]), (b.mean(), R["AB"]["pb"]), (c.mean(), R["AB"]["pb"]),
                      ((a & ~b).mean(), R["AB"]["p10"]), ((b & ~a).mean(), R["AB"]["p01"])):
        assert got == pytest.approx(want, abs=.0025)


def test_wealth_is_the_average_over_all_bets():
    for a, b in ((0, 5), (3, 8), (6, 6)):
        ref = integrate.quad(lambda l: .5 * (1 + l)**b * (1 - l)**a, -1, 1)[0]
        assert np.exp(cp.bet_log_wealth(a, b)) == pytest.approx(ref)


def test_wealth_is_a_fair_game():
    """If the coin is fair, the average of the two possible next values equals the present value."""
    for a in range(8):
        for b in range(8):
            w = np.exp(cp.bet_log_wealth(np.array([a, a + 1, a]), np.array([b, b, b + 1])))
            assert (w[1] + w[2]) / 2 == pytest.approx(w[0])


def test_betting_guarantee_and_peeking_by_simulation():
    """Second route to the exact peeking figures: fair coins, 1000 discordant pairs."""
    g = np.random.default_rng(4); x = g.random((4000, 1000)) < .5
    b = np.cumsum(x, 1); a = np.cumsum(~x, 1)
    assert (cp.sign_p(a, b) <= .05).any(1).mean() == pytest.approx(R["peek"]["naive_1000"], abs=.025)
    bet = (cp.bet_log_wealth(a, b) >= np.log(20)).any(1).mean()
    assert bet == pytest.approx(R["peek"]["bet_1000"], abs=.01) and bet < .05


def test_daily_bet_never_exceeds_five_percent():
    """Daily scores with an average of zero but a lopsided shape: the bet's promise needs only the average."""
    g = np.random.default_rng(5); z = np.where(g.random((4000, 300)) < .8, .25, -1.0)
    assert (cp.day_log_wealth(z) >= np.log(20)).any(1).mean() <= .05
    assert (cp.day_log_wealth(z + .5 * (z < 0)) >= np.log(20)).any(1).mean() > .5    # positive control


def test_measured_variance_matches_formula():
    for d in R["variance"].values():
        assert d["measured"] == pytest.approx(d["formula"], rel=.02)


def test_welch_is_honest_when_methods_are_equal():
    assert all(v["value"] < .055 for v in R["welch"]["null"].values())


# Exercises, a second way
def test_ex1_by_listing_coin_sequences():
    for a, b, key in ((2, 9, "p"), (2, 10, "p_more")):
        n = a + b; heads = np.array([bin(i).count("1") for i in range(2**n)])
        assert R["answers"]["ex1"][key] == pytest.approx(((heads <= a) | (heads >= b)).mean())


def test_ex2_by_exact_power():
    """The planning formula should land near 80% for the exact tests, a little under because they are cautious."""
    e = R["answers"]["ex2"]
    assert .72 < cp.fisher_power(round(e["separate"]), .05, .10)[0] < .81
    assert .72 < cp.sign_power(round(e["paired"]), .03, .08)[0] < .81


def test_ex3_by_long_multiplication():
    lam = (np.arange(20000) + .5) / 10000 - 1; w = np.ones_like(lam); out = [1.0]
    for _ in range(8): w = w * (1 + lam); out.append(w.mean())
    assert out[7] == pytest.approx(16, abs=.01) and out[8] > 20 and R["answers"]["ex3"]["first"] == 8


def test_ex4_by_exact_recursion():
    q = R["CB"]["p10"] + R["CB"]["p01"]
    a, b = cp.ever_reject(lambda x, y: cp.sign_p(x, y) <= .05, .5, 120)
    assert R["answers"]["ex4"]["1"]["value"] == pytest.approx(cp.over_pairs(a + b, 500, q)[0], abs=.015)
    assert R["answers"]["ex4"]["500"]["value"] == pytest.approx(sum(cp.sign_power(500, q / 2, q / 2)), abs=.01)
