import numpy as np
from scipy import stats
from rwr import cart, intervals as iv


def test_intervals_match_scipy():
    for n in (1, 7, 10, 50):
        for k in range(n + 1):
            ref = stats.binomtest(k, n)
            for ours, name in ((iv.wilson, "wilson"), (iv.clopper_pearson, "exact")):
                r = ref.proportion_ci(0.95, name)
                np.testing.assert_allclose([float(x) for x in ours(k, n)], [r.low, r.high], atol=1e-9)


def test_wilson_solves_its_equation():
    lo, hi = iv.wilson(3, 20)
    for p in (lo, hi):
        assert abs(abs(3 / 20 - p) / np.sqrt(p * (1 - p) / 20) - stats.norm.ppf(.975)) < 1e-9


def test_effective_trials_limits():
    assert iv.effective_trials([5, 0, 0, 5], 5) == 4        # identical within a session
    assert iv.effective_trials([1, 1, 1, 1], 5) == 20       # no spread between sessions
    assert iv.effective_trials([0, 0, 0], 10) == 3


def test_stopping_distance_against_closed_form():
    w = np.array([1.5, 0, 0])
    mu, v = np.array([.4, .5, .6]), np.array([2., 2.5, 3.])
    np.testing.assert_allclose(cart.rollout(w, mu, v, 0.), 1.5 - v**2 / (2 * mu * cart.G), atol=v.max() * cart.DT * 1.01)


def test_policy_recovers_noise_free_teacher():
    v = np.linspace(1.5, 3, 30)
    w = cart.fit_policy(v, .1 + v**2 / 9.81)
    np.testing.assert_allclose(w, [.1, 0, 1 / 9.81], atol=1e-9)


def test_more_friction_never_hurts():
    w = np.array([.12, 0, 1 / 9.81])
    d = cart.rollout(w, np.linspace(.3, .7, 30), 2.5, 0.)
    assert (np.diff(d) >= -1e-12).all()


def test_control_no_session_effect_gives_nominal_coverage():
    """Positive control: independent trials, so session methods and Wilson should both hold."""
    rng = np.random.default_rng(5)
    f = rng.binomial(5, .3, (20000, 10))
    for lo, hi in (iv.wilson(f.sum(1), 50), iv.session_wilson(f, 5)):
        assert .93 < ((lo <= .3) & (.3 <= hi)).mean() < .985


def test_interval_that_counts_days_elsewhere_by_enumeration():
    """The lowest cell in the sweep over other robots, by listing every day's result (5 days x 10 trials)."""
    import itertools, json, math
    from pathlib import Path
    E = json.loads((Path(__file__).parents[1] / "results/ch02/results.json").read_text())["elsewhere"]
    C = np.array(E["designs"]["5"]); i, j = np.unravel_index(C.argmin(), C.shape); r, p = E["r"][i], E["p"][j]
    pm = stats.betabinom.pmf(np.arange(11), 10, p * (1 - r) / r, (1 - p) * (1 - r) / r)
    f = np.array(list(itertools.combinations_with_replacement(range(11), 5)))
    ways = np.array([math.factorial(5) / np.prod([math.factorial(c) for c in np.bincount(x)]) for x in f])
    lo, hi = iv.session_wilson(f, 10)
    assert abs((ways * pm[f].prod(1) * ((lo <= p) & (p <= hi))).sum() - C[i, j]) < .01


def test_closed_form_equals_simulator():
    rng = np.random.default_rng(7)
    w = cart.fit_policy(*cart.demonstrations(rng))
    mu, (v, e) = cart.draw_mu(rng, 50000), cart.draw_trials(rng, 50000)
    np.testing.assert_allclose(cart.final_distance(w, mu, v, e), cart.rollout(w, mu, v, e), atol=1e-9)
