"""Second, independent route to each exercise answer and key claim (no use of rwr.intervals formulas)."""
import json
from pathlib import Path
import numpy as np
from scipy import optimize, stats
R = json.loads((Path(__file__).parents[1] / "results/ch02/results.json").read_text())


def test_ex1_by_root_finding():
    g = lambda p: abs(.1 - p) - stats.norm.ppf(.975) * np.sqrt(p * (1 - p) / 20)
    np.testing.assert_allclose(R["answers"]["ex1"], [optimize.brentq(g, 1e-6, .1), optimize.brentq(g, .1, .9)], atol=1e-6)


def test_ex2_by_counting():
    n = next(n for n in range(1, 1000) if stats.binom.cdf(0, n, .01) <= .05)
    assert n == R["answers"]["ex2"] == 299


def test_ex3_by_simulation():
    """Beta-binomial days with r = 0.3 at p = 0.1: variance of the overall rate gives n_eff."""
    rng, p, r = np.random.default_rng(3), .1, .3
    a, b = p * (1 - r) / r, (1 - p) * (1 - r) / r
    for D, m, key in ((8, 6, "base"), (10, 6, "sessions"), (8, 10, "trials"), (8, 2000, "ceiling")):
        k = rng.binomial(m, rng.beta(a, b, (200000, D))).sum(1)
        assert abs(p * (1 - p) / (k / (D * m)).var() / R["answers"]["ex3"][key] - 1) < .02


def test_design_effect_formula_matches_cart():
    for d in R["designs"]:
        assert abs(d["deff"] / d["deff_theory"] - 1) < .06


def test_example_by_hand():
    f = np.array(R["example"]["fails"]) / 10
    p, v = f.mean(), f.var(ddof=1)
    n, t = p * (1 - p) / (v / 5), stats.t.ppf(.975, 4)
    g = lambda q: abs(p - q) - t * np.sqrt(q * (1 - q) / n)
    np.testing.assert_allclose(R["example"]["session"], [optimize.brentq(g, 1e-9, p), optimize.brentq(g, p, 1 - 1e-9)], atol=1e-6)
