import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).parents[1]; sys.path.insert(0, str(LAB / "ch05"))
from rwr import rover as rv
from rwr.ensemble import EULER, Ensemble
import importlib.util
spec = importlib.util.spec_from_file_location("run05", LAB / "ch05/run.py"); run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
R = json.loads((LAB / "results/ch05/results.json").read_text())


def test_log_chi_square_constant():
    z = np.random.default_rng(0).normal(size=2_000_000)
    assert abs(np.log(z**2).mean() + EULER) < .005


def test_total_variance_splits_exactly():
    """Drawing a member, then a reading, has the variance the formula promises."""
    rng = np.random.default_rng(1); mu, sd = np.array([1.0, 1.2, 1.7]), np.array([.3, .4, .5])
    y = rng.normal(mu[k := rng.integers(0, 3, 4_000_000)], sd[k]); a = R["answers"]["ex1"]
    assert abs(y.mean() - a["mean"]) < .002 and abs(y.std() - a["total"]) < .002
    assert abs(np.hypot(a["sd_n"], a["sd_e"]) - a["total"]) < 1e-12


def test_ex2_by_simulation():
    rng = np.random.default_rng(2); a = R["answers"]["ex2"]
    y = np.where(rng.random(4_000_000) < .7, .8, -.8) + .1 * rng.normal(size=4_000_000)
    assert abs(y.mean() - a["mean"]) < .002 and abs(y.std() - a["total"]) < .002


def test_ex3_by_simulation():
    rng = np.random.default_rng(3); y = 1 + .2 * rng.normal(size=(200_000, 100)); m = y.mean(1)
    assert abs(m.std() - .02) < 2e-4
    np.testing.assert_allclose((y + .05).mean(1).std(), m.std(), atol=1e-12)


def test_ex4_rows_recount():
    for x in R["answers"]["ex4"] + R["rover"]["rows"]:
        assert abs(np.mean(x["per_set"]) - x["lost"]) < 1e-12 and x["lo"] <= x["lost"] <= x["hi"]


def test_the_two_gears_agree_wherever_there_is_data():
    u = run.gear_commands(np.random.default_rng(4), 100_000)
    assert not ((u > .1) & (u < .6)).any()
    assert abs(run.gear(u) - run.gear(u, True)).max() < 0.0016


def test_shifting_every_reading_leaves_disagreement_alone():
    rng = np.random.default_rng(5); u, y = run.gear_draw(rng); e = Ensemble(rng); g = run.GRID[:, None]
    a = e.fit(u[:, None], y, rng).members(g).std(0); b = e.fit(u[:, None], y + .5, rng, index=e.index).members(g).std(0)
    assert abs(a - b).max() < .02                    # exact without the small penalty
    e.lam = 1e-9
    a = e.fit(u[:, None], y, rng, index=e.index).members(g).std(0); b = e.fit(u[:, None], y + .5, rng, index=e.index).members(g).std(0)
    assert abs(a - b)[run.IN_DATA].max() < 1e-3


def test_positive_control_full_data_covers_the_worn_tooth():
    """Close the hole and record the worn gear: the ensemble now follows the dip far better than before."""
    rng = np.random.default_rng(6); u = rng.uniform(-1, 1, 1000)
    y = run.gear(u, True) + run.gear_noise(u) * rng.normal(size=1000)
    m = Ensemble(rng, scale=6.0, lam=1e-5).fit(u[:, None], y, rng).members(np.array([[.35]])).mean()
    assert abs(m - run.gear(.35, True)) < .15


def test_negative_control_no_noise_no_doubt():
    rng = np.random.default_rng(7); u = np.linspace(-1, 1, 200)
    e = Ensemble(rng).fit(u[:, None], 2 * u + 1, rng)
    assert e.members(u[:, None]).std(0).max() < .02


def test_stopping_distance_against_closed_form():
    exact = -2 * np.log(1 - .25 * run.V**2 / 5.2)
    np.testing.assert_allclose(run.stopping(run.brake(run.V)), exact, atol=1e-4)


def test_spread_adds_up():
    s = {k: np.array(v) for k, v in R["rover"]["spread"].items()}
    np.testing.assert_allclose(s["total"] ** 2, s["within"] ** 2 + s["between"] ** 2, atol=1e-9)


def test_control_one_sided_demonstrators_make_averaging_safe():
    rng = np.random.default_rng(8); demo = run.demonstrate(rng, 1.0)
    P = run.Policies.__new__(run.Policies)
    x = (demo["s"][:run.T:2] / run.SCALE).reshape(-1, 3); y = np.stack([demo["u"][t:t + run.K].T for t in range(0, run.T, 2)]).reshape(-1, run.K)
    P.avg = Ensemble(rng, dim=3, M=3, width=60, scale=1.5, lam=1e-4).fit(x, y, rng)
    r = rv.rollout(P.plan("average", 40, rng, 300), run.starts(rng, 300), run.T)
    assert ((r["t_hit"] >= 0) | (r["t_fell"] >= 0)).mean() < .02
