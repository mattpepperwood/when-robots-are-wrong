import importlib.util, itertools, json
from pathlib import Path
import numpy as np, pytest
from scipy import stats
from rwr import rover as rv, rover_policy as rp, stack as K
LAB = Path(__file__).parents[1]; R = json.loads((LAB / "results/ch11/results.json").read_text())
_s = importlib.util.spec_from_file_location("ch11run", LAB / "ch11/run.py"); C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)


@pytest.fixture(scope="module")
def S(): return K.Stack(np.random.default_rng(5), calibration=200)


def rough(g, n, scale=1.5): return g.normal(size=(n, K.DIM)) * scale, C.bumps(g, n)


def test_fast_network_matches_the_ensemble():
    g = np.random.default_rng(0); s, u = rp.laps(g); e, _ = rp.learn(g, s, u, M=5); np.testing.assert_allclose(K.Fast(e)(rp.features(s)), e.members(rp.features(s)).T, atol=2e-3)


def test_skipping_harmless_trips_changes_nothing(S):
    z, b = rough(np.random.default_rng(1), 400); a, q = S.run(z, b), S.run(z, b, full=True)
    assert a["fail"].any() and (a["fail"] == q["fail"]).all()


def test_monitored_trip_replayed_step_by_step(S):
    """Second route: drive on alone, brake by hand at the reported step, and see where the rover ends."""
    z, b = rough(np.random.default_rng(2), 300); r = S.run(z, b, full=True); s = r["r"]["s"]
    for i in range(300):
        t, fell = r["stop"][i], r["r"]["t_fell"][i]
        if fell >= 0 and fell <= t: bad = True
        elif t >= K.STEPS: bad = False
        else:
            p, v, bad = s[t, i].copy(), 1.0, False
            while v > 0: p[:2] += (v * .001 - .001**2) * np.array([np.cos(p[2]), np.sin(p[2])]); v -= .002; bad |= p[1] < rv.CLIFF_Y - 1e-3
        assert bad == r["fail"][i] or abs(rv.edge_distance(s[min(t, K.STEPS), i]) + .25 * min(np.sin(s[min(t, K.STEPS), i, 2]), 0)) < 3e-3


def test_no_bad_luck_no_failure_and_same_bumps_same_trip(S):
    g = np.random.default_rng(3); z = C.forced([], 200, g); b = C.bumps(g, 200); r = S.run(z, b, full=True); assert not r["fail"].any() and (r["stop"] < K.NEVER).mean() < .2
    np.testing.assert_array_equal(r["low"], S.run(z, b, full=True)["low"])


def test_importance_sampling_on_a_problem_with_a_known_answer():
    """Two rare corners. One sampler per corner is right; a sampler that knows one corner misses about half and looks sure."""
    truth = 2 * stats.norm.sf(2.5)**2; f = lambda z: ((z[:, 1] > 2.5) & (z[:, 5] > 2.5)) | ((z[:, 2] > 2.5) & (z[:, 6] > 2.5)); g = np.random.default_rng(4)
    z, _, w = C.weighted(g, C.pair_parts([("bias", "shove"), ("drift", "spin")]), 20000); a = C.summary(f(z), w); assert abs(a["p"] - truth) < 4 * a["se"] and a["se"] < .1 * truth
    z, _, w = C.weighted(g, C.pair_parts([("bias", "shove")]), 2000); b = C.summary(f(z), w); assert b["p"] < .7 * truth and b["p"] + 2 * b["se"] < truth
    assert abs(w.mean() - 1) < .1


def test_every_ingredient_alone_is_survived():
    assert all(s["fails"] == 0 for s in R["singles"]) and len(R["pairs"]) == 15


def test_brute_force_against_weighted_estimate():
    P, B = R["pooled"]["pairs"], R["brute"]; assert abs(P["p"] - B["p"]) < 3 * np.hypot(P["se"], (B["p"] / B["n"])**.5)
    assert sum(B["causes"].values()) == B["fails"] and R["hunts"][0]["rounds"][-1]["hit"] > 20 * B["p"]


# ---- answers, second route ----
def test_ex1():
    A = R["answers"]["ex1"]; g = np.random.default_rng(0); assert abs(A["p"] - 9e-5) < 1e-12
    sims = np.array([(g.random(200) < .225).sum() / 200 * 4e-4 for _ in range(20000)]); assert abs(sims.std() / 9e-5 - A["rel"]) < .005
    assert abs((A["p"] * (1 - A["p"]) / A["brute"])**.5 / A["p"] - A["rel"]) < 1e-3


def test_ex2():
    for n in (6, 20):
        for k, q in ((2, "two"), (3, "three")): assert sum(1 for _ in itertools.combinations(range(n), k)) == R["answers"]["ex2"][str(n)][q]


def test_ex3():
    A = R["answers"]["ex3"]; assert abs(A["before"] - .0025) < 1e-12 and abs(A["after"] / A["before"] - .2) < 1e-9 and A["replay"] == .95
