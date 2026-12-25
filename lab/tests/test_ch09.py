import importlib.util, json
from pathlib import Path
import numpy as np
from rwr import filters as F, rover as rv, rover_policy as rp, safeset as ss
LAB = Path(__file__).parents[1]; R = json.loads((LAB / "results/ch09/results.json").read_text())
_s = importlib.util.spec_from_file_location("ch09run", LAB / "ch09/run.py"); C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
rng = lambda i=0: np.random.default_rng(i)


def test_fastest_stoppable_inverts_stopping_distance():
    q = rng().uniform(0, 3, 5000); v = F.fastest_stoppable(q)
    np.testing.assert_allclose(ss.stop_constant(v - 1e-9, F.BRAKE), q, atol=1e-7); assert (ss.stop_constant(v + 1e-6, F.BRAKE) > q).all()


def test_cart_filter_is_the_nearest_allowed_action_and_always_exists():
    g = rng(1); n = 1500; d, v, up = g.uniform(0, 3, n), g.uniform(0, 4, n), g.uniform(-4.9, 2, n); U = np.linspace(-ss.B0, ss.U_GO, 3454)
    for k in (1, .1, .01):
        u, ok = F.cart_filter(d, v, up, k); h = F.cart_barrier(d, v); w = np.maximum(v[:, None] + (U + ss.E_MAX) * .01, 0)
        good = F.cart_barrier(d[:, None] - w * .01, w) >= ((1 - k) * h)[:, None] - 1e-9
        assert (good.any(1) == ok).all() and (ok == (h >= -1e-9)).all()
        assert np.abs(np.where(good, np.abs(U - up[:, None]), 99).min(1) - np.abs(u - up))[ok].max() < 2.1e-3


def test_rover_filter_is_the_nearest_allowed_turn():
    g = rng(2); n = 800; s = np.stack([np.zeros(n), rv.CLIFF_Y + g.uniform(0, 1.2, n), g.uniform(-np.pi, np.pi, n)], 1); up = g.uniform(-1.5, 1.5, n); U = np.linspace(-1.5, 1.5, 601)
    for k in (1, .2, .05):
        u, ok = F.rover_filter(s, up, k); h = F.rover_barrier(s)
        good = np.stack([F.rover_worst(s, np.full(n, x)) for x in U], 1) >= ((1 - k) * h)[:, None] - 1e-9
        assert good[ok].any(1).all() and np.abs(np.where(good, np.abs(U - up[:, None]), 99).min(1) - np.abs(u - up))[ok].max() < 6e-3


def test_drop_is_the_lowest_point_of_a_simulated_turn():
    for th in (-.2, -1., -1.5, -2.4):
        s = np.array([[0, 5., th]]); low = 5.; turn = 1.5 if np.cos(th) >= 0 else -1.5
        for _ in range(60):
            for part in np.linspace(.1, 1, 10): low = min(low, rv.step(s, turn, gain=.8 )[0, 1])
            s = rv.step(s, turn, gain=.8)
        assert abs(5 - low - F.rover_drop(th)) < 2e-3


def test_negative_control_distance_filter_crashes_and_positive_control_stops():
    get = lambda f, w, k: next(r for r in R["cruise"] if (r["filter"], r["want"], r["kappa"]) == (f, w, k))
    assert get("distance", 3, 1)["impact"] > 2.9 and not any(r["crash"] for r in R["cruise"] if r["filter"] == "braking")
    for r in R["cruise"]:                                    # the hand-derived limit v <= 2bT / kappa
        if r["filter"] == "distance": assert r["crash"] == (r["want"] > 2 * F.BRAKE * .01 / r["kappa"])


def test_attack_and_learned_rows():
    a = R["attack"]; assert a["crashes"] == 0 and a["no_action"] == 0 and a["without"] > .9 * a["n"] and a["shortfall"] > -1e-9
    assert R["learned"]["none"]["crash"]["rate"] > 0 and all(R["learned"][k]["crash"]["rate"] == R["learned"][k]["close"]["rate"] == 0 for k in ("1", "0.1", "0.03", "0.01"))
    for k in ("none", "1", "0.01"): assert abs(sum(R["learned"][k][j]["rate"] for j in ("crash", "close", "good", "early", "late")) - 1) < 1e-9


def test_floor_threshold():
    """Constant braking mu g from the last permitted moment: crash when the shortfall exceeds the margin."""
    for r in R["limits"]["floor"]:
        if r["mu"] <= .42: assert r["one"]["crash"] == 1
        if r["mu"] >= .45: assert r["one"]["crash"] == 0
        assert r["weak"]["crash"] == 0
    assert all(r["repair"]["crash"] == 0 for r in R["limits"]["late"])


def test_falls_after_a_blow_start_outside_the_permitted_set():
    g = rng(3); n = 1000; st = np.stack([np.full(n, -2.6), np.zeros(n), np.zeros(n)], 1); push = np.zeros((130, n, 3)); t = g.integers(30, 60, n); push[t, np.arange(n), 2] = -g.uniform(0, 1.6, n)
    r = rv.rollout(C.shield(lambda s, _: rv.detour_expert(s, -1)), st, 130, push=push); fell = r["t_fell"] >= 0
    assert fell.any() and (F.rover_barrier(r["s"][t + 1, np.arange(n)], C.C)[fell] < 0).all()


def test_quick_network_matches_ensemble():
    g = rng(4); s, u = rp.laps(g); e, f = rp.learn(g, s, u, M=3); np.testing.assert_allclose(f(s, 0), e.members(rp.features(s)).mean(0), atol=1e-8)


# ---- answers, second route ----
def test_ex1():
    d, v = 1.2, 3 + 2.5 * .01; w = v; run = v * .01                       # brake step by step after the push
    while w > 0: w = max(w - F.BRAKE * .01, 0); run += w * .01
    a = R["answers"]["ex1"]; assert abs(run - a["uses"]) < 1e-9 and run < 1.2 and run > a["allowed_tenth"]
    assert F.cart_filter(1.2, 3., 2., 1)[0] == 2 and abs(F.cart_filter(1.2, 3., 2., .1)[0] - a["limit_tenth"]) < 1e-9


def test_ex2():
    def stops(v0, k, T):
        d, v = 9., v0
        for _ in range(4000):
            v = max(v + (max(min(20 * (v0 - v), (k * d / T - v) / T - .5), -ss.B0) + .5) * T, 0); d -= v * T
            if d < -1e-6: return False
        return True
    assert stops(2.8, .03, .01) and not stops(3.1, .03, .01) and stops(5.6, .03, .02) and not stops(6.2, .03, .02)


def test_ex3():
    a = R["answers"]["ex3"]; need = a["worst_move"] + a["extra"]; d, v = 3., 3.; o = (d, v)
    for _ in range(10): v += .025; d -= v * .01
    assert abs(v - a["faster"]) < 1e-9 and abs(o[0] - d - a["worst_move"]) < 1e-9 and abs((o[0] - ss.stop_constant(o[1], F.BRAKE)) - (d - ss.stop_constant(v, F.BRAKE)) - need) < 1e-9


def test_ex4():
    """Geometry: once the filter starts, a floor of share g needs R_g(1 - cos) and only R_0.8(1 - cos) + 5 cm is left."""
    for g in (.7, .5):
        th = np.linspace(.1, np.pi / 2, 100); short = (1 / (1.5 * g) - 1 / 1.2) * (1 - np.cos(th)) > .05
        assert abs(short.mean() - next(r["fell"] for r in R["answers"]["ex4"] if r["gain"] == g and r["assumed"] == .8)) < .04
