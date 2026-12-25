import importlib.util, json
from pathlib import Path
import numpy as np
from rwr import rover as rv
LAB = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("run07", LAB / "ch07/run.py"); run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
R = json.loads((LAB / "results/ch07/results.json").read_text()); A, M = R["answers"], R["monitors"]


def test_ex1_by_stepping():
    for g in (.95, 1.0, 1.05):
        y, first = 0.0, None
        for n in range(1, 2001):
            y = g * y + .01
            if n == 100: assert abs(y - A["ex1"]["at100"][str(g)]) < 1e-9
            if first is None and y >= .5 - 1e-9: first = n
        assert first == A["ex1"]["reach"][str(g)]


def test_ex2_by_simulation():
    rng = np.random.default_rng(1)
    for H in (100, 400):
        slip = rng.geometric(.001, 400_000)                       # step of the first mistake
        assert abs(np.maximum(H - slip + 1, 0).mean() / A["ex2"][str(H)]["exact"] - 1) < .02


def test_ex3_by_simulation():
    rng = np.random.default_rng(2)
    assert abs((rng.binomial(400, .01, 200_000) > 0).mean() - A["ex3"]["trip"]) < .002
    assert abs((rng.binomial(400, A["ex3"]["step"], 400_000) > 0).mean() - .05) < .002


def test_control_the_demonstrator_never_gets_lost():
    rng = np.random.default_rng(3)
    for floor in (run.SMOOTH, run.ORDINARY):
        assert (run.first_lost(run.drive(rv.path_expert, rng, 100, 600, floor)) < 0).all()


def test_control_random_steering_gets_lost():
    rng = np.random.default_rng(4)
    r = run.drive(lambda o, t: rng.normal(0, .5, len(o)), rng, 100, 600, run.SMOOTH)
    assert (run.first_lost(r) >= 0).mean() > .95


def test_response_of_the_demonstrator_is_its_gain():
    assert abs(run.response(lambda o, t: rv.path_expert(o)) - 2.0) < .01


def test_prediction_error_is_zero_without_bumps_and_sees_a_jump():
    s = np.array([[0., 0, rv.path_heading(0.)]] * 2); push = np.zeros((60, 2, 3)); push[30, 1, 1] = .2
    w = run.Watched.surprise(rv.rollout(rv.path_expert, s, 60, push=push, post=False), 10)
    assert w[:, 0].max() < 1e-9 and w[:31, 1].max() < 1e-9 and abs(w[31, 1] - .2) < 1e-9


def test_false_alarms_on_normal_trips_are_near_the_target():
    for m in run.MONITORS:
        for row in M["table"]["normal"][m]:
            if row["fa"] >= .02: assert abs(row["any_alarm"] - row["fa"]) < .03


def test_braking_verdict_against_stepped_braking():
    """Second route: brake step by step from states near the edge instead of using the stopping-distance formula."""
    W = run.Watched(np.random.SeedSequence(77)); saved = lost = 0
    for kind in ("knock", "slip", "stuck"):
        r, _ = W.trip(kind, 200); ok = rv.can_stop(r["s"])
        for i in np.flatnonzero(r["t_fell"] >= 0)[:20]:
            for back in range(1, 30, 3):
                t = np.full(200, run.NEVER); t[i] = r["t_fell"][i] - back
                x, v = r["s"][t[i], i].copy(), rv.SPEED
                while v > 0: x[:2] += 1e-3 * v * np.array([np.cos(x[2]), np.sin(x[2])]); v -= 1e-3 * rv.BRAKE
                if abs(rv.edge_distance(x)) < .002: continue
                verdict = run.braking_works(ok, t); assert verdict[i] == (not rv.fell(x)) and verdict.sum() <= 1
                saved += verdict[i]; lost += not verdict[i]
    assert saved > 20 and lost > 20
