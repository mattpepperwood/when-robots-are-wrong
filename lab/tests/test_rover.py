import time
import numpy as np
from rwr import rover as rv


def test_constant_turn_draws_a_circle():
    s = np.array([[0., 0., 0.]])
    for _ in range(37):
        s = rv.step(s, 1.0)
    a = 37 * rv.DT                      # radius = speed / turn = 1 m
    np.testing.assert_allclose(s[0], [np.sin(a), 1 - np.cos(a), a], atol=1e-12)


def test_step_matches_fine_euler():
    s, u = np.array([.3, -.2, .8]), -1.2
    x, y, p = s
    N = 20000
    for _ in range(N):
        h = rv.DT / N
        x, y, p = x + h * np.cos(p + u * h / 2), y + h * np.sin(p + u * h / 2), p + u * h
    np.testing.assert_allclose(rv.step(s, u), [x, y, p], atol=1e-9)


def test_limits_gain_and_mirror():
    s = np.array([0., .1, .2])
    np.testing.assert_allclose(rv.step(s, 99.), rv.step(s, rv.TURN_MAX))
    np.testing.assert_allclose(rv.step(s, 1., gain=.5), rv.step(s, .5))
    m = np.array([1, -1, -1])
    np.testing.assert_allclose(rv.step(s * m, -.7), rv.step(s, .7) * m)


def test_hazards_and_freeze():
    r = rv.rollout(lambda o, t: np.zeros(len(o)), [[-2., 0, 0], [-2, .01, -np.pi / 2], [-2, 1, 0]], 100)
    first = r["t_hit"][0]
    assert abs(-2 + first * rv.DT + rv.POST_R + rv.BODY_R) <= rv.DT + 1e-9
    assert r["t_fell"][1] == int((.01 - rv.CLIFF_Y) / rv.DT) + 1
    assert r["t_hit"][2] == r["t_fell"][2] == -1
    assert (r["s"][first:, 0] == r["s"][first, 0]).all()


def test_can_stop_against_stepped_braking():
    rng = np.random.default_rng(1)
    s = np.stack([np.zeros(2000), rng.uniform(rv.CLIFF_Y, rv.CLIFF_Y + .4, 2000), rng.uniform(-np.pi, np.pi, 2000)], 1)
    h, v, e = 1e-4, rv.SPEED, s.copy()
    while v > 0:
        e = e + h * v * np.stack([np.cos(s[:, 2]), np.sin(s[:, 2]), 0 * s[:, 2]], 1)
        v -= rv.BRAKE * h
    assert (rv.can_stop(s) == ~rv.fell(e)).mean() > .998


def test_experts_do_their_jobs():
    r = rv.rollout(rv.path_expert, [[0, .1, .5], [0, -.1, .4]], 1200, post=False)
    assert np.abs(r["s"][100:, :, 1] - rv.path_y(r["s"][100:, :, 0])).max() < .02
    side = np.array([1, -1])
    r = rv.rollout(lambda o, t: rv.detour_expert(o, side), [[-3., 0, 0]] * 2, 120)
    assert (r["t_hit"] == -1).all() and (np.sign(r["s"][60, :, 1]) == side).all()
    np.testing.assert_allclose(r["s"][:, 0, 1], -r["s"][:, 1, 1], atol=1e-9)


def test_glitch_freezes_then_releases():
    g = rv.Glitch(np.random.default_rng(0), .05, 6)
    r = rv.rollout(rv.path_expert, np.zeros((50, 3)), 200, sense=g, post=False, cliff=False)
    on = np.array(g.active)
    assert .1 < on.mean() < .5
    assert (r["obs"][~on] == r["s"][:-1][~on]).all()
    t, i = np.argwhere(on[1:] & on[:-1])[0]
    assert (r["obs"][t, i] == r["obs"][t + 1, i]).all()


def test_speed():
    t = time.time()
    rv.rollout(rv.path_expert, np.zeros((2000, 3)), 400, post=False)
    assert time.time() - t < 4          # 500 rollouts of 20 s per second, or better
