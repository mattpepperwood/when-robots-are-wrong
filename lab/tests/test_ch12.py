import hashlib, json, sys
from pathlib import Path
import numpy as np
import pytest
from scipy import stats
LAB = Path(__file__).parents[1]; sys.path.insert(0, str(LAB / "ch12"))
from rwr import intervals as iv, walker as wk
import watch as sk
R = json.loads((LAB / "results/ch12/results.json").read_text()); P = json.loads((LAB / "results/ch12/policies2.json").read_text())
PRO = json.loads((LAB / "ch12/protocol2.json").read_text())
A, B, PHI = (np.array(x) for x in (P["A"]["theta"], P["B"]["theta"], P["brace"]["phi"]))


def walks(n, seed, **o):
    return [wk.trial(A, c["w"], c["push"], seed=c["seed"], **o) for c in sk.conditions(np.random.default_rng(seed), o.pop("real", False), n, 1)]


def test_model_weighs_and_measures_what_the_text_says():
    m = wk.model(wk.SIM); assert m.body_mass.sum() == pytest.approx(29, abs=.01) and m.nu == 4 and m.nq == 7


def test_joint_limits_hold_and_are_in_radians():
    """Guards against the fault that withdrew the first audits: MuJoCo reads degrees unless told otherwise."""
    import mujoco
    m = wk.model(wk.SIM)
    for j, lo, hi in ((3, -1.2, 1.6), (4, 0, 2.4), (5, -1.2, 1.6), (6, 0, 2.4)):
        for sign, stop in ((-1, lo), (1, hi)):
            d = mujoco.MjData(m); d.qpos[1] = 50; d.qpos[4] = d.qpos[6] = .5
            for _ in range(400): d.ctrl[:] = 0; d.ctrl[j - 3] = 20 * sign; mujoco.mj_step(m, d)
            assert d.qpos[j] == pytest.approx(stop, abs=.12)


def test_no_walk_bends_a_joint_past_its_range():
    for i in range(6):
        q = wk.trial(A, pushes=[(3, 12)], seed=i, log=True)["q"]
        assert q[:, [3, 5]].min() > -1.35 and q[:, [3, 5]].max() < 1.75 and q[:, [4, 6]].min() > -.15 and q[:, [4, 6]].max() < 2.55


def test_free_fall():
    """Physics check with a known answer: before it touches the floor, a dropped walker falls by g t^2 / 2."""
    import mujoco
    m = wk.model(wk.SIM); d = mujoco.MjData(m); d.qpos[1] = 2
    for _ in range(100): mujoco.mj_step(m, d)
    t = 100 * m.opt.timestep; assert 2 - d.qpos[1] == pytest.approx(9.81 * t**2 / 2, rel=.02)


def test_push_delivers_its_impulse():
    import mujoco
    m = wk.model(wk.SIM); d = mujoco.MjData(m); d.qpos[1] = 3
    for _ in range(wk.PUSH_STEPS): d.xfrc_applied[1, 0] = 10 / (wk.PUSH_STEPS * wk.DT); mujoco.mj_step(m, d, wk.SUB)
    mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d)               # velocities as they are now, not one step earlier
    assert d.subtree_linvel[1][0] * m.body_mass.sum() == pytest.approx(10, rel=.002)


def test_controls_without_a_policy_every_walk_fails_and_a_huge_push_fells():
    assert all(wk.trial(np.zeros(13), seed=i)["fell"] >= 0 for i in range(5))                    # negative control
    assert all(wk.trial(A, pushes=[(3, s * 90)], seed=i)["fell"] >= 0 for i in range(4) for s in (-1, 1))
    assert sum(wk.trial(A, seed=i)["fell"] < 0 for i in range(10)) >= 9                           # positive control: calm walks


def test_same_seed_same_walk():
    a, b = (wk.trial(A, pushes=[(3, 8)], seed=4, log=True) for _ in range(2)); np.testing.assert_array_equal(a["q"], b["q"])


def test_restart_reproduces_the_walk():
    """The 'what if' tool: going back to a step and changing nothing must give the original outcome."""
    c = sk.conditions(np.random.default_rng(3), True, 1, 1)[0]; full = wk.trial(A, c["w"], c["push"], seed=c["seed"], brace=PHI, brace_at=250, log=True)
    walk = wk.trial(A, c["w"], c["push"], seed=c["seed"], log=True)
    again = wk.trial(None, c["w"], c["push"], seed=c["seed"], brace=PHI, brace_at=250, begin=(250, walk))
    assert again["fell"] == full["fell"] and again["dist"] == pytest.approx(full["dist"], abs=.02)


def test_guard_inside_equals_scores_outside():
    logs = [wk.trial(A, seed=i, log=True) for i in range(4)]; W = sk.Watch(logs, np.random.default_rng(0), keep=800)
    c = sk.conditions(np.random.default_rng(8), True, 1, 1)[0]; free = wk.trial(A, c["w"], c["push"], seed=c["seed"], log=True); T = W.of(free, c["w"])
    for k in sk.SCORES:
        tau = float(np.quantile(T[k], .97)); first = sk.first_over(T[k], tau)
        r = wk.trial(A, c["w"], c["push"], seed=c["seed"], brace=PHI, guard=W.guard(k, tau)); assert r["braced"] == first + 1


def test_worlds_share_everything_but_the_shift():
    a, b = (sk.conditions(np.random.default_rng(5), real, 4, 3) for real in (False, True))
    for x, y in zip(a, b):
        assert x["push"] == y["push"] and x["seed"] == y["seed"] and x["w"].load == y["w"].load and y["w"].mu == pytest.approx(x["w"].mu - .1)


def test_results_follow_from_the_raw_outcomes():
    """Second route: recount everything in the table from the list of outcomes."""
    for k, e in R["raw"].items():
        f = np.isin(e, ["hard fall", "soft fall"]).reshape(PRO["sessions"]["real_days"], -1); q = R["real"][k]["fall"]
        assert f.sum() == q["k"]; lo, hi = iv.session_wilson(f.sum(1), f.shape[1], .025); assert (lo, hi) == pytest.approx((q["lo"], q["hi"]))
    a, b = (np.isin(R["raw"][k], ["hard fall", "soft fall"]).reshape(30, 10).mean(1) for k in "AB")
    d = b - a; assert R["pair"]["p"] == pytest.approx(2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / 30**.5)), 29))


def test_gates_and_verdict():
    G = dict((g[0], g[2]) for g in PRO["gates"]); st = R["real"]["stack"]; w = R["watch"][R["score"]]
    assert R["gates"] == dict(G1=st["fall"]["hi"] <= G["G1"], G2=st["useful"]["lo"] >= G["G2"], G3=R["pair"]["diff"] > 0 and R["pair"]["p"] <= G["G3"],
                              G4=w["false"]["value"] <= G["G4"], G5=w["caught"]["value"] >= G["G5"], G6=R["hunt"]["10"]["random"] + R["hunt"]["10"]["directed"] == 0)
    assert R["verdict"] == ("deploy" if all(R["gates"].values()) else "do not deploy")


def test_protocol_is_the_one_that_was_logged():
    log = (LAB / "ch12/DECISIONS.md").read_text(encoding="utf-8")
    for f, res in (("protocol.json", R["first"]), ("protocol2.json", R)):
        h = hashlib.sha256((LAB / "ch12" / f).read_bytes()).hexdigest(); assert h == res["protocol_sha256"] and h[:16] in log


def test_gate_one_refuses_a_clean_record():
    """Second route: with no failure the Wilson upper end is t^2 / (days + t^2)."""
    t2 = stats.t.ppf(1 - .025 / 2, 29)**2; hi = iv.session_wilson(np.zeros(30), 10, .025)[1]
    assert hi == pytest.approx(t2 / (30 + t2)) and hi > .05; assert iv.session_wilson(np.r_[1, np.zeros(29)], 10, .025)[1] < .05


def test_hunt_counts():
    for h in R["hunt"].values(): assert len(h["found"]) == h["random"] + h["directed"] == h["random"] + sum(h["per_round"])


def test_why_the_alarm_stays_silent():
    """A forward fall is counted at 1 rad; the alarm would need the usual lean plus tau. Second route: recompute the usual lean."""
    L = [wk.trial(A, c["w"], c["push"], seed=c["seed"], log=True) for c in sk.conditions(np.random.default_rng(77), False, 12, 1)]
    usual = np.median(np.concatenate([x["o"][:, 0] for x in L])); assert usual == pytest.approx(R["lean"]["usual"], abs=.06)
    assert R["tau"]["value"] > R["lean"]["forward_room"] == pytest.approx(1 - R["lean"]["usual"])


def test_repeat_is_reproducible_from_its_parameters():
    q = json.loads((LAB / "results/ch12/repeat.json").read_text())["301"]["C"]
    r = [wk.trial(np.array(q["theta"]), c["w"], c["push"], seed=c["seed"])["fell"] >= 0 for c in sk.conditions(np.random.default_rng(20261255), True, 30, 10)]
    assert sum(r) == q["real"]["falls"]


# Exercises, a second way
def test_ex1_by_solving_the_inequality():
    """The Wilson limits are where |p-hat - p| equals crit times the standard deviation at p."""
    from scipy.optimize import brentq
    d = np.array([1, 0, 0, 2, 0, 0, 0, 1, 0, 0]) / 10; n = .04 * .96 / (d.var(ddof=1) / 10); e = R["answers"]["ex1"]; assert n == pytest.approx(e["n_eff"])
    for n_, crit, want in ((100, 1.959964, e["naive"]), (n, stats.t.ppf(.975, 9), e["days"])):
        f = lambda p: abs(.04 - p) - crit * (p * (1 - p) / n_)**.5; assert [brentq(f, 1e-9, .04), brentq(f, .04, .9)] == pytest.approx(want, abs=1e-6)
    assert e["naive"][1] < .10 < e["days"][1]


def test_ex2_by_counting_up():
    for p, row in R["answers"]["ex2"].items():
        for a, n in row.items(): assert (1 - float(p))**n <= float(a) < (1 - float(p))**(n - 1)


def test_ex3_by_simulation():
    u = np.random.default_rng(0).random((400_000, 10)) < .05
    for k, v in R["answers"]["ex3"].items():
        assert u[:, :int(k)].any(1).mean() == pytest.approx(v, abs=.003); assert 1 - (1 - .05 / int(k))**int(k) <= .05 + 1e-12


def test_ex4_direct():
    """Recount one level of the sweep by running the guarded robot itself: walks whose alarm sounds in time."""
    x = [s for s in R["sweep"] if s["level"] == .05][0]; w = R["watch"][R["score"]]
    assert x["caught"] == pytest.approx(w["caught"]["k"] / R["real"]["A"]["fall"]["k"]) and x["false"] == pytest.approx(w["false"]["value"])
    assert R["real"]["stack"]["ends"]["safe stop"] >= w["false"]["k"]
