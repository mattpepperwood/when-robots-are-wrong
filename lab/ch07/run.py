"""Chapter 7 experiments. One command, CPU only:  python ch07/run.py

A. A rover learns to follow a wavy path beside a cliff edge from three laps of driving. How do small errors grow,
   and what helps: more of the same laps, corrected laps, or untidy laps?
B. Three runtime monitors watch a policy that works. Four things go wrong. Which alarms come in time?
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import intervals as iv, output, rover as rv
from rwr.ensemble import Ensemble

SEED = 20261227
BUMPS = np.array([.004, .004, .01])        # ordinary floor: random push per step in p_x, p_y (m) and heading (rad)
SMOOTH, ORDINARY = .05, 1.0                # share of BUMPS felt
LAP, LAPS, HAND = 120, 3, .05              # steps in a lap (6 s, 6 m), laps demonstrated, unsteadiness of the hand (rad/s)
LOST = 0.5                                 # metres from the path


def features(o):
    k = 2 * np.pi / rv.PATH_L
    return np.stack([np.sin(k * o[..., 0]), np.cos(k * o[..., 0]), 2 * o[..., 1], o[..., 2]], -1)


def offset(s):
    return s[..., 1] - rv.path_y(s[..., 0])


def starts(rng, n):
    x = rng.uniform(0, rv.PATH_L, n)
    return np.stack([x, rv.path_y(x) + rng.normal(0, .0015, n), rv.path_heading(x) + rng.normal(0, .0015, n)], 1)


def drive(policy, rng, n, steps, floor):
    push = rng.normal(size=(steps, n, 3)) * BUMPS * floor
    return rv.rollout(policy, starts(rng, n), steps, push=push, post=False)


def label(r, rng):
    """States visited, with what the demonstrator would do in each."""
    s = r["s"][:-1].reshape(-1, 3)
    return s, rv.path_expert(s) + rng.normal(0, HAND, len(s))


def learn(rng, s, u, M=1):
    e = Ensemble(rng, dim=4, M=M, width=60, scale=1.0, lam=1e-6).fit(features(s), u, rng)
    return e, lambda o, t: e.members(features(o)).mean(0)


def corrected(rng, s, u, rounds, M=1):
    """DAgger: let the learned policy drive a lap, ask the demonstrator what they would have done, add it, relearn."""
    for _ in range(rounds):
        a, b = label(drive(learn(rng, s, u, M)[1], rng, 1, LAP, SMOOTH), rng)
        s, u = np.r_[s, a], np.r_[u, b]
    return s, u


# --- A. Imitation --------------------------------------------------------------------------------
KINDS = ("three", "six", "one_corrected", "three_corrected", "untidy")
TESTS = dict(smooth=(SMOOTH, None), ordinary=(ORDINARY, None), shove=(SMOOTH, (100, .3)))
SETS, TRIPS, STEPS = 60, 30, 600


def data_sets(rng):
    s, u = label(drive(rv.path_expert, rng, LAPS, LAP, SMOOTH), rng)
    a, b = label(drive(rv.path_expert, rng, LAPS, LAP, SMOOTH), rng)
    return dict(three=(s, u), six=(np.r_[s, a], np.r_[u, b]), one_corrected=corrected(rng, s, u, 1), three_corrected=corrected(rng, s, u, 3),
                untidy=label(drive(rv.path_expert, rng, LAPS, LAP, ORDINARY), rng))


def first_lost(r):
    bad = (np.abs(offset(r["s"])) > LOST) | rv.fell(r["s"])
    return np.where(bad.any(0), bad.argmax(0), -1)


def response(policy):
    """Extra turn per metre of sideways offset, averaged round the lap. The demonstrator's is k_y = 2, to the right."""
    x = np.linspace(0, rv.PATH_L, 61)[:-1]
    s = np.stack([x, rv.path_y(x), rv.path_heading(x)], 1); d = np.array([0, .1, 0])
    return float(((policy(s - d, 0) - policy(s + d, 0)) / .2).mean())


def one_set(seed):
    """One set of demonstrations: train the five policies and test each in three ways."""
    rng = np.random.default_rng(seed); D = data_sets(rng); out = {}
    demo = drive(rv.path_expert, rng, 20, LAP, SMOOTH)["s"][:-1].reshape(-1, 3)          # fresh states like the demonstrator's
    for k in KINDS:
        pol = learn(rng, *D[k])[1]
        push = rng.normal(size=(STEPS, len(TESTS), TRIPS, 3)) * BUMPS                        # the three tests side by side
        for j, (floor, shove) in enumerate(TESTS.values()):
            push[:, j] *= floor
            if shove: push[shove[0], j, :, 1] += shove[1] * rng.choice([-1, 1], TRIPS)
        r = rv.rollout(pol, starts(rng, len(TESTS) * TRIPS), STEPS, push=push.reshape(STEPS, -1, 3), post=False)
        lost = dict(zip(TESTS, first_lost(r).reshape(len(TESTS), TRIPS)))
        own = r["s"][:-1, :TRIPS]; grow = np.stack([np.abs(offset(own)).mean(1), np.abs(r["u"][:, :TRIPS] - rv.path_expert(own)).mean(1)])
        out[k] = dict(lost=lost, grow=grow, spread=np.abs(offset(D[k][0])).max(), seen=np.abs(pol(demo, 0) - rv.path_expert(demo)).mean(), response=response(pol))
    return out, {k: np.round(D[k][0], 4) for k in ("three", "one_corrected", "untidy")}


def imitation(seeds, pool):
    runs = list(pool.map(one_set, seeds)); first = runs[0][1]
    col = lambda key: {k: [x[0][k][key] for x in runs] for k in KINDS}
    seen, resp, spread, grow = col("seen"), col("response"), col("spread"), col("grow")
    t_lost = {(q, k): [x[0][k]["lost"][q] for x in runs] for q in TESTS for k in KINDS}
    out = dict(tests={}, seen={k: float(np.mean(v)) for k, v in seen.items()}, response={k: dict(mean=float(np.mean(v)), lo=float(np.min(v)), hi=float(np.max(v))) for k, v in resp.items()},
               spread={k: float(np.mean(v)) for k, v in spread.items()}, grow={k: np.median(v, 0) for k, v in grow.items()}, laps=first)
    for (q, k), v in t_lost.items():
        v = np.array(v); f = (v >= 0).sum(1); lo, hi = iv.session_wilson(f, TRIPS)
        out["tests"].setdefault(q, {})[k] = dict(lost=float((v >= 0).mean()), lo=lo, hi=hi, per_set=f / TRIPS, sets_any=int((f > 0).sum()),
            curve=[float(((v >= 0) & (v <= t)).mean()) for t in range(0, STEPS + 1, 20)])
    return out


def opener(seed):
    """The first demonstration set after which the three-lap policy loses some trips on a smooth floor but not all."""
    for s in seed.spawn(60):
        rng = np.random.default_rng(s); S, U = label(drive(rv.path_expert, rng, LAPS, LAP, SMOOTH), rng)
        st = rng.bit_generator.state; r = drive(learn(rng, S, U)[1], rng, 12, 300, SMOOTH); f = first_lost(r)
        if 3 <= (f >= 0).sum() <= 9:
            return dict(laps=np.round(S.reshape(LAP, LAPS, 3)[:, :, :2], 4), trips=np.round(r["s"][:, :, :2], 4), lost=f, fell=r["t_fell"])
    raise RuntimeError("no such set")


# --- B. Monitors ---------------------------------------------------------------------------------
W_STEPS, AHEAD, W_SETS, W_TRIPS, W_CAL = 400, 10, 10, 200, 400
LOOKS, NEVER = (1, 10, 30), 10 ** 6      # prediction lengths compared in the last exercise; 'no alarm'
EVENTS = ("normal", "shove", "knock", "slip", "drift", "stuck")
MONITORS = ("distance", "disagreement", "prediction")
FA = np.array([0, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3])


class Watched:
    """A policy that passed its acceptance test, with everything the monitors need."""
    def __init__(self, seed):
        rng = np.random.default_rng(seed); self.rng = rng; self.rejected = 0
        while True:
            s, u = corrected(rng, *label(drive(rv.path_expert, rng, LAPS, LAP, SMOOTH), rng), 3, M=5)
            self.e, self.policy = learn(rng, s, u, M=5)
            r = drive(self.policy, rng, 100, W_STEPS, ORDINARY)
            if (first_lost(r) < 0).all(): break
            self.rejected += 1
        self.tree = cKDTree(features(s))

    def trip(self, kind, n):
        rng = self.rng; t0 = rng.integers(100, 250, n); push = rng.normal(size=(W_STEPS, n, 3)) * BUMPS; gain, sense = 1.0, None
        if kind == "shove": push[t0, np.arange(n), 1] -= rng.uniform(.3, .6, n)             # sideways, towards the edge
        if kind == "knock": push[t0, np.arange(n), 2] -= rng.uniform(.8, 1.6, n)             # spun round towards the edge
        if kind == "slip":
            g = rng.uniform(0, .2, n); gain = lambda t: np.where(t >= t0, g, 1.0)            # the wheels turn, the rover hardly does
        if kind == "drift":
            rate = rng.uniform(.05, .15, n)                                                  # sideways reading slides, m/s
            sense = lambda s, t: s + np.stack([0 * rate, rate * np.maximum(t - t0, 0) * rv.DT, 0 * rate], 1)
        if kind == "stuck":
            held = {}
            def sense(s, t):
                held["o"] = np.where((t <= t0)[:, None], s, held.get("o", s)); return held["o"].copy()
        return rv.rollout(self.policy, starts(rng, n), W_STEPS, push=push, post=False, gain=gain, sense=sense), t0

    def scores(self, r, ahead=AHEAD):
        o = r["obs"]; T, n, _ = o.shape; F = features(o).reshape(-1, 4)
        return dict(distance=self.tree.query(F)[0].reshape(T, n), disagreement=self.e.members(F).std(0).reshape(T, n), prediction=self.surprise(r, ahead))

    @staticmethod
    def surprise(r, ahead):
        """Distance between the reading now and where the reading `ahead` steps ago, plus the commands since, says we should be."""
        o, u = r["obs"], r["u"]; T, n, _ = o.shape; q = o[:T - ahead].copy()
        for j in range(ahead): q = rv.step(q, u[j:T - ahead + j])
        z = o[ahead:] - q; z[..., 2] = rv.wrap(z[..., 2])
        return np.r_[np.zeros((ahead, n)), np.sqrt((z ** 2).sum(-1))]


def last_moment(r):
    """Last step from which braking still ends on solid ground, for trips that fall."""
    ok = rv.can_stop(r["s"]); return np.array([np.flatnonzero(ok[:t + 1, i])[-1] if t >= 0 else -1 for i, t in enumerate(r["t_fell"])])


def braking_works(ok, t, late=0):
    """Would braking `late` steps after an alarm at step t still end on solid ground? One answer per trip; no alarm = no."""
    s = np.minimum(t + late, len(ok) - 1); return (t < NEVER) & ok[s, np.arange(ok.shape[1])]


def alarm(w, tau):
    a = w > tau; return np.where(a.any(0), a.argmax(0), NEVER)


def one_watch(args):
    """One accepted policy, its thresholds from its own normal trips, and every event."""
    i, seed = args; W = Watched(seed); rec, ahead, replay, falls = {}, {}, {}, {}
    cal_r = W.trip("normal", W_CAL)[0]; cal = {m: v.max(0) for m, v in W.scores(cal_r).items()}
    tau = {m: np.quantile(v, 1 - FA) for m, v in cal.items()}; third = {m: np.quantile(v, 1 - .05 / 3) for m, v in cal.items()}
    cal_a = {a: np.quantile(W.surprise(cal_r, a).max(0), .95) for a in LOOKS}
    for k in EVENTS:
        r, t0 = W.trip(k, W_TRIPS); w = W.scores(r); f = r["t_fell"] >= 0; last = last_moment(r); falls[k] = f; ok = rv.can_stop(r["s"])
        for m in MONITORS:
            rec[k, m] = (np.stack([alarm(w[m], x) for x in tau[m]]), last, r["t_fell"], t0, ok)
        t = np.min([alarm(w[m], third[m]) for m in MONITORS], 0); rec[k, "any"] = (np.repeat(t[None], len(FA), 0), last, r["t_fell"], t0, ok)
        for a in LOOKS:
            t = alarm(W.surprise(r, a), cal_a[a]); ahead[k, a] = ((t < NEVER).sum(), (braking_works(ok, t) & f).sum(), f.sum())
        if i == 0 and k != "normal":
            pick = np.flatnonzero(f)[:3] if f.sum() >= 3 else np.arange(3)
            replay[k] = [dict(x=np.round(r["s"][::4, j, 0], 2), y=np.round(r["s"][::4, j, 1], 3), read=np.round(r["obs"][::4, j, 1], 3), start=int(t0[j]), fell=int(r["t_fell"][j]), last=int(last[j]),
                w={m: [float(f"{v:.3g}") for v in w[m][::4, j]] for m in MONITORS}, tau={m: [float(f"{v:.4g}") for v in tau[m]] for m in MONITORS},
                alarm={m: np.where((a := np.array([alarm(w[m][:, [j]], x)[0] for x in tau[m]])) < NEVER, a, -1) for m in MONITORS}) for j in pick]
    return dict(rec=rec, ahead=ahead, replay=replay, falls=falls, rejected=W.rejected, tau=[tau[m][5] for m in MONITORS])


def monitoring(seeds, pool):
    runs = list(pool.map(one_watch, enumerate(seeds))); replay = runs[0]["replay"]; delays = np.arange(0, 41, 2)
    rec = {q: [x["rec"][q] for x in runs] for q in runs[0]["rec"]}; ahead = {q: [x["ahead"][q] for x in runs] for q in runs[0]["ahead"]}
    fell = {k: [x["falls"][k] for x in runs] for k in EVENTS}; rejected = sum(x["rejected"] for x in runs); taus = [x["tau"] for x in runs]
    table = {}
    for (k, m), v in rec.items():
        rows = []
        for a in range(len(FA)):
            t = np.concatenate([x[0][a] for x in v]); last, tf, t0 = (np.concatenate([x[j] for x in v]) for j in (1, 2, 3)); f = tf >= 0
            per = np.array([(braking_works(x[4], x[0][a]) & (x[2] >= 0)).sum() / max((x[2] >= 0).sum(), 1) for x in v])
            saves = [np.concatenate([braking_works(x[4], x[0][a], late) for x in v]) & f for late in delays]
            lead = (last - t)[f & (t < tf)] * rv.DT
            rows.append(dict(fa=float(FA[a]), any_alarm=float((t < NEVER).mean()), saved=float(saves[0].sum() / f.sum()) if f.any() else None,
                late=float((f & ~saves[0] & (t < tf)).sum() / f.sum()) if f.any() else None, lead=float(np.median(lead)) if len(lead) else None,
                per_set=per if f.any() else None, early=float(((t < t0) & (t < NEVER)).mean()), harmless=float((t[~f] < NEVER).mean()) if (~f).any() else None,
                by_delay=[float(q.sum() / f.sum()) for q in saves] if f.any() else None))
        table.setdefault(k, {})[m] = rows
    return dict(table=table, falls={k: dict(share=float(np.mean(v)), n=int(np.sum(v))) for k, v in fell.items()}, rejected=rejected, delays=delays * rv.DT, taus=np.mean(taus, 0),
                ahead={k: {str(a): dict(alarmed=int(sum(x[0] for x in ahead[k, a])), saved=int(sum(x[1] for x in ahead[k, a])), falls=int(sum(x[2] for x in ahead[k, a]))) for a in LOOKS} for k in EVENTS},
                trips=W_SETS * W_TRIPS), replay


def answers():
    grow = lambda g, n: .01 * n if g == 1 else .01 * (g ** n - 1) / (g - 1)
    eps, wrong = .001, lambda H: sum(1 - (1 - .001) ** t for t in range(1, H + 1))
    return dict(ex1=dict(limit=.01 / (1 - .95), at100={str(g): grow(g, 100) for g in (.95, 1.0, 1.05)}, reach={str(g): next((n for n in range(10 ** 4) if grow(g, n) >= .5), None) for g in (.95, 1.0, 1.05)}),
                ex2={str(H): dict(exact=wrong(H), approx=eps * H * (H + 1) / 2, recover=eps * H) for H in (100, 400)},
                ex3=dict(trip=1 - .99 ** 400, step=1 - .95 ** (1 / 400)))


def main():
    t0 = time.time(); seeds = np.random.SeedSequence(SEED).spawn(4)
    with ProcessPoolExecutor(4) as pool:                       # four workers, one thread each
        R = dict(imitation=imitation(seeds[0].spawn(SETS), pool), opener=opener(seeds[1]))
        R["monitors"], replay = monitoring(seeds[2].spawn(W_SETS), pool)
    R["answers"] = answers()
    web = dict(replay=replay, fa=FA, table={k: {m: [{q: x[q] for q in ("any_alarm", "saved", "late", "lead")} for x in v] for m, v in t.items() if m != "any"} for k, t in R["monitors"]["table"].items()},
               falls=R["monitors"]["falls"], curves={q: {k: v["curve"] for k, v in t.items()} for q, t in R["imitation"]["tests"].items()})
    output.save("ch07", R, numbers(R), web, seed=SEED, seconds=time.time() - t0, sources=["ch07/run.py", "rwr/ensemble.py", "rwr/rover.py", "rwr/intervals.py"])
    print("seconds", round(time.time() - t0, 1))


def numbers(R):
    pc = output.pct; n = {}; I, Mo = R["imitation"], R["monitors"]
    name = dict(three="Three", six="Six", one_corrected="OneCor", three_corrected="ThreeCor", untidy="Untidy")
    for q, t in I["tests"].items():
        for k, x in t.items():
            a = q.title() + name[k]; n[a], n[a + "CI"], n[a + "Sets"] = pc(x["lost"]), output.rng((x["lo"], x["hi"])), str(x["sets_any"])
            n[a + "Early"] = pc(x["curve"][5])
    for k in KINDS:
        n["Seen" + name[k]] = f"{I['seen'][k]:.3f}"; r = I["response"][k]
        n["Resp" + name[k]], n["RespLo" + name[k]], n["RespHi" + name[k]] = (f"{r[j]:.1f}".replace("-", "$-$") for j in ("mean", "lo", "hi"))
        n["Spread" + name[k]] = f"{100 * I['spread'][k]:.1f}"
    n |= dict(Sets=str(SETS), Trips=str(TRIPS), TripsAll=f"{SETS * TRIPS:,}".replace(",", "\\,"), OpenLost=str(int((R["opener"]["lost"] >= 0).sum())), OpenFell=str(int((R["opener"]["fell"] >= 0).sum())))
    mon = dict(distance="Dist", disagreement="Dis", prediction="Pred", any="Any")
    for k in EVENTS:
        n["Falls" + k.title()], n["FallsN" + k.title()] = pc(Mo["falls"][k]["share"]), str(Mo["falls"][k]["n"])
        for m, a in mon.items():
            x = Mo["table"][k][m][5]; b = k.title() + a
            n[b + "Alarm"] = pc(x["any_alarm"])
            if x["saved"] is not None and Mo["falls"][k]["n"] > 20:
                n[b + "Saved"], n[b + "Late"], n[b + "Lead"] = pc(x["saved"]), pc(x["late"]), "none" if x["lead"] is None else f"{x['lead']:.1f}".replace("-", "$-$")
                n[b + "One"] = pc(x["by_delay"][10])
    for a, w in zip(LOOKS, ("One", "Ten", "Thirty")):
        x = Mo["ahead"]["drift"][str(a)]; n["Look" + w], n["Look" + w + "Alarm"] = pc(x["saved"] / x["falls"]), pc(x["alarmed"] / Mo["trips"])
    n |= dict(TauDist=f"{Mo['taus'][0]:.2f}", TauDis=f"{Mo['taus'][1]:.2f}", TauPred=f"{100 * Mo['taus'][2]:.0f}", ShoveSafe=f"{Mo['trips'] - Mo['falls']['shove']['n']:,}".replace(",", "\\,"))
    n |= dict(ExSteadyReach=str(R["answers"]["ex1"]["reach"]["1.0"]))
    first, reps = np.convolve(I["grow"]["three"][1], np.ones(20) / 20, "valid"), json.loads((LAB / "results/ch07/repeat.json").read_text())   # from repeat.py
    n["GrowThree"], n["CalTrips"] = f"{first[190] / first[0]:.0f}", str(W_CAL)
    for x, w in zip(reps, ("A", "B")):
        n |= {f"Rep{w}{name[k]}": pc(v) for k, v in x["smooth"].items()}
        n |= {f"Rep{w}Grow": f"{x['growth']['three']:.0f}", f"Rep{w}Knock": pc(x["knock_one_second"]), f"Rep{w}FallsShove": str(x["falls"]["shove"])}
    alls = [v for x in reps for v in x["together"].values()]
    if min(alls) < 1: raise ValueError("the text says that all three monitors together also prevented every fall in the repeats")
    n["Rejected"], n["Watched"], n["WTrips"] = str(Mo["rejected"]), str(W_SETS), f"{Mo['trips']:,}".replace(",", "\\,")
    return n


if __name__ == "__main__":
    main()
