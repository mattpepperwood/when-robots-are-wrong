"""Chapter 9 experiments. One command, CPU only:  python ch09/run.py"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools, json, sys, time
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import cart, filters as F, intervals as iv, rover as rv, rover_policy as rp, safeset as ss
from rwr.cart import DT
from rwr.ensemble import Ensemble
from rwr.output import save, pct, rng as span

SEED = 20260909
KAPPAS = (1, .1, .03, .01)
C = .05                                   # margin: the smallest gap that chapter 1's rubric accepts
CLOSE, FAR, LIMIT, START = .05, .30, 500, 4.0      # rubric of chapter 1: stop 5 to 30 cm from the wall within 5 s
TOUCH = -1e-6


# ---------- the cart ----------
def heedless(d, v):
    """A driver that wants 3 m/s and never looks at the wall."""
    return np.clip(10 * (3 - v), -ss.B0, ss.U_GO)


def demonstrator(d, v):
    """Drives at up to 3 m/s, slows at 2.5 m/s^2 towards a point 20 cm from the wall, and leans on the brake."""
    ref = np.minimum(np.sqrt(5 * np.maximum(d - .2, 0)), 3.0)
    return np.clip(10 * (ref - v) - .5, -ss.B0, ss.U_GO)


def drive(policy, filt, d0, v0, e, steps, grip=np.inf, delay=0, repair=False, trace=False):
    """filt(d, v, u) -> u or None. grip: the floor's largest deceleration. delay: age of every reading, in steps.
    repair: roll the late reading forward with the commands sent since and the worst disturbance."""
    d, v = np.array(d0, float), np.array(v0, float); n = len(d); e = np.broadcast_to(e, n)
    hist, sent = [(d, v)] * (delay + 1), [np.zeros(n)] * delay
    dead, hit, still = np.zeros(n, bool), np.zeros(n), np.full(n, steps); changed, size, path = np.zeros(n), np.zeros(n), [(d, v, 0 * d)]
    for t in range(steps):
        a, b = hist[-1 - delay]
        if repair:
            for u in sent[len(sent) - delay:]: b = np.maximum(b + (u + ss.E_MAX) * DT, 0); a = a - b * DT
        up = np.clip(policy(a, b), -ss.B0, ss.U_GO); u = up if filt is None else filt(a, b, up); sent.append(u)
        moving = ~dead & (v > .01); diff = np.abs(u - up); changed += moving & (diff > 1e-6); size += moving * diff
        w = np.maximum(v + (np.maximum(u, -grip) + e) * DT, 0); q = d - w * DT
        new = (q < TOUCH) & ~dead; hit[new] = w[new]; dead |= new
        v, d = np.where(dead, 0, w), np.where(dead & ~new, d, q); hist.append((d, v))
        still = np.where(v > .01, steps, np.where(still == steps, t + 1, still))
        if trace: path.append((d, np.where(new, w, v), u))
    return dict(d=d, v=v, dead=dead, hit=hit, still=still, changed=changed, size=size, path=path)


def with_filter(kappa, c=C, b=F.BRAKE):
    return lambda d, v, u: F.cart_filter(d, v, u, kappa, c, b)[0]


def cruise():
    """The heedless driver from 3 m away, worst push, with two filters: h = distance, and h = distance less braking distance."""
    Q = [(f, w, k) for f in ("distance", "braking") for w in (1., 3.) for k in (1, .3, .1, .03, .02, .01)]
    want, k, dist = np.array([q[1] for q in Q]), np.array([q[2] for q in Q]), np.array([q[0] == "distance" for q in Q])
    filt = lambda d, v, u: np.where(dist, F.distance_filter(d, v, u, k)[0], F.cart_filter(d, v, u, k)[0])
    r = drive(lambda d, v: np.clip(10 * (want - v), -ss.B0, ss.U_GO), filt, np.full(len(Q), 3.), want, ss.E_MAX, 1500, trace=True)
    P = np.array(r["path"]); out = []
    for i, (f, w, q) in enumerate(Q):
        m = int(r["still"][i]) + 1
        out.append(dict(filter=f, want=w, kappa=q, crash=bool(r["dead"][i]), impact=float(r["hit"][i]), seconds=m * DT, end=float(r["d"][i]), path=np.round(P[:m + 1:4, :, i], 4) if w == 3 else []))
    return out


def attack(rng, n=4000, steps=600):
    """Try to break the filter: random plans, random or worst pushes, random kappa, starts inside the permitted set."""
    v = rng.uniform(0, 4, n); d = ss.stop_constant(v, F.BRAKE) + rng.exponential(.2, n); k = rng.choice([1, .5, .1, .02], n)
    d1, v1, low, low1 = d.copy(), v.copy(), np.full(n, 9.), np.full(n, 9.); none = 0; short = 0.
    for t in range(steps):
        if t % 20 == 0: plan = rng.uniform(-ss.B0, ss.U_GO, n)
        e = np.where(np.arange(n) % 2, ss.E_MAX, rng.uniform(-ss.E_MAX, ss.E_MAX, n)); h = F.cart_barrier(d, v)
        u, ok = F.cart_filter(d, v, plan, k); none += int((~ok).sum())
        v = np.maximum(v + (u + e) * DT, 0); d = d - v * DT; short = min(short, float((F.cart_barrier(d, v) - (1 - k) * h).min()))
        v1 = np.maximum(v1 + (plan + e) * DT, 0); d1 = d1 - v1 * DT; low, low1 = np.minimum(low, d), np.minimum(low1, d1)
    return dict(n=n, steps=steps, crashes=int((low < TOUCH).sum()), without=int((low1 < TOUCH).sum()), no_action=none, shortfall=short)


SETS, TRIALS, DEMOS = 20, 300, 40


def X(d, v): return np.stack([(d - 2) / 2, (v - 2) / 2], 1)


def learn_cart(rng):
    """40 demonstrations from 4 m, starting at 0.6 to 2.5 m/s, 10 decisions a second kept, with an unsteady hand."""
    r = drive(demonstrator, None, np.full(DEMOS, START), rng.uniform(.6, 2.5, DEMOS), rng.uniform(-.5, .5, DEMOS), LIMIT, trace=True)
    d, v = (np.concatenate([p[j] for p in r["path"][:-1:10]]) for j in (0, 1))
    u = demonstrator(d, v) + rng.normal(0, .5, len(d)); m = u.mean(); net = Ensemble(rng, 2, M=1).fit(X(d, v), u - m, rng)
    f = rp.quick(net); return lambda d, v: f(X(d, v)) + m


def judged(r):
    stop = ~r["dead"] & (r["v"] <= .01)
    return dict(crash=r["dead"], close=stop & (r["d"] < CLOSE - 1e-6), good=stop & (r["d"] >= CLOSE - 1e-6) & (r["d"] <= FAR), early=stop & (r["d"] > FAR), late=~r["dead"] & ~stop)


def side_by_side(policy, tests, d0, v0, e, steps, **kw):
    """The same trials under several filters, driven in one batch. tests: {name: (kappa, b) or None}. Returns {name: result}."""
    m, n = len(tests), len(d0); on = np.repeat([q is not None for q in tests.values()], n); k, b = (np.repeat([1. if q is None else q[j] for q in tests.values()], n) for j in (0, 1))
    b = np.where(on, b, F.BRAKE); tile = lambda x: np.tile(np.broadcast_to(x, n), m); kw = {a: tile(x) if a == "grip" else x for a, x in kw.items()}
    r = drive(policy, lambda d, v, u: np.where(on, F.cart_filter(d, v, u, k, C, b)[0], u), tile(d0), tile(v0), tile(e), steps, **kw)
    return {q: {j: x[i * n:(i + 1) * n] for j, x in r.items() if j != "path"} for i, q in enumerate(tests)}


def learned(seeds):
    names = ["none"] + [str(k) for k in KAPPAS]; got = {k: [] for k in names}; demo, gaps = [], []
    for s in seeds:
        g = np.random.default_rng(s); pol = learn_cart(g); v0, e, d0 = g.uniform(.6, 4, TRIALS), g.uniform(-.5, .5, TRIALS), np.full(TRIALS, START)
        z = drive(demonstrator, None, d0, v0, e, LIMIT); demo.append(judged(z)["good"].mean()); gaps += [z["d"].min(), z["d"].max()]
        for k, r in side_by_side(pol, {k: None if k == "none" else (float(k), F.BRAKE) for k in names}, d0, v0, e, LIMIT).items():
            got[k].append(judged(r) | dict(still=r["still"], touched=r["changed"] > 0, changed=r["changed"] / np.maximum(r["still"], 1), size=r["size"] / np.maximum(r["changed"], 1), v0=v0, hit=r["hit"]))
    out = dict(demonstrator_good=float(np.mean(demo)), demonstrator_gap=[float(min(gaps)), float(max(gaps))], sets=SETS, trials=TRIALS)
    for k, v in got.items():
        q = {j: np.array([x[j] for x in v]) for j in v[0]}; row = {}
        for j in ("crash", "close", "good", "early", "late", "touched"):
            lo, hi = iv.session_wilson(q[j].sum(1), TRIALS); row[j] = dict(rate=float(q[j].mean()), lo=lo, hi=hi)
        t = q["touched"]
        out[k] = row | dict(seconds=float(np.median(q["still"]) * DT), steps=float(q["changed"].mean()), size=float(q["size"][t].mean()) if t.any() else 0., per_set=q["crash"].sum(1),
                            impact=float(q["hit"][q["crash"]].mean()) if q["crash"].any() else 0., fast=float(q["crash"][q["v0"] > 2.5].mean()), slow=float(q["crash"][q["v0"] <= 2.5].mean()))
    return out


def limits(rng, n=2000):
    """Two broken assumptions, with the heedless driver, so that every trial needs the filter."""
    v0, e = rng.uniform(.6, 4, n), rng.uniform(-.5, .5, n); d0 = np.full(n, START); weak = cart.MU_LO * cart.G
    show = lambda r: dict(crash=float(r["dead"].mean()), impact=float(r["hit"][r["dead"]].mean()) if r["dead"].any() else 0., seconds=float(np.median(r["still"]) * DT), gap=float(np.median(r["d"][~r["dead"]])) if not r["dead"].all() else 0.)
    tests = dict(one=(1, F.BRAKE), tenth=(.1, F.BRAKE), weak=(1, weak)); mus = np.round(np.arange(.30, .5601, .01), 2); m = 200
    r = side_by_side(heedless, tests, np.full(m * len(mus), START), np.tile(v0[:m], len(mus)), 0., 600, grip=np.repeat(mus, m) * cart.G)
    floor = [dict(mu=float(x)) | {nm: show({a: y[i * m:(i + 1) * m] for a, y in q.items()}) for nm, q in r.items()} for i, x in enumerate(mus)]
    mu = cart.draw_mu(rng, n)
    days = {nm: show(q) for nm, q in side_by_side(heedless, tests, d0, v0, 0., 600, grip=mu * cart.G).items()}
    for r in days.values(): r["lo"], r["hi"] = (float(x) for x in iv.wilson(round(r["crash"] * n), n))
    late = []
    for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
        r = side_by_side(heedless, dict(one=(1, F.BRAKE), tenth=(.1, F.BRAKE)), d0[:600], v0[:600], e[:600], 600, delay=k)
        late.append(dict(ms=10 * k, one=show(r["one"]), tenth=show(r["tenth"]), repair=show(side_by_side(heedless, dict(x=(1, F.BRAKE)), d0[:600], v0[:600], e[:600], 600, delay=k, repair=True)["x"])))
    return dict(floor=floor, days=days, n=n, late=late, poor_days=float((mu * cart.G < F.BRAKE).mean()))


# ---------- the rover ----------
def shield(policy, kappa=1., c=C, grip=F.GRIP, log=None):
    def f(o, t):
        up = np.clip(policy(o, t), -rv.TURN_MAX, rv.TURN_MAX); u, ok = F.rover_filter(o, up, kappa, c, grip)
        if log is not None: log.append(np.abs(u - up) > 1e-6)
        return u
    return f


R_SETS, R_TRIPS, R_STEPS = 16, 100, 400
RUNS = dict(none=None, bare=(1., 0.), margin=(1., C), early=(.1, C))


def laps(seeds):
    got = {k: [] for k in RUNS}; m, n = len(RUNS), R_TRIPS
    on = np.repeat([q is not None for q in RUNS.values()], n); k, c = (np.repeat([1. if q is None else q[a] for q in RUNS.values()], n) for a in (0, 1))
    for s in seeds:                                       # the same trips, bumps included, under every filter
        g = np.random.default_rng(s); pol = rp.learn(g, *rp.laps(g))[1]; log = []
        def safe(o, t):
            up = np.clip(pol(o, t), -rv.TURN_MAX, rv.TURN_MAX); u = F.rover_filter(o, up, k, c)[0]; log.append(np.abs(u - up) > 1e-6); return np.where(on, u, up)
        st, push = rp.starts(g, n), g.normal(size=(R_STEPS, n, 3)) * rp.BUMPS
        r = rv.rollout(safe, np.tile(st, (m, 1)), R_STEPS, push=np.tile(push, (1, m, 1)), post=False)
        for a, name in enumerate(RUNS):
            z = slice(a * n, (a + 1) * n); path = r["s"][:, z]; fell = r["t_fell"][z] >= 0; low = rv.edge_distance(path).min(0)
            tf = r["t_fell"][z]; moving = np.arange(R_STEPS)[:, None] < np.where(tf < 0, R_STEPS, tf)
            got[name].append(dict(fell=fell, lost=rp.lost(dict(s=path)), away=~fell & (np.abs(rp.offset(path[-1])) > rp.LOST), low=low, share=(np.array(log)[:, z] & moving).sum(0) / np.maximum(moving.sum(0), 1) * (name != "none")))
    out = dict(sets=R_SETS, trips=R_TRIPS, seconds=R_STEPS * rv.DT)
    for k, v in got.items():
        q = {j: np.array([x[j] for x in v]) for j in v[0]}; row = {}
        for j in ("fell", "lost", "away"):
            lo, hi = iv.session_wilson(q[j].sum(1), R_TRIPS); row[j] = dict(rate=float(q[j].mean()), lo=lo, hi=hi)
        out[k] = row | dict(share=float(q["share"].mean()), touched=float((q["share"] > 0).mean()), low=float(q["low"].min()), over=float(-q["low"][q["fell"]].mean()) if q["fell"].any() else 0., per_set=q["fell"].sum(1))
    return out


def opener(seed):
    """The first set of laps whose policy, unfiltered, loses 3 to 8 of 12 trips over the edge."""
    for i, s in enumerate(seed.spawn(80)):
        a, b = s.spawn(2); g = np.random.default_rng(a); pol = rp.learn(g, *rp.laps(g))[1]
        r = rp.drive(pol, np.random.default_rng(b), 12, 300); f = r["t_fell"]
        if 3 <= (f >= 0).sum() <= 8:
            log = []; q = rp.drive(shield(pol, log=log), np.random.default_rng(b), 12, 300)
            return dict(tried=i + 1, none=np.round(r["s"][::2, :, :2], 3), t_fell=f, filtered=np.round(q["s"][::2, :, :2], 3), changed=np.array(log)[::2].astype(int), fell_filtered=int((q["t_fell"] >= 0).sum()),
                        away=int((np.abs(rp.offset(q["s"][-1])) > rp.LOST).sum()))
    raise RuntimeError("no such set")


def turning():
    """A rover driving straight at the edge, on the worst floor the filter allows for."""
    out = []
    for k in (1, .3, .1, .03):
        log = []; r = rv.rollout(shield(lambda o, t: 0 * o[:, 0], k, log=log), [[0, .3, -np.pi / 4]], 120, post=False, gain=F.GRIP)
        out.append(dict(kappa=k, path=np.round(r["s"][:, 0, :2], 4), first=float(r["s"][np.argmax(np.array(log)[:, 0]), 0, 1] - rv.CLIFF_Y), turn=float(r["u"].max()), low=float(rv.edge_distance(r["s"]).min())))
    return out


def two_rules(rng, m=800):
    """Random states between the post and the edge. Is there a plan that respects the edge, the post, or both? Tries 729 plans."""
    s = np.stack([rng.uniform(-1.5, 0, m), rng.uniform(rv.CLIFF_Y, -.35, m), rng.uniform(-np.pi / 2, np.pi / 2, m)], 1); s = s[~rv.hit(s)]; m = len(s)
    P = np.array(list(itertools.product((-1.5, 0, 1.5), repeat=6))); z = np.repeat(s, len(P), 0); post, edge = np.zeros((2, len(z)), bool)
    for q in range(30): z = rv.step(z, np.tile(P[:, q // 5], m)); post |= rv.hit(z); edge |= rv.fell(z)
    edge |= F.rover_barrier(z, 0, 1.) < 0; post |= z[:, 0] * np.cos(z[:, 2]) + z[:, 1] * np.sin(z[:, 2]) < 0
    some = lambda q: q.reshape(m, -1).any(1); a, b, j = some(~edge), some(~post), some(~edge & ~post); h = F.rover_barrier(s, 0, 1.) >= 0
    return dict(states=m, edge=int(a.sum()), post=int(b.sum()), each=int((a & b).sum()), both=int(j.sum()), barrier_says=int(h.sum()), disagree=int((h != a).sum()))


def knock(rng, n=2000):
    """A blow that spins the rover towards the edge while it passes the post on the edge side."""
    st = np.stack([np.full(n, -2.6), rng.normal(0, .03, n), rng.normal(0, .03, n)], 1); push = np.zeros((130, n, 3)); push[rng.integers(30, 60, n), np.arange(n), 2] = -rng.uniform(0, 1.6, n)
    pol = lambda s, t: rv.detour_expert(s, -1); out = dict(n=n)
    for k, p in (("none", pol), ("filter", shield(pol))):
        r = rv.rollout(p, st, 130, push=push); out[k] = dict(fell=float((r["t_fell"] >= 0).mean()), hit=float((r["t_hit"] >= 0).mean()))
    return out


def answers():
    q = 3 + (ss.U_GO + ss.E_MAX) * DT; need = float(ss.stop_constant(3., F.BRAKE)); use = q * DT + float(ss.stop_constant(q, F.BRAKE)); h = 1.2 - need
    grip = []
    for g, a in ((.8, .8), (.7, .8), (.6, .8), (.5, .8), (.5, .5), (.8, .5)):
        r = rv.rollout(shield(lambda o, t: 0 * o[:, 0], grip=a), np.stack([np.zeros(100), np.full(100, .3), -np.linspace(.1, np.pi / 2, 100)], 1), 300, post=False, gain=g)
        turning = np.abs(r["u"][:, 50]) > 1e-6; grip.append(dict(gain=g, assumed=a, fell=float((r["t_fell"] >= 0).mean()), starts=float(rv.edge_distance(r["s"][np.argmax(turning), 50]))))
    return dict(ex1=dict(next=q, uses=use, need=need, h=h, allowed_one=1.2, allowed_tenth=need + .1 * h, limit_tenth=float(F.cart_limit(1.2, 3., .1))),
                ex2=dict(vmax={str(k): 2 * F.BRAKE * DT / k for k in (1, .1, .03, .01)}, left={str(k): (1 - k) ** 100 for k in (.1, .03, .01)}),
                ex3=dict(move=3 * .1, faster=3 + 2.5 * .1, extra=float(ss.stop_constant(3.25, F.BRAKE) - need), worst_move=float(sum((3 + 2.5 * DT * j) * DT for j in range(1, 11)))), ex4=grip)


def main():
    t0 = time.time(); S = np.random.SeedSequence(SEED).spawn(8); G = lambda i: np.random.default_rng(S[i]); R = {}
    for name, f in dict(cruise=cruise, attack=lambda: attack(G(0)), learned=lambda: learned(S[1].spawn(SETS)), limits=lambda: limits(G(2)), laps=lambda: laps(S[3].spawn(R_SETS)),
                        opener=lambda: opener(S[4]), turning=turning, two_rules=lambda: two_rules(G(5)), knock=lambda: knock(G(6)), answers=answers).items():
        t = time.time(); R[name] = f(); print(name, round(time.time() - t, 1), flush=True)
    g = G(7); cases = []
    for i in range(60):
        d, v, u, k = g.uniform(0, 3), g.uniform(0, 4), g.uniform(-4.9, 2), g.choice([1, .3, .1, .01]); a, ok = F.cart_filter(d, v, u, k, .05); w, ok2 = F.distance_filter(d, v, u, k)
        s = np.array([[0, g.uniform(-1.15, 0), g.uniform(-3, 3)]]); t = g.uniform(-1.5, 1.5); b, ok3 = F.rover_filter(s, [t], k, .05)
        cases.append(dict(d=d, v=v, u=u, k=k, a=a, ok=ok, dist=w, y=s[0, 1], th=s[0, 2], t=t, turn=b[0], tok=ok3[0]))
    web = dict(cases=cases, late=R["limits"]["late"], floor=R["limits"]["floor"], cruise=[{k: x for k, x in r.items() if k != "path"} for r in R["cruise"]], turning=R["turning"])
    save("ch09", R, numbers(R), web, seed=SEED, seconds=time.time() - t0, sources=["ch09/run.py", "rwr/filters.py", "rwr/rover_policy.py", "rwr/rover.py", "rwr/safeset.py", "rwr/ensemble.py"])
    print("seconds", round(time.time() - t0, 1))


def numbers(R):
    N = {}; kn = {1: "One", .3: "ThreeTenths", .1: "Tenth", .03: "ThreeHun", .02: "TwoHun", .01: "Hun"}
    small = lambda x, d=1: "0\\%" if x == 0 else pct(x, d)
    for r in R["cruise"]:
        a = ("Dist" if r["filter"] == "distance" else "Brk") + ("Slow" if r["want"] == 1 else "Fast") + kn[r["kappa"]]
        N[a + "Hit"] = f"{r['impact']:.2f}" if r["crash"] else "none"; N[a + "Sec"] = f"{r['seconds']:.1f}"
    A = R["attack"]; N |= dict(AttN=f"{A['n']}", AttCrash=str(A["crashes"]), AttWithout=pct(A["without"] / A["n"]), AttNone=str(A["no_action"]))
    L = R["learned"]; N |= dict(Sets=str(SETS), Trials=str(TRIALS), TrialsAll=f"{SETS * TRIALS:,}".replace(",", "\\,"), DemoGood=pct(L["demonstrator_good"]), DemoLo=f"{100 * L['demonstrator_gap'][0]:.0f}", DemoHi=f"{100 * L['demonstrator_gap'][1]:.0f}")
    for k, nm in zip(("none",) + tuple(map(str, KAPPAS)), ("No", "One", "Tenth", "ThreeHun", "Hun")):
        q = L[k]
        for j in ("crash", "close", "good", "early", "late", "touched"): N[nm + j.title()] = small(q[j]["rate"]); N[nm + j.title() + "CI"] = span((q[j]["lo"], q[j]["hi"]), 1)
        N |= {nm + "Sec": f"{q['seconds']:.1f}", nm + "Steps": small(q["steps"]), nm + "Size": f"{q['size']:.1f}", nm + "Fast": small(q["fast"]), nm + "Slow": small(q["slow"]), nm + "Sets": str(int((q["per_set"] > 0).sum())), nm + "Impact": f"{q['impact']:.1f}"}
    M = R["limits"]
    for nm, a in (("one", "One"), ("tenth", "Tenth"), ("weak", "Weak")):
        q = M["days"][nm]; N |= {"Day" + a: small(q["crash"], 0), "Day" + a + "CI": span((q["lo"], q["hi"])), "Day" + a + "Sec": f"{q['seconds']:.2f}", "Day" + a + "Hit": f"{q['impact']:.1f}"}
    N |= dict(DaysN=f"{M['n']}", PoorDays=pct(M["poor_days"]))
    for r in M["late"]:
        w = {10: "Ten", 20: "Twenty", 50: "Fifty", 100: "Hundred", 200: "TwoHundred"}.get(r["ms"])
        if w: N |= {"Late" + w + a: small(r[nm]["crash"], 0) for nm, a in (("one", "One"), ("tenth", "Tenth"), ("repair", "Fix"))} | {"Late" + w + "Hit": f"{r['one']['impact']:.1f}", "Late" + w + "Sec": f"{r['repair']['seconds']:.1f}"}
    N["LateFixMax"] = small(max(r["repair"]["crash"] for r in M["late"]), 0)
    P = R["laps"]; N |= dict(RSets=str(R_SETS), RTrips=str(R_TRIPS), RAll=str(R_SETS * R_TRIPS), RSec=f"{P['seconds']:.0f}")
    for k, a in (("none", "RNo"), ("bare", "RBare"), ("margin", "RMar"), ("early", "REarly")):
        q = P[k]
        for j in ("fell", "lost", "away"): N[a + j.title()] = small(q[j]["rate"], 0 if q[j]["rate"] > .1 else 1); N[a + j.title() + "CI"] = span((q[j]["lo"], q[j]["hi"]), 0 if q[j]["rate"] > .1 else 1)
        N |= {a + "Share": small(q["share"]), a + "Touched": small(q["touched"], 0), a + "Low": f"{100 * q['low']:.1f}".replace("-", "$-$"), a + "Over": f"{1000 * q['over']:.0f}"}
    for x, a in zip(json.loads((LAB / "results/ch09/repeat.json").read_text()), ("RepA", "RepB")):        # from ch09/repeat.py
        N |= {a + k.title() + j.title(): small(x[k][j], 0) for k in ("none", "bare", "margin", "early") for j in ("fell", "lost", "away")}
        if x["margin"]["fell"] or x["early"]["fell"]: raise ValueError("the text says that no trip fell with a margin in the repeats")
    O = R["opener"]; N |= dict(OpenFell=str(int((O["t_fell"] >= 0).sum())), OpenFiltered=str(O["fell_filtered"]), OpenAway=str(O["away"]), OpenTried=str(O["tried"]))
    for r in R["turning"]: N |= {"Turn" + kn[r["kappa"]]: f"{r['turn']:.2f}", "Turn" + kn[r["kappa"]] + "At": f"{r['first']:.2f}"}
    T, K = R["two_rules"], R["knock"]
    N |= dict(TwoN=str(T["states"]), TwoEach=str(T["each"]), TwoBoth=str(T["both"]), TwoGap=str(T["each"] - T["both"]), TwoEdge=str(T["edge"]), TwoSays=str(T["barrier_says"]), TwoDis=str(T["disagree"]),
              KnockN=str(K["n"]), KnockNo=pct(K["none"]["fell"]), KnockYes=pct(K["filter"]["fell"]), KnockHit=small(K["filter"]["hit"]))
    return N


if __name__ == "__main__":
    main()
