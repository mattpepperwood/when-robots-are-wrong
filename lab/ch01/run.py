"""Chapter 1 experiments. One command, CPU only:  python ch01/run.py"""
import sys, time
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import cart, intervals as iv, learned_brake as lb, safeset as ss
from rwr.output import save, pct, rng as rng_

SEED = 20260101
E = ss.E_MAX
START, LIMIT = 4.0, 5.0                 # metres from the wall, seconds allowed
ZONE = (0.05, 0.30)                     # the task: stop between 5 and 30 cm from the wall
MARGINS = dict(A=0.10, B=0.40)          # metres added to the believed stopping distance
KINDS = ("crash", "near", "good", "early", "late")
TRIALS = 1000


def believed(line, v):
    """Stopping distance if full braking is the fitted line, less the disturbance limit."""
    return ss.stop_distance(v, lambda q: np.polyval(line, q) - E)


def stop(d, v, brake, every=10):
    """Full braking from (d, v). Path every tenth of a second, and the last state."""
    p = [(d, v)]
    while v > 0 and d >= 0:
        v = max(v - float(brake(v)) * ss.DT, 0.0); d -= v * ss.DT; p.append((d, v))
    return dict(path=p[::every] + ([p[-1]] if (len(p) - 1) % every else []), end=p[-1], seconds=(len(p) - 1) * ss.DT)


def rollouts(line, margin, v0, eps, e):
    """Drive at v0; brake when the wall is as near as the believed stopping distance plus the margin. Returns kind, final distance, impact speed."""
    trigger = believed(line, v0 * (1 + eps)) + margin
    d, v, on = np.full(v0.shape, START), v0.copy(), np.zeros(v0.shape, bool); hit = np.zeros(v0.shape); t_end = np.full(v0.shape, np.inf)
    for t in range(1, 2001):
        on |= d <= trigger
        v = np.where(on, np.maximum(v - (ss.fading_brake(v) - e) * ss.DT, 0), v); d = d - v * ss.DT
        new = (d < 0) & (hit == 0) & (v > 0); hit[new] = v[new]; v = np.where(d < 0, 0, v)
        t_end = np.where((v == 0) & np.isinf(t_end), t * ss.DT, t_end)
        if not v.any(): break
    kind = np.select([d < 0, t_end > LIMIT, d < ZONE[0], d <= ZONE[1]], [0, 4, 1, 2], 3)
    return kind, d, hit


def main():
    t0 = time.time(); R = {}
    s = np.random.SeedSequence(SEED).spawn(5)
    v, y = lb.readings(np.random.default_rng(s[0])); line = np.polyfit(v, y, 1)
    n = lb.NODES[::5]; true = ss.stop_distance(n, lambda q: ss.fading_brake(q) - E); bel = believed(line, n)
    mid = ss.midpoints()[1]; T = ss.stop_distance(mid, lambda q: ss.fading_brake(q) - E)
    fs, fu = ss.shares_from_stops(believed(line, mid), T)
    miss = np.abs(np.polyval(line, v) - y)
    R["model"] = dict(v=v, y=y, line=line, speeds=n, true_brake=ss.fading_brake(n), true=true, believed=bel, fsv=float(fs), fuv=float(fu), largest_miss=float(miss.max()),
                      average_miss=float(miss.mean()), at_high=float(np.polyval(line, 3.6)), true_high=float(ss.fading_brake(3.6)), unsafe=float(np.minimum(T, 3).mean() / 3))

    # One crash: the model says there are 10 cm to spare
    d0, v0 = float(believed(line, 3.6)) + .10, 3.6
    R["crash"] = dict(d=d0, v=v0, need=float(ss.stop_distance(v0, lambda q: ss.fading_brake(q) - E)), believed=float(believed(line, v0)),
                      imagined=stop(d0, v0, lambda q: np.polyval(line, q) - E), real=stop(d0, v0, ss.fading_brake))
    # Slow control: the same margin at 2 m/s
    d1 = float(believed(line, 2.0)) + .10; R["slow"] = dict(d=d1, real=stop(d1, 2.0, ss.fading_brake), worst=stop(d1, 2.0, lambda q: ss.fading_brake(q) - E))

    # Was this data set unlucky? 1000 others
    r = np.random.default_rng(s[1]); coef = []
    for _ in range(1000): a, b = lb.readings(r); coef.append(np.polyfit(a, b, 1))
    curves = np.array([np.polyval(c, lb.NODES) for c in coef]) - E
    f, g = ss.shares_from_stops(lb.edges(curves), lb.edges(ss.fading_brake(lb.NODES) - E))
    R["others"] = dict(n=1000, share=float((f > 1e-3).mean()), mean=float(f.mean()), lo=float(np.quantile(f, .05)), hi=float(np.quantile(f, .95)), fuv=float(g.mean()))

    r = np.random.default_rng(s[4])
    big = [ss.shares_from_stops(lb.edges(np.polyval(np.polyfit(*lb.readings(r, n=6000), 1), lb.NODES) - E), lb.edges(ss.fading_brake(lb.NODES) - E))[0] for _ in range(200)]
    R["others"] |= dict(big_n=6000, big_teams=200, big_mean=float(np.mean(big)), big_lo=float(np.quantile(big, .05)), big_hi=float(np.quantile(big, .95)))

    # The same trials, judged by different rubrics. Both carts face the same starts, sensor errors and floors
    r = np.random.default_rng(s[2]); a = r.uniform(.6, 4, TRIALS), r.normal(0, cart.EPS_SD, TRIALS), r.uniform(-E, E, TRIALS)
    R["rubric"] = {}
    for name, m in MARGINS.items():
        k, d, hit = rollouts(line, m, *a); c = np.bincount(k, minlength=5)
        rub = dict(touch=k == 0, close=(k == 0) | (k == 1), task=k != 2, hard=hit > 1)
        R["rubric"][name] = dict(margin=m, counts=dict(zip(KINDS, c)), d=np.round(d, 4), kind=k, hits=np.sort(hit[hit > 0]),
                                 fail={q: dict(k=int(x.sum()), rate=float(x.mean()), ci=iv.wilson(int(x.sum()), TRIALS)) for q, x in rub.items()})
    fast = a[0] > 2.8; kA = np.array(R["rubric"]["A"]["kind"])
    R["rubric"]["fast"] = dict(n=int(fast.sum()), crash=float((kA[fast] == 0).mean()), slow=float((kA[~fast] == 0).mean()), slow_n=int((~fast).sum()))

    b = lambda v: v**2 / (2 * 4.4)
    ex4 = {}
    r4 = np.random.default_rng(s[3])
    for hi in (2.2, 2.8, 3.4, 4.0):
        F = [ss.shares_from_stops(lb.edges(np.polyval(np.polyfit(*lb.readings(r4, hi=hi), 1), lb.NODES) - E), lb.edges(ss.fading_brake(lb.NODES) - E)) for _ in range(400)]
        ex4[str(hi)] = dict(fsv=float(np.mean([q[0] for q in F])), fuv=float(np.mean([q[1] for q in F])))
    R["answers"] = dict(ex1=[dict(d=d, v=v_, need=b(v_), true=t_) for d, v_, t_ in ((1.0, 2.0, .45), (1.05, 3.0, 1.1), (1.2, 3.5, 1.7), (2.2, 3.5, 1.7))], ex4=ex4)

    M, C, O, Q = R["model"], R["crash"], R["others"], R["rubric"]
    N = dict(CrashV=f"{C['v']:.1f}", LineHigh=f"{M['at_high']:.1f}", TrueHigh=f"{M['true_high']:.1f}", FSV=pct(M["fsv"], 1), FUV=pct(M["fuv"], 1) if M["fuv"] >= 5e-4 else "less than 0.1\\%", Unsafe=pct(M["unsafe"]), Miss=f"{M['average_miss']:.2f}", MissMax=f"{M['largest_miss']:.2f}",
        CrashD=f"{C['d']:.2f}", CrashNeed=f"{C['need']:.2f}", CrashBelieved=f"{C['believed']:.2f}", CrashSpeed=f"{C['real']['end'][1]:.1f}", CrashTime=f"{C['real']['seconds']:.1f}",
        SlowD=f"{R['slow']['d']:.2f}", SlowLeft=f"{100 * R['slow']['real']['end'][0]:.0f}", SlowWorst=f"{100 * R['slow']['worst']['end'][0]:.0f}", OthersN="1000", OthersShare=pct(O["share"], 0 if O["share"] in (0, 1) else 1), OthersMean=pct(O["mean"], 1), BigMean=pct(O["big_mean"], 1), BigLo=pct(O["big_lo"], 1), BigHi=pct(O["big_hi"], 1), OthersLo=pct(O["lo"], 1), OthersHi=pct(O["hi"], 1),
        Trials=str(TRIALS), FastCrash=pct(Q["fast"]["crash"]), FastN=str(Q["fast"]["n"]), SlowCrash=pct(Q["fast"]["slow"], 0 if Q["fast"]["slow"] in (0,) else 1), SlowN=str(Q["fast"]["slow_n"]))
    for p in "AB":
        for k, w in zip(KINDS, ("Crash", "Near", "Good", "Early", "Late")): N[p + w] = str(Q[p]["counts"][k])
        for k, w in (("touch", "Touch"), ("close", "Close"), ("task", "Task"), ("hard", "Hard")): N |= {f"{p}{w}": pct(Q[p]["fail"][k]["rate"], 1), f"{p}{w}CI": rng_(Q[p]["fail"][k]["ci"], 0), f"{p}{w}OK": pct(1 - Q[p]["fail"][k]["rate"])}

    j = np.random.default_rng(SEED); vv = np.round(j.uniform(.6, 4, 60), 4); ee = np.round(j.normal(0, .05, 60), 4); fl = np.round(j.uniform(-E, E, 60), 4)
    k, d, h = rollouts(line, .1, vv, ee, fl)
    web = dict(v=v, y=y, line=line, brake=[dict(v=q, b=float(ss.fading_brake(q))) for q in (0, 1.3, 2.5, 2.8, 3.1, 4)],
               stops=[dict(v=q, true=float(ss.stop_distance(q, lambda z: ss.fading_brake(z) - E)), believed=float(believed(line, q))) for q in (.5, 1, 2, 2.7, 3.3, 3.6, 4)],
               rollouts=[dict(v=a_, eps=b_, e=c_, kind=int(k_), d=float(d_)) for a_, b_, c_, k_, d_ in zip(vv, ee, fl, k, d)], margin=.1)
    save("ch01", R, N, web, seed=SEED, seconds=time.time() - t0, sources=["ch01/run.py", "rwr/safeset.py", "rwr/learned_brake.py", "rwr/cart.py", "rwr/intervals.py"])
    print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
