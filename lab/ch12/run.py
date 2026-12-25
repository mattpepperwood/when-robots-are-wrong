"""The chapter 12 audits. CPU only, 4 processes:  python ch12/run.py 1   (first audit, about 5 minutes, stored in audit1.json)
                                              python ch12/run.py     (second audit, about 5 minutes, and everything the chapter prints)

Reads the trained policies (results/ch12/policies*.json, made by ch12/train.py) and the rules fixed beforehand
(ch12/protocol*.json), and applies them in the order of the book. It prints the verdict.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import hashlib, json, pickle, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats
LAB = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(LAB), str(LAB / "ch12")]
from rwr import conformal, intervals as iv, walker as wk
from rwr.output import _plain as plain, save, pct, rng as rng_
from rwr.predpower import combine
import watch as sk

SEEDS = {True: 20261243, False: 20261244}
if __name__ == "__main__": os.environ["AUDIT"] = "1" if "1" in sys.argv[1:] else "2"          # the worker processes read it too
FIRST = os.environ.get("AUDIT") == "1"; TAIL = "" if FIRST else "2"
PRO = json.loads((LAB / f"ch12/protocol{TAIL}.json").read_text()); POL = json.loads((LAB / f"results/ch12/policies{TAIL}.json").read_text())
OLD = np.array(json.loads((LAB / "results/ch12/policies.json").read_text())["A"]["theta"])          # the first audit's candidate
A, B, PHI = (np.array(x) for x in (POL["A"]["theta"], POL["B"]["theta"], POL["brace"]["phi"]))
SEED = SEEDS[FIRST]; S = PRO["sessions"]; LEVEL = PRO.get("interval_alpha", .05); ORDER = [k for k, _ in PRO["outcomes"]]
KEEP = ("fell", "braced", "hit", "dist", "head", "lean", "calm")
_kept = {}


def load(path):
    """The watch, read once by each worker process."""
    if path not in _kept: _kept[path] = pickle.loads(Path(path).read_bytes())
    return _kept[path]


def walk(job):
    """One walk. job: conditions c, policy name, options. Heavy logs are returned only if asked for."""
    c, who, opt = job; log = opt.get("log"); g = None
    if "guard" in opt:
        kind, tau, path = opt["guard"]; g = load(path).guard(kind, tau)
    r = wk.trial(dict(A=A, B=B, old=OLD)[who], c["w"], c["push"], seed=c["seed"], brace=PHI, guard=g, freeze=c.get("freeze"), log=bool(log))
    out = {k: r[k] for k in KEEP}; out["end"] = sk.outcome(r, PRO["hard_speed"], PRO["need_dist"])
    if log: out |= {k: r[k] for k in ("q", "v", "o", "swing", "clock", "warm")} | dict(w=c["w"], push=c["push"], seed=c["seed"])
    if log == "last" and r["fell"] >= 0: out["last"] = sk.last_helpful(out, PHI)
    return out


def summary(res, per):
    """Counts of outcomes, and rates with intervals that count days."""
    e = np.array([r["end"] for r in res]).reshape(-1, per); f = np.isin(e, ORDER[:2]); u = e == "complete"
    q = lambda x: dict(value=float(x.mean()), lo=float((c := iv.session_wilson(x.sum(1), per, LEVEL))[0]), hi=float(c[1]), k=int(x.sum()), n=x.size, by_day=x.sum(1),
                       naive=[float(z) for z in iv.wilson(x.sum(), x.size)], n_eff=float(iv.effective_trials(x.sum(1), per)))
    return dict(ends={k: int((e == k).sum()) for k in ORDER}, fall=q(f), hard=q(e == ORDER[0]), useful=q(u), stop=q(e == "safe stop"))


def paired(a, b, per):
    f = lambda x: np.array([r["fell"] >= 0 for r in x]).reshape(-1, per); x, y = f(a), f(b); d = (y.mean(1) - x.mean(1)); t = stats.ttest_1samp(d, 0); ci = t.confidence_interval(1 - LEVEL)
    return dict(diff=float(d.mean()), lo=float(ci.low), hi=float(ci.high), p=float(t.pvalue), only_a=int((x & ~y).sum()), only_b=int((y & ~x).sum()), both=int((x & y).sum()), neither=int((~x & ~y).sum()))


def clean(x):
    """JSON has no 'not a number': comparisons that could not be computed are stored as null."""
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list): return [clean(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def rate(k, n):
    lo, hi = iv.wilson(k, n, LEVEL); return dict(k=int(k), n=int(n), value=float(k / n), lo=float(lo), hi=float(hi))


# ---- failure hunt: nine numbers inside the declared conditions, each drawn on 0..1
def decode(z, limit):
    z = np.clip(z, 0, 1); lo, hi = np.array([.6, 0, -.05, .85, -.04]), np.array([1, 4, .05, 1, .04]); m = lo + z[:5] * (hi - lo)
    w = wk.replace(wk.SIM, mu=m[0], load=m[1], loadx=m[2], motor=m[3], bias=m[4])
    w = wk.replace(w, mu=w.mu - .1, motor=w.motor * .9, noise=1.5, delay=2, solref=.02, damp=1.0)
    return dict(w=w, push=[(float(wk.PUSH_TIME[0] + z[5] * np.diff(wk.PUSH_TIME)[0]), float(limit * (2 * z[6] - 1)))], seed=int(z[7] * 1e6))


def danger(r):
    """How close the walk came to a fall: above 1 means that it fell."""
    return 1 + r["hit"] if r["fell"] >= 0 else r["worst"]


def try_one(job):
    z, limit, opt = job; c = decode(z, limit); kind, tau, path = opt
    r = wk.trial(A, c["w"], c["push"], seed=c["seed"], brace=PHI, guard=load(path).guard(kind, tau), log=True)
    r["worst"] = float(max(np.abs(r["q"][:, 2]).max() / wk.FALL_PITCH, 1 - (r["q"][:, 1].min() + .93 - wk.FALL_HIP) / .5))
    return danger(r), sk.outcome(r), r["braced"], r["fell"], r["lean"]


def hunt(ex, rng, limit, opt, tries, rounds=10):
    Z = rng.random((tries, 8)); R = list(ex.map(try_one, [(z, limit, opt) for z in Z], chunksize=20)); random = [x[1] for x in R]
    n = tries // rounds; mu, sd = np.full(8, .5), np.full(8, .3); Q, T = [], []
    for _ in range(rounds):
        P = np.clip(mu + sd * rng.normal(size=(n, 8)), 0, 1); y = list(ex.map(try_one, [(z, limit, opt) for z in P], chunksize=10)); Q += list(P); T += y
        e = P[np.argsort([-x[0] for x in y])[:n // 8]]; mu, sd = e.mean(0), np.maximum(e.std(0), .04)
    fell = lambda r: [x[1] in ORDER[:2] for x in r]
    return dict(limit=limit, tries=tries, random=int(sum(fell(R))), directed=int(sum(fell(T))), per_round=[int(sum(fell(T[i:i + n]))) for i in range(0, tries, n)], first_random=int(np.argmax(fell(R))) + 1 if any(fell(R)) else None,
                first_directed=int(np.argmax(fell(T))) + 1 if any(fell(T)) else None, found=[dict(z=np.round(z, 3), braced=x[2], fell=x[3], lean=round(x[4], 2)) for z, x in list(zip(Z, R)) + list(zip(Q, T)) if x[1] in ORDER[:2]])


def main():
    t0 = time.time(); q = np.random.SeedSequence(SEED).spawn(9); G = lambda i: np.random.default_rng(q[i]); R = dict(protocol_sha256=hashlib.sha256((LAB / f"ch12/protocol{TAIL}.json").read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as ex:
        go = lambda cs, who, **o: list(ex.map(walk, [(c, who, o) for c in cs], chunksize=5))
        note = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True)
        # 1. Development days in the simulator: teach the watch, then choose a score by the rule in the protocol
        teach = [r for r in go(sk.conditions(G(0), False, 60, 5), "A", log=True) if r["fell"] < 0]; W = sk.Watch(teach, G(1)); note(f"taught on {len(teach)} walks")
        dev = go(sk.conditions(G(2), False, 100, 5), "A", log="last"); R["choice"] = watch_report(W, dev, {k: None for k in sk.SCORES}, True)
        falls = [r for r in dev if r["fell"] >= 0]; kind = max(sk.SCORES, key=lambda k: R["choice"][k]["in_time"]); R["score"] = kind; note(f"score chosen: {kind} {({k: round(v['in_time'], 2) for k, v in R['choice'].items()})}")
        # 2. Its threshold, from separate stand-in days, one walk a day
        cal = [r for r in go(sk.conditions(G(3), True, S["calibration_days"], 1), "A", log=True) if r["fell"] < 0]; s = [max(W.of(r, r["w"])[kind]) for r in cal]
        tau = float(conformal.threshold(s, S["alpha"])); R["tau"] = dict(value=tau if np.isfinite(tau) else None, simulator=R["choice"][kind]["tau"], n=len(cal), scores=np.sort(s)); note(f"tau {tau:.3f}, simulator's {R['tau']['simulator']:.3f}, {len(cal)} walks")
        path = str(Path(tmp) / "watch.pkl"); Path(path).write_bytes(pickle.dumps(W)); opt = dict(guard=(kind, tau, path))
        # 3. The simulator's verdict on A and B     4. The test on the stand-in, with the simulator's twin of every walk
        cs = sk.conditions(G(4), False, S["sim_days"], S["sim_trials"]); sim = {k: go(cs, k) for k in "AB"}; R["sim"] = {k: summary(v, S["sim_trials"]) for k, v in sim.items()}; R["sim_pair"] = paired(sim["A"], sim["B"], S["sim_trials"]); note("simulator")
        cr, ct = sk.conditions(G(5), True, S["real_days"], S["real_trials"]), sk.conditions(G(5), False, S["real_days"], S["real_trials"]); per = S["real_trials"]
        real = dict(A=go(cr, "A", log="last"), B=go(cr, "B"), stack=go(cr, "A", **opt)); twin = go(ct, "A"); note("stand-in")
        R["real"] = {k: summary(v, per) for k, v in real.items()}; R["pair"] = paired(real["A"], real["B"], per); R["guard_pair"] = paired(real["stack"], real["A"], per)
        R["watch"] = watch_report(W, real["A"], {k: R["choice"][k]["tau"] for k in sk.SCORES} | {kind: tau}, False)
        R["watch_sim_tau"] = watch_report(W, real["A"], {kind: R["choice"][kind]["tau"]}, False)[kind]
        day = lambda r, k: np.array([x["fell"] >= 0 for x in r], float).reshape(-1, k).mean(1)
        y, f, many = day(real["A"], per), day(twin, per), day(sim["A"], S["sim_trials"]); e, h, b = combine(y, f, many); e0, h0, _ = combine(y, f, many, weight=0)
        R["combined"] = dict(value=float(e), half=float(h), weight=float(b), alone=float(e0), alone_half=float(h0), corr=float(np.corrcoef(y, f)[0, 1]) if f.std() > 0 else 0.0)
        # what the walks looked like, by push size
        J = np.array([c["push"][0][1] for c in cr]); edges = [0, 5, 10, 15, 20]
        R["by_push"] = [dict(lo=a, hi=b_, n=int((m := (np.abs(J) >= a) & (np.abs(J) < b_)).sum()), **{k: int(sum(real[k][i]["fell"] >= 0 for i in np.flatnonzero(m))) for k in real}) for a, b_ in zip(edges, edges[1:])]
        R["by_direction"] = {n: dict(n=int(m.sum()), **{k: int(sum(real[k][i]["fell"] >= 0 for i in np.flatnonzero(m))) for k in real}) for n, m in (("forward", J > 0), ("backward", J < 0))}
        # which days were bad: falls by thirds of each daily condition
        F = {k: np.array([r["fell"] >= 0 for r in real[k]]) for k in real}; R["thirds"] = {}
        for a in ("mu", "load", "loadx", "motor", "bias"):
            v = np.array([getattr(c["w"], a) for c in cr]); R["thirds"][a] = [dict(lo=float(v[i].min()), hi=float(v[i].max()), n=len(i), **{k: int(F[k][i].sum()) for k in F}) for i in np.array_split(np.argsort(v, kind="stable"), 3)]
        R["anatomy"] = {k: dict(tipped=int(sum(abs(r["lean"]) > .9 for r in v if r["fell"] >= 0)), falls=int(F[k].sum()), times=[r["fell"] for r in v if r["fell"] >= 0], before_push=int(sum(0 <= r["fell"] < c["push"][0][0] / wk.DT for r, c in zip(v, cr))), head_fast=int(sum(r["fell"] >= 0 and r["head"] > 1 for r in v)),
            dist=[float(x) for x in np.percentile([r["dist"] for r in v if r["fell"] < 0], [10, 50, 90])] if (~F[k]).any() else None, calm=[float(x) for x in np.percentile([r["calm"] for r in v if r["end"] == "safe stop"], [50, 90])] if any(r["end"] == "safe stop" for r in v) else None) for k, v in real.items()}
        # 5. The hunt on the whole stack: gentle pushes for gate 6, then everything declared
        R["hunt"] = {"10": hunt(ex, G(6), 10.0, (kind, tau, path), 1000), "20": hunt(ex, G(7), 20.0, (kind, tau, path), 400)}; note(f"hunt {[(h['random'], h['directed']) for h in R['hunt'].values()]}")
        # 6. Outside the declared conditions: the pitch sensor sticks for 0.3 s, starting with the push
        if not FIRST: R["parts"] = parts(go, G(8)); note("one setting at a time")
        cf = [dict(c, freeze=(c["push"][0][0], .3)) for c in cr]; stuck = dict(A=go(cf, "A"), stack=go(cf, "A", **opt)); R["stuck"] = {k: summary(v, per) for k, v in stuck.items()}; note("stuck sensor")
    # Gates
    st, w = R["real"]["stack"], R["watch"][kind]; g = PRO["gates"]; small = R["hunt"]["10"]["random"] + R["hunt"]["10"]["directed"]
    passed = dict(G1=st["fall"]["hi"] <= g[0][2], G2=st["useful"]["lo"] >= g[1][2], G3=R["pair"]["diff"] > 0 and R["pair"]["p"] <= g[2][2], G4=np.isfinite(tau) and w["false"]["value"] <= g[3][2], G5=w["caught"]["value"] >= g[4][2], G6=small == 0)
    R["gates"] = {k: bool(v) for k, v in passed.items()}; R["verdict"] = "deploy" if all(passed.values()) else "do not deploy"
    R["raw"] = {k: [r["end"] for r in v] for k, v in real.items()}; R["push"] = J; R["dist"] = {k: [r["dist"] for r in v] for k, v in real.items()}
    if FIRST:
        (LAB / "results/ch12/audit1.json").write_text(json.dumps(clean(plain(dict(R, seed=SEED, seconds=round(time.time() - t0, 1)))), indent=1, allow_nan=False))
    else: finish(R, real, W, kind, tau, cr, ct, t0)
    for k, v in R["gates"].items(): print(k, "pass" if v else "FAIL")
    print("VERDICT:", R["verdict"], " seconds", round(time.time() - t0, 1))


SHIFT = dict(grip=("mu",), motors=("motor",), noise=("noise",), delay=("delay",), contact=("solref", "damp"), all=("mu", "motor", "noise", "delay", "solref", "damp"))


def parts(go, rng):
    """Diagnosis made after the first audit: the simulator with one of the stand-in's settings at a time."""
    st = rng.bit_generator.state; base = sk.conditions(rng, False, 40, 5); rng.bit_generator.state = st; real = sk.conditions(rng, True, 40, 5); out = {}
    for name, keys in (("none", ()), *SHIFT.items()):
        cs = [dict(c, w=wk.replace(c["w"], **{k: getattr(r["w"], k) for k in keys})) for c, r in zip(base, real)]
        out[name] = {who: summary(go(cs, key), 5)["fall"] for who, key in (("A", "old"), ("C", "A"))}
    return out


LEVELS = (.02, .05, .1, .15, .2, .3, .4, .5)


def finish(R, real, W, kind, tau, cr, ct, t0):
    """Extra tables, the numbers the text reads and the data of the web page."""
    first = json.loads((LAB / "results/ch12/audit1.json").read_text()); R["first"] = first
    T = [W.of(r, r["w"])[kind] for r in real["A"]]; ok = np.array([r["fell"] < 0 for r in real["A"]]); s = np.array(R["tau"]["scores"]); sweep = []
    for a in LEVELS:
        q = float(conformal.threshold(s, a)); f = np.array([sk.first_over(x, q) for x in T]); last = np.array([r.get("last", -1) for r in real["A"]])
        sweep.append(dict(level=a, tau=q if np.isfinite(q) else None, caught=float(((f >= 0) & (f + 1 <= last))[~ok].mean()) if (~ok).any() else None, false=float((f[ok] >= 0).mean())))
    R["sweep"] = sweep
    # why the chosen score is blind: the usual lean, and when good walks reach their largest score
    R["lean"] = dict(usual=W.mid / 4, forward_room=wk.FALL_PITCH - W.mid / 4, peak_early=float(np.mean([x.argmax() < 60 for x, o in zip(T, ok) if o])))
    rep = LAB / "results/ch12/repeat.json"; R["repeat"] = json.loads(rep.read_text()) if rep.exists() else None
    R["calm_steps"] = int((np.diff(wk.trial(A, seed=0, log=True)["swing"]) != 0).sum()); R["answers"] = answers(R); R["opener"] = opener(cr, ct); R["trace"] = trace(real["A"], T, tau); page = web(R, real, T, cr, tau, lambda: W.guard(kind, tau))
    N = numbers(R); save("ch12", clean(plain(R)), N, clean(plain(page)), seed=SEED, seconds=time.time() - t0, sources=["ch12/run.py", "ch12/watch.py", "ch12/protocol.json", "ch12/protocol2.json", "rwr/walker.py", "rwr/ensemble.py",
        "rwr/conformal.py", "rwr/intervals.py", "rwr/predpower.py", "results/ch12/policies.json", "results/ch12/policies2.json", "results/ch12/audit1.json", "results/ch12/repeat.json"])


def answers(R):
    """Exercises: 1 by hand on counts given in the text; 2 smallest clean test; 3 two attempts; 4 from the sweep."""
    lo, hi = iv.session_wilson(np.array([1, 0, 0, 2, 0, 0, 0, 1, 0, 0]), 10)
    ex1 = dict(k=4, n=100, naive=[float(x) for x in iv.wilson(4, 100)], days=[float(lo), float(hi)], n_eff=float(iv.effective_trials(np.array([1, 0, 0, 2, 0, 0, 0, 1, 0, 0]), 10)))
    clean_n = lambda p, a: int(np.ceil(np.log(a) / np.log(1 - p)))
    return dict(ex1=ex1, ex2={str(p): {str(a): clean_n(p, a) for a in (.05, .025)} for p in (.05, .01, .001)}, ex3={str(k): 1 - .95**k for k in (1, 2, 5, 10)}, ex4=R["sweep"])


def strip(theta, c, **o):
    r = wk.trial(theta, c["w"], c["push"], seed=c["seed"], log=True, **o); return r, np.round(r["q"][::5], 3)


def web(R, real, T, cr, tau, guard):
    """A few whole walks at 20 pictures a second, with and without the fallback, and the outcome of every walk."""
    kinds = []; a = R["raw"]["A"]
    for i, (r, x) in enumerate(zip(real["A"], T)):
        f = sk.first_over(x, tau); fell = r["fell"] >= 0
        kinds.append("in time" if fell and 0 <= f < r["last"] else "late" if fell and f >= 0 else "silent" if fell else "false alarm" if f >= 0 else "calm")
    R["kinds"] = {k: kinds.count(k) for k in ("in time", "late", "silent", "false alarm", "calm")}; out = []
    for k, n in (("in time", 2), ("late", 2), ("silent", 1), ("false alarm", 1), ("calm", 2)):
        for i in [i for i, x in enumerate(kinds) if x == k][:n]:
            r, q = strip(A, cr[i]); g, h = strip(A, cr[i], guard=guard(), brace=PHI); t, j = cr[i]["push"][0]
            out.append(dict(kind=k, day=cr[i]["day"] + 1, walk=i % S["real_trials"] + 1, push=[round(t, 2), round(j, 1)], free=dict(q=q, w=np.round(np.minimum(T[i][::5] / tau, 3), 2), fell=r["fell"], end=a[i], last=real["A"][i].get("last")),
                            alarm=sk.first_over(T[i], tau), helped=dict(q=h, fell=g["fell"], braced=g["braced"], end=R["raw"]["stack"][i])))
    return dict(walks=out, order=ORDER, raw=R["raw"], dist={k: np.round(v, 2) for k, v in R["dist"].items()}, push=np.round(R["push"], 1), per=S["real_trials"], sweep=R["sweep"], gates=PRO["gates"], passed=R["gates"], tau=tau,
                intervals={k: {n: [v[n]["lo"], v[n]["hi"], v[n]["k"]] for n in ("fall", "useful")} for k, v in R["real"].items()}, level=LEVEL)


def trace(res, T, tau):
    """The score in every fall of the candidate, with its last helpful moment."""
    return [dict(w=np.round(w / tau, 4), fell=r["fell"], last=r["last"], alarm=sk.first_over(w, tau)) for r, w in zip(res, T) if r["fell"] >= 0][:12]


def opener(cr, ct):
    """The first audit's candidate: the first walk that it completes in the simulator and loses on the stand-in, shown in both."""
    for a, b in zip(ct, cr):
        x, y = wk.trial(OLD, a["w"], a["push"], seed=a["seed"], log=True), wk.trial(OLD, b["w"], b["push"], seed=b["seed"], log=True)
        if x["fell"] < 0 and x["dist"] >= 3 and y["fell"] >= 0:
            return dict(sim=np.round(x["q"][::5], 4), real=np.round(y["q"][::5], 4), fell=y["fell"], hit=y["hit"], push=a["push"][0], day=a["day"] + 1, dist=x["dist"])


def numbers(R):
    F, W, A = R["first"], R["watch"], R["anatomy"]; k = R["score"]; ci = lambda q, d=1: rng_((q["lo"], q["hi"]), d); p = lambda x: pct(x, 1); f1 = lambda x: f"{x:.1f}"; th = lambda n: f"{n:,}".replace(",", "\\,")
    old = {q: json.loads((LAB / f"results/ch12/withdrawn/{q}.json").read_text()) for q in ("first", "second")}
    q10 = R["hunt"]["10"]; t = np.array([x["fell"] for x in q10["found"]]) * .01; st = R["real"]["stack"]; sw = [x for x in R["sweep"] if x["level"] == .5][0]; f = st["fall"]
    N = dict(RealN="300", OpenDist=f1(R["opener"]["dist"]), CalN=str(R["tau"]["n"]), FaCalN=str(F["tau"]["n"]), CalNeed=str(conformal.smallest_n(S["alpha"])), WdFirst=str(old["first"]["real"]["A"]["fall"]["k"]), WdCalFalls=str(60 - old["first"]["tau"]["n"]),
        FaDiff=f"{100 * F['pair']['diff']:.0f}", FaDiffCI=f"{100 * F['pair']['lo']:.0f} to {100 * F['pair']['hi']:.0f}", FaCorr=f"{F['combined']['corr']:.2f}".replace("-", "$-$"), FaBefore=str(F["anatomy"]["A"]["before_push"]),
        FaDevFalls=str(F["choice"][F["score"]]["caught"]["n"]), FaDevBest=str(F["choice"][F["score"]]["caught"]["k"]), DevFalls={0: "no", 1: "one"}.get(500 - R["choice"][k]["false"]["n"], str(500 - R["choice"][k]["false"]["n"])), DevN="500",
        PartsN="200", PartsADelay=pct(R["parts"]["delay"]["A"]["value"]), PartsAContact=pct(R["parts"]["contact"]["A"]["value"]), PartsCDelay=pct(R["parts"]["delay"]["C"]["value"]), PartsCAll=p(R["parts"]["all"]["C"]["value"]),
        PairDiff=f"{100 * R['pair']['diff']:.0f}", PairCI=f"{100 * R['pair']['lo']:.0f} to {100 * R['pair']['hi']:.0f}", PairOnlyD=str(R["pair"]["only_b"]), PairOnlyC={1: "one"}.get(R["pair"]["only_a"], str(R["pair"]["only_a"])),
        CsNaiveHi=p(iv.wilson(f["k"], f["n"], LEVEL)[1]), CsNeff=f"{f['n_eff']:.0f}", CsDays=["zero", "one", "two", "three", "four", "five", "six"][int(sum(np.array(f["by_day"]) > 0))], CaSimUseK=["none"][0] if R["sim"]["A"]["useful"]["k"] == 0 else str(R["sim"]["A"]["useful"]["k"]), CaUseK="none" if R["real"]["A"]["useful"]["k"] == 0 else str(R["real"]["A"]["useful"]["k"]),
        CSteps=str(R["calm_steps"]), SimTauLean=pct(R["watch_sim_tau"]["false"]["value"]), FalseK={5: "five"}.get(W[k]["false"]["k"], str(W[k]["false"]["k"])), GoodN=str(W[k]["false"]["n"]), FalseRate=p(W[k]["false"]["value"]), CaughtK={0: "none", 1: "one"}.get(W[k]["caught"]["k"], str(W[k]["caught"]["k"])), CaughtCI=ci(W[k]["caught"], 0),
        SweepFalseHi=pct(sw["false"]), SweepCaughtHi=pct(sw["caught"]), HuntRand=str(q10["random"]), HuntDir=str(q10["directed"]), HuntAll=str(len(q10["found"])), HuntTlo=f1(np.percentile(t, 10)), HuntThi=f1(np.percentile(t, 90)), HuntSilent=str(sum(x["braced"] < 0 for x in q10["found"])),
        BiasFirst=["none", "one", "two", "three", "four", "five", "six"][R["thirds"]["bias"][0]["A"]], StuckFall=pct(R["stuck"]["stack"]["fall"]["value"]), StuckCI=ci(R["stuck"]["stack"]["fall"], 0), DaK=str(R["real"]["B"]["fall"]["k"]), DaTipped="all" if A["B"]["tipped"] == A["B"]["falls"] else str(A["B"]["tipped"]), DaHead=str(A["B"]["head_fast"]), DaHard=str(R["real"]["B"]["hard"]["k"]),
        UsualDeg=f"{np.degrees(R['lean']['usual']):.0f}", AlarmDeg=f"{np.degrees(R['lean']['usual'] + R['tau']['value']):.0f}", PeakEarly="every one" if R["lean"]["peak_early"] == 1 else pct(R["lean"]["peak_early"]), TauDeg=f"{np.degrees(R['tau']['value']):.0f}", CaTlo=f1(min(A["A"]["times"]) * .01), CaThi=f1(max(A["A"]["times"]) * .01), FaRealFallK=str(F["real"]["A"]["fall"]["k"]))
    # the four training runs side by side: the audited one, then the three of repeat.py
    one = {k: dict(falls=src["real"][w]["fall"]["k"], complete=src["real"][w]["useful"]["k"], dist=src["anatomy"][w]["dist"][1]) for k, src, w in (("A", F, "A"), ("B", F, "B"), ("C", R, "A"), ("D", R, "B"))}
    for tag, x in zip(("One", "Two", "Three", "Four"), [one] + [{k: v["real"] for k, v in y.items()} for y in R["repeat"].values()]):
        for k in "ABCD": N["Rep" + tag + k] = pct(x[k]["falls"] / 300)
        N["Rep" + tag + "Use"], N["Rep" + tag + "Dist"] = pct(x["C"]["complete"] / 300), f1(x["C"]["dist"])
    y = list(R["repeat"].values()); N |= dict(RepFourEarly=str(y[2]["C"]["real"]["before_push"]), RepFourK=str(y[2]["C"]["real"]["falls"]))
    # gate 1 at the first protocol's level, for a clean record, and for falls that each have a day of their own
    end = lambda k, a=LEVEL, D=S["real_days"]: float(iv.session_wilson(np.r_[np.ones(k), np.zeros(D - k)], S["real_trials"], a)[1]); lim = PRO["gates"][0][2]
    N |= dict(CsHiNF=p(float(iv.session_wilson(np.array(f["by_day"]), S["real_trials"], .05)[1])), ZeroHi=p(end(0)), OneHi=p(end(1)), ZeroDays=str(next(D for D in range(2, 999) if end(0, D=D) <= lim)),
              MaxFalls=["none", "one", "two", "three", "four", "five", "six", "seven", "eight"][max(k for k in range(1, 9) if end(k) <= lim)],
              WdFirstB=str(old["first"]["real"]["B"]["fall"]["k"]), WdC=str(old["second"]["real"]["A"]["fall"]["k"]), WdCs=str(old["second"]["real"]["stack"]["fall"]["k"]), WdD=str(old["second"]["real"]["B"]["fall"]["k"]))
    small = {0: "none", 5: "five", 6: "six"}
    for tag, src, who in (("Fa", F, "A"), ("Fb", F, "B"), ("Ca", R, "A"), ("Cs", R, "stack"), ("Da", R, "B")):
        for w in ("sim", "real"):
            if who not in src[w]: continue
            q = src[w][who]; z = tag + ("Sim" if w == "sim" else "Real" if src is F else ""); N |= {z + "Fall": p(q["fall"]["value"]), z + "FallCI": ci(q["fall"]), z + "Use": p(q["useful"]["value"]) if q["useful"]["k"] else "none"}
        N[tag + "Dist"] = f1(src["anatomy"][who]["dist"][1])
    N |= dict(CaK=small.get(R["real"]["A"]["fall"]["k"], str(R["real"]["A"]["fall"]["k"])), CsK=small.get(f["k"], str(f["k"])))
    for g, w in zip(("G1", "G2", "G3", "G4", "G5", "G6"), ("One", "Two", "Three", "Four", "Five", "Six")): N["Gate" + w] = "passed" if R["gates"][g] else "\\textbf{not passed}"
    return N


def watch_report(W, res, tau, fit):
    """Alarms on unassisted walks. in_time: an alarm at step t starts the fallback at t + 1, which must be no later than the last helpful step."""
    T = [W.of(r, r["w"]) for r in res]; ok = np.array([r["fell"] < 0 for r in res]); out = {}
    for k in tau:
        t = float(np.quantile([max(x[k]) for x, o in zip(T, ok) if o], .95)) if fit else tau[k]; first = np.array([sk.first_over(x[k], t) for x in T]); f = np.flatnonzero(~ok)
        last = np.array([res[i]["last"] for i in f]); a = first[f]; good = (a >= 0) & (a + 1 <= last); early = np.array([0 <= a[j] < round(res[i]["push"][0][0] / wk.DT) for j, i in enumerate(f)], bool)
        out[k] = dict(tau=t if np.isfinite(t) else None, in_time=float(good.mean()) if len(f) else 0.0, caught=rate(good.sum(), max(len(f), 1)), falls=len(f), late=int(((a >= 0) & (a + 1 > last) & (last >= 0)).sum()), silent=int((a < 0).sum()), hopeless=int((last < 0).sum()), before_push=int(early.sum()),
                      false=rate((first[ok] >= 0).sum(), ok.sum()), lead=((last - a - 1) * wk.DT)[(a >= 0) & (last >= 0)], warn=((np.array([res[i]["fell"] for i in f]) - a) * wk.DT)[a >= 0], room=(np.array([res[i]["fell"] for i in f]) - last)[last >= 0] * wk.DT)
    return out


if __name__ == "__main__":
    main()
