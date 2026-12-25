"""Chapter 11 experiments. One command, CPU only, four processes:  python ch11/run.py   (several minutes: about 200,000 trips)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import intervals as iv, rover as rv, rover_policy as rp, stack as K
from rwr.output import save, pct, rng as span

SEED = 20261111
FAULTS = list(K.FAULT); PAIRS = list(itertools.combinations(FAULTS, 2)); BAD = 9.0        # z far beyond every limit
CHUNK, CHUNKS, LAYERS = 2500, 40, 8                                                        # brute force; chunks that are also driven without the filter
HUNTS, ROUNDS, POP, ELITE, FINAL = 10, 5, 500, 50, 2000
PATCH = K.LIMIT | dict(bias=.05)                                                           # the fix: a marker that corrects the sideways reading
S = None


def start(seed=SEED):
    """Train the stack. Every process does this for itself, with the same seed."""
    global S, SEED
    SEED = seed; S = K.Stack(np.random.default_rng(np.random.SeedSequence([SEED, 1])))


def rng(*k): return np.random.default_rng(np.random.SeedSequence([SEED, *k]))
def bumps(g, n): return g.normal(size=(K.STEPS, n, 3))
def log_n(z, m, s): return (-.5 * ((z - m) / s)**2 - np.log(s)).sum(-1)


def forced(names, n, g, sign=1):
    """Trips with the named ingredients at their worst and nothing else wrong. Place and times are random."""
    z = np.zeros((n, K.DIM)); z[:, [0, 4, 7]] = g.normal(size=(n, 3))
    for k in names: z[:, K.FAULT[k]] = BAD * sign
    return z


def single(i):
    g, n = rng(2, i), 500; q = [S.run(forced([FAULTS[i]], n, g, s), bumps(g, n)) for s in (1, -1)]
    return dict(name=FAULTS[i], trips=2 * n, fails=int(sum(r["fail"].sum() for r in q)), low=float(min(r["low"].min() for r in q)))


def pair(i):
    g, n = rng(3, i), 200; r = S.run(forced(PAIRS[i], n, g), bumps(g, n)); return dict(pair=PAIRS[i], trips=n, fails=int(r["fail"].sum()))


def causes(z, b, fails):
    """For each failed trip: which ingredients had to be there? Switch each off in turn and replay with the same bumps."""
    i = np.flatnonzero(fails); out = []
    if not len(i): return []
    for k in FAULTS:
        y = z[i].copy(); y[:, K.FAULT[k]] = 0; out.append(~S.run(y, b[:, i])["fail"])
    return ["+".join(k for k, a in zip(FAULTS, row) if a) or "none" for row in np.array(out).T]


def brute(i):
    g = rng(4, i); z = g.normal(size=(CHUNK, K.DIM)); b = bumps(g, CHUNK); r = S.run(z, b); f = r["fail"]
    out = dict(n=CHUNK, fails=int(f.sum()), z=z[f], causes=causes(z, b, f), filter_only=int((r["r"]["t_fell"] >= 0).sum()))
    if i < LAYERS:
        a = S.run(z, b, use_filter=False); out |= dict(monitor_only=int(a["fail"].sum()), neither=int((a["r"]["t_fell"] >= 0).sum()))
    if i == 0: out["stopped"] = float((S.run(z[:1000], b[:, :1000], full=True)["stop"] < K.NEVER).mean())
    return out


def hunt(g):
    """Cross-entropy method: sample, keep the tenth that came closest to the edge, move the sampler towards them, repeat."""
    m, s, rounds, Z, B, fail = np.zeros(K.DIM), np.ones(K.DIM), [], [], [], []
    for _ in range(ROUNDS):
        z = m + s * g.normal(size=(POP, K.DIM)); b = bumps(g, POP); r = S.run(z, b); best = np.argsort(r["low"], kind="stable")[:ELITE]
        rounds.append(dict(hit=float(r["fail"].mean()), level=float(r["low"][best[-1]]), mean=m, sd=s, z=z[:, [1, 5, 6]], fail=r["fail"]))
        Z.append(z); B.append(b); fail.append(r["fail"]); m, s = .8 * z[best].mean(0) + .2 * m, np.maximum(.8 * z[best].std(0) + .2 * s, .3)
    return m, s, rounds, np.concatenate(Z), np.concatenate(B, 1), np.concatenate(fail)


def weighted(g, parts, n=FINAL):
    """Importance sampling. parts: [(share, mean, sd)]; the everyday distribution is always one of them, so no weight exceeds 1 / its share."""
    which = g.choice(len(parts), n, p=[q[0] for q in parts]); M, D = np.array([q[1] for q in parts]), np.array([q[2] for q in parts])
    z = M[which] + D[which] * g.normal(size=(n, K.DIM)); b = bumps(g, n)
    w = np.exp(log_n(z, 0, np.ones(K.DIM)) - np.logaddexp.reduce([np.log(q[0]) + log_n(z, q[1], q[2]) for q in parts], axis=0)); return z, b, w


def summary(f, w):
    x = f * w; sd = float(x.std(ddof=1)); p = float(x.mean()); return dict(p=p, se=sd / len(x)**.5, hit=float(f.mean()), var=sd**2)


ZERO, ONE = np.zeros(K.DIM), np.ones(K.DIM)


def pair_parts(names):
    """One sampler per dangerous pair: both ingredients pushed to about two standard deviations, all else as usual."""
    parts = [(.1, ZERO, ONE)]
    for a in names:
        m, s = ZERO.copy(), ONE.copy(); m[[K.FAULT[k] for k in a]] = 2.0; s[[K.FAULT[k] for k in a]] = .7; parts.append((.9 / len(names), m, s))
    return parts


def study(job):
    i, dangerous = job; g = rng(5, i); m, s, rounds, z, b, f = hunt(g)
    zi, bi, w = weighted(g, [(.1, ZERO, ONE), (.9, m, s)]); one = summary(S.run(zi, bi)["fail"], w)
    zp, bp, wp = weighted(g, pair_parts(dangerous)); fp = S.run(zp, bp)["fail"]
    out = dict(rounds=rounds if i == 0 else [{k: r[k] for k in ("hit", "level")} for r in rounds], found=int(f.sum()), causes=causes(z, b, f), one=one, pairs=summary(fp, wp))
    old = S.limit; S.limit = PATCH; k = np.flatnonzero(f)
    out |= dict(replay_fails=int(S.run(z[k], b[:, k])["fail"].sum()), patched=summary(S.run(zp, bp)["fail"], wp)); S.limit = old
    S.react = 0; out["instant"] = summary(S.run(zp, bp)["fail"], wp); S.react = K.REACT
    if i == 0:
        S.limit = PATCH; m2, s2, r2, z2, b2, f2 = hunt(rng(6, 0)); out["second"] = dict(found=int(f2.sum()), causes=causes(z2, b2, f2), hits=[r["hit"] for r in r2]); S.limit = old
    return out


def opener(_):
    """One pair, one set of bumps: error alone, shove alone, both. The first draw in which both together go over."""
    g = rng(7)
    for tries in range(1, 200):
        z = forced([], 1, g); b = bumps(g, 1); Z = np.repeat(z, 3, 0); Z[[0, 2], 1] = 2.0; Z[[1, 2], 5] = 2.0; r = S.run(Z, np.repeat(b, 3, 1), full=True)
        if r["fail"][2]: break
    q = K.world(Z); out = []
    for i in range(3):
        t = int(min(r["stop"][i], K.STEPS)); s = r["r"]["s"][:, i]; fell = int(r["r"]["t_fell"][i]); end = t if fell < 0 or t < fell else fell; slide = rv.stop_distance() if t < K.STEPS and end == t else 0.
        rest = s[end, :2] + slide * np.array([np.cos(s[end, 2]), np.sin(s[end, 2])])
        out.append(dict(path=np.round(s[:end + 1, :2], 3), read=np.round(r["r"]["obs"][:min(end + 1, K.STEPS), i, :2], 3), rest=np.round(rest, 3), stopped=t < K.STEPS, fail=bool(r["fail"][i]), alarm=t - K.REACT if t < K.STEPS else -1))
    return dict(tries=tries, trips=out, bias=float(q["bias"][2]), shove=float(q["shove"][2]), t_blow=int(q["t_blow"][2]))


def answers():
    w = (.01 / .5)**2; hits = 45; p = hits / 200 * w; x = np.r_[np.full(hits, w), np.zeros(200 - hits)]
    return dict(ex1=dict(weight=w, p=p, rel=float(x.std() / 200**.5 / p), brute=float(1 / (p * (x.std() / 200**.5 / p)**2))),
                ex2={str(n): dict(one=n, two=n * (n - 1) // 2, three=n * (n - 1) * (n - 2) // 6) for n in (6, 20)},
                ex3=dict(before=2.0e-3 + .4e-3 + .1e-3, after=.4e-3 + .1e-3, replay=190 / 200))


def audit(seed=SEED):
    """The whole study for one trained stack."""
    t0 = time.time(); R = {}; clock = lambda what: print(what, round(time.time() - t0), flush=True)
    with Pool(4, start, (seed,)) as pool:
        go = lambda f, jobs: pool.map(f, jobs, chunksize=1)
        R["singles"], R["pairs"] = go(single, range(len(FAULTS))), go(pair, range(len(PAIRS))); clock("pairs")
        dangerous = [p["pair"] for p in R["pairs"] if p["fails"] >= .05 * p["trips"]]; R["dangerous"] = dangerous
        B = go(brute, range(CHUNKS)); n, f = CHUNK * CHUNKS, sum(b["fails"] for b in B); lo, hi = iv.wilson(f, n); m = CHUNK * LAYERS
        count = lambda c: {k: c.count(k) for k in sorted(set(c), key=lambda k: (-c.count(k), k))}
        R["brute"] = dict(n=n, fails=f, p=f / n, lo=lo, hi=hi, causes=count([c for b in B for c in b["causes"]]), stopped=B[0]["stopped"], layer_trips=m, z=np.round(np.concatenate([b["z"] for b in B])[:, [1, 5, 6]], 2),
                          layers=dict(neither=sum(b.get("neither", 0) for b in B) / m, filter=sum(b["filter_only"] for b in B[:LAYERS]) / m, monitor=sum(b.get("monitor_only", 0) for b in B) / m, both=sum(b["fails"] for b in B[:LAYERS]) / m)); clock("brute")
        H = go(study, [(i, dangerous) for i in range(HUNTS)]); clock("hunts"); R["opener"] = go(opener, [0])[0]
    for h in H: h["causes"] = count(h["causes"])
    H[0]["second"]["causes"] = count(H[0]["second"]["causes"]); R["hunts"] = H
    pool_ = lambda k: dict(p=float(np.mean([h[k]["p"] for h in H])), se=float(np.std([h[k]["p"] for h in H], ddof=1) / HUNTS**.5), var=float(np.mean([h[k]["var"] for h in H])))
    R["pooled"] = {k: pool_(k) for k in ("one", "pairs", "patched", "instant")}; p = R["brute"]["p"]
    cover = lambda k: sum(h[k]["p"] - 1.96 * h[k]["se"] <= p <= h[k]["p"] + 1.96 * h[k]["se"] for h in H); R["cover"] = dict(one=cover("one"), pairs=cover("pairs"))
    R["speedup"] = float(p * (1 - p) / R["pooled"]["pairs"]["var"]); R["answers"] = answers()
    return R


def main():
    t0 = time.time(); R = audit(); B, H = R["brute"], R["hunts"]
    web = dict(pairs=R["pairs"], singles=R["singles"], rounds=[dict(hit=r["hit"], z=np.round(r["z"], 2), fail=r["fail"].astype(int)) for r in H[0]["rounds"]], p=B["p"], lo=B["lo"], hi=B["hi"], n=B["n"], fails=B["fails"],
               hunts=[dict(found=h["found"], one=h["one"], pairs=h["pairs"], replay=h["replay_fails"], patched=h["patched"]) for h in H], trips=R["opener"])
    H[0]["rounds"] = [{k: v for k, v in r.items()} for r in H[0]["rounds"]]
    save("ch11", R, numbers(R), web, seed=SEED, seconds=time.time() - t0, sources=["ch11/run.py", "rwr/stack.py", "rwr/filters.py", "rwr/rover_policy.py", "rwr/rover.py", "rwr/ensemble.py"])
    print("seconds", round(time.time() - t0, 1))


def numbers(R):
    B, H, P = R["brute"], R["hunts"], R["pooled"]; big = lambda x: f"{x:,}".replace(",", "\\,") if x >= 1e4 else str(x); pc2 = lambda x: f"{100 * x:.2f}\\%"
    share = lambda c, k: sum(v for a, v in c.items() if a == k) / max(sum(c.values()), 1); h = H[0]
    first = lambda q, k: [x[k]["p"] for x in q]
    N = dict(Tau=str(K.REACT * rv.DT), BruteN=big(B["n"]), BruteFails=str(B["fails"]), P=pc2(B["p"]), PCI=f"{pc2(B['lo'])} to {pc2(B['hi'])}", OneIn=f"{1 / B['p']:.0f}", NoneThree=pct((1 - B["p"])**300), NeedOne=f"{np.log(.05) / np.log(1 - B['p']):.0f}", Stopped=pct(B["stopped"]),
             LayerN=big(B["layer_trips"]), LayNone=pct(B["layers"]["neither"], 2), LayFilter=pct(B["layers"]["filter"], 2), LayMonitor=pct(B["layers"]["monitor"], 2), LayBoth=pct(B["layers"]["both"], 2),
             SingleTrips=str(R["singles"][0]["trips"]), SingleFails=str(sum(s["fails"] for s in R["singles"])), SingleLow=f"{100 * min(s['low'] for s in R['singles']):.0f}", PairTrips=str(R["pairs"][0]["trips"]), PairAll=str(sum(p["trips"] for p in R["pairs"])), PairBad=str(len(R["dangerous"])),
             Hunts=str(HUNTS), HuntTrips=str(ROUNDS * POP), Found=str(h["found"]), HitFirst=pct(h["rounds"][0]["hit"], 1), HitLast=pct(h["rounds"][-1]["hit"]), HitTimes=f"{h['rounds'][-1]['hit'] / B['p']:.0f}",
             HitLo=pct(min(x["rounds"][-1]["hit"] for x in H)), HitHi=pct(max(x["rounds"][-1]["hit"] for x in H)), OneP=pc2(P["one"]["p"]), OneLo=pc2(min(first(H, "one"))), OneHi=pc2(max(first(H, "one"))), OneCover=str(R["cover"]["one"]), OneFirst=pc2(h["one"]["p"]),
             OneFirstCI=f"{pc2(max(h['one']['p'] - 1.96 * h['one']['se'], 0))} to {pc2(h['one']['p'] + 1.96 * h['one']['se'])}", PairP=pc2(P["pairs"]["p"]), PairPCI=f"{pc2(P['pairs']['p'] - 2.262 * P['pairs']['se'])} to {pc2(P['pairs']['p'] + 2.262 * P['pairs']['se'])}", PairLo=pc2(min(first(H, "pairs"))), PairHi=pc2(max(first(H, "pairs"))), PairCover=str(R["cover"]["pairs"]), PairMiss=("none", "one", "two", "three", "four")[HUNTS - R["cover"]["pairs"]],
             Final=str(FINAL), Speed=f"{R['speedup']:.0f}", Replay=str(h["replay_fails"]), ReplayFixed=pct(1 - h["replay_fails"] / h["found"]), Patched=pc2(P["patched"]["p"]), PatchedCI=f"{pc2(P['patched']['p'] - 2.262 * P['patched']['se'])} to {pc2(P['patched']['p'] + 2.262 * P['patched']['se'])}", PatchDrop=pct(1 - P["patched"]["p"] / P["pairs"]["p"]),
             PatchFactor=f"{P['pairs']['p'] / P['patched']['p']:.1f}", SecondFound=str(h["second"]["found"]), SecondHit=pct(h["second"]["hits"][-1]), Instant=pc2(P["instant"]["p"]), OpenTries=str(R["opener"]["tries"]))
    for k, v in {tuple(p["pair"]): p["fails"] / p["trips"] for p in R["pairs"]}.items(): N["Pr" + k[0].title() + k[1].title()] = pct(v)
    for nm, c in (("Br", B["causes"]), ("Hu", h["causes"]), ("Se", h["second"]["causes"])):
        for a, k in (("BiasShove", "bias+shove"), ("BiasSpin", "bias+spin"), ("ShoveSpin", "shove+spin"), ("Any", "none"), ("Three", "bias+shove+spin")): N[nm + a] = pct(share(c, k))
        N[nm + "Rest"] = pct(1 - sum(share(c, k) for k in ("bias+shove", "bias+spin", "shove+spin", "none", "bias+shove+spin")))
    x = json.loads((LAB / "results/ch11/repeat.json").read_text())                # a second trained stack, from ch11/repeat.py
    N |= dict(RepP=pc2(x["p"]), RepPCI=f"{pc2(x['lo'])} to {pc2(x['hi'])}", RepPairBad=str(x["dangerous"]), RepBiasDrift=pct(x["bias_drift"]), RepOneCover=str(x["cover"]["one"]), RepPairCover=str(x["cover"]["pairs"]),
              RepPairP=pc2(x["pairs"]), RepFactor=f"{x['pairs'] / x['patched']:.1f}", RepHitLo=pct(x["hit"][0]), RepHitHi=pct(x["hit"][1]))
    if x["single_fails"]: raise ValueError("the text says that the second stack also survived every single ingredient")
    return N


if __name__ == "__main__":
    main()
