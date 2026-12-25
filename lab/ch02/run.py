"""Chapter 2 experiments. One command, CPU only:  python ch02/run.py

Writes results/ch02/results.json (every number), record.json (what produced it),
web_cases.json (shared test cases for the web page) and tex/ch02-numbers.tex.
"""
import hashlib, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import cart, intervals as iv

OUT, TEX = LAB / "results/ch02", LAB.parent / "tex/ch02-numbers.tex"
SEED = 20261222
N = 50
DESIGNS = [(1, 50), (2, 25), (5, 10), (10, 5), (25, 2), (50, 1)]   # sessions x trials
REPEATS = 10_000


def exact_coverage(method, n, p):
    k = np.arange(n + 1)
    lo, hi = method(k, n)
    pmf = stats.binom.pmf(k, n, np.asarray(p)[:, None])
    return (pmf * ((lo <= np.asarray(p)[:, None]) & (np.asarray(p)[:, None] <= hi))).sum(1)


def true_rate(w, sd=cart.MU_SD, n_mu=161, n_side=64):
    """Failure rate by quadrature: a grid over friction, start speed and sensor error."""
    a, b = (cart.MU_LO - cart.MU_NOM) / sd, (cart.MU_HI - cart.MU_NOM) / sd
    q = (np.arange(n_mu) + .5) / n_mu
    mu = stats.truncnorm.ppf(q, a, b, cart.MU_NOM, sd)
    u = (np.arange(n_side) + .5) / n_side
    v, e = np.meshgrid(cart.V_LO + u * (cart.V_HI - cart.V_LO), stats.norm.ppf(u) * cart.EPS_SD)
    pf = (cart.final_distance(w, mu[:, None], v.ravel(), e.ravel()) < 0).mean(1)
    p = pf.mean()
    return mu, pf, p, pf.var() / (p * (1 - p))


def evaluate(w, rng, S, m, repeats, sd=cart.MU_SD):
    mu = cart.draw_mu(rng, (repeats, S), sd)[..., None]
    v, e = cart.draw_trials(rng, (repeats, S, m))
    return (cart.final_distance(w, mu, v, e) < 0).sum(-1)


def rate(x):
    lo, hi = iv.wilson(int(np.sum(x)), len(x))
    return dict(value=float(np.mean(x)), lo=float(lo), hi=float(hi))


def coverage(f, m, p):
    S, k = f.shape[1], f.sum(1)
    out = {}
    methods = {"wilson": iv.wilson(k, S * m)}
    if S > 1:
        methods["session_t"] = iv.session_t(f, m)
        methods["session_wilson"] = iv.session_wilson(f, m)
    for name, (lo, hi) in methods.items():
        out[name] = rate((lo <= p) & (p <= hi)) | dict(width=float(np.mean(hi - lo)))
    out["none_failed"] = rate(k == 0)
    return out


def main():
    t0, start = time.time(), datetime.now(timezone.utc)
    seeds = np.random.SeedSequence(SEED).spawn(8)
    R = {}
    w = cart.fit_policy(*cart.demonstrations(np.random.default_rng(seeds[0])))
    R["policy"] = w.tolist()

    # 1. Independent trials: exact coverage, no simulation
    ps = np.round(np.arange(.005, .5001, .005), 4)
    R["exact"] = dict(p=ps.tolist(), **{f"{nm}_{n}": exact_coverage(m, n, ps).tolist()
        for n in (10, 50) for nm, m in (("wald", iv.wald), ("wilson", iv.wilson), ("clopper", iv.clopper_pearson))})
    R["nine_of_ten"] = {nm: [float(x) for x in m(1, 10)] for nm, m in
                        (("wald", iv.wald), ("wilson", iv.wilson), ("clopper", iv.clopper_pearson))}
    R["same_rate"] = {str(n): [float(x) for x in iv.wilson(n // 10, n)] for n in (10, 20, 50, 100, 500, 1000)}
    R["zero"] = {str(n): dict(exact=1 - .05 ** (1 / n), three=3 / n) for n in (10, 20, 30, 50, 100, 300, 1000)}

    # 2. The cart
    mu, pf, p, icc = true_rate(w)
    R["cart"] = dict(p=float(p), icc=float(icc), mu=mu.tolist(), pf=pf.tolist(),
                     p_low=float(np.interp(.40, mu, pf)), p_nom=float(np.interp(.50, mu, pf)))
    R["designs"] = []
    for (S, m), s in zip(DESIGNS, seeds[1].spawn(len(DESIGNS))):
        f = evaluate(w, np.random.default_rng(s), S, m, REPEATS)
        k = f.sum(1)
        R["designs"].append(dict(S=S, m=m, **coverage(f, m, p), sd=float((k / N).std(ddof=1)),
                                 deff=float((k / N).var(ddof=1) / (p * (1 - p) / N)),
                                 deff_theory=float(1 + (m - 1) * icc)))
    R["independent_none"] = float((1 - p) ** N)

    # 3. One evaluation, 5 days x 10 trials: the first the generator produces
    f = evaluate(w, np.random.default_rng(seeds[2]), 5, 10, 1)[0]
    R["example"] = dict(fails=f.tolist(), k=int(f.sum()), n_eff=float(iv.effective_trials(f, 10)),
                        wilson=[float(x) for x in iv.wilson(f.sum(), 50)],
                        session=[float(x) for x in iv.session_wilson(f, 10)])

    # A clean record against a single failure, 30 days x 10 trials
    R["clean_or_one"] = {k: [float(x) for x in iv.session_wilson(f, 10)] for k, f in
                         (("clean", [0] * 30), ("one", [1] + [0] * 29))}

    # 4. Opening picture: first day with no crash and first with five or more, 10 trials each
    rng = np.random.default_rng(seeds[3])
    m = cart.draw_mu(rng, 200)[:, None]
    v, e = cart.draw_trials(rng, (200, 10))
    d = cart.final_distance(w, m, v, e)
    c = (d < 0).sum(1)
    good, bad = int(np.argmax(c == 0)), int(np.argmax(c >= 5))
    R["opener"] = dict(good=dict(mu=float(m[good, 0]), d=d[good].tolist()), bad=dict(mu=float(m[bad, 0]), d=d[bad].tolist()))

    # 5. Answers to the exercises
    f = evaluate(w, np.random.default_rng(seeds[4]), 5, 10, REPEATS, sd=.10)
    _, _, p10, icc10 = true_rate(w, sd=.10)
    R["answers"] = dict(ex1=[float(x) for x in iv.wilson(2, 20)],
        ex2=int(np.ceil(np.log(.05) / np.log(.99))),
        ex3=dict(base=48 / (1 + 5 * .3), sessions=60 / (1 + 5 * .3), trials=80 / (1 + 9 * .3), ceiling=8 / .3),
        ex4=dict(p=float(p10), icc=float(icc10), **coverage(f, 10, p10)))

    # 6. Does the interval that counts days keep its promise for other robots? Daily rates from a beta
    #    distribution with mean p and same-day correlation r, 10,000 evaluations per cell
    rng = np.random.default_rng(seeds[6])
    R["elsewhere"] = dict(p=[.01, .02, .05, .1, .2, .3, .5], r=[.05, .1, .3, .6, .9], designs={})
    for S, m in DESIGNS[2:5]:
        cov = []
        for r in R["elsewhere"]["r"]:
            row = []
            for q in R["elsewhere"]["p"]:
                day = rng.beta(q * (1 - r) / r, (1 - q) * (1 - r) / r, (REPEATS, S))
                lo, hi = iv.session_wilson(rng.binomial(m, day), m)
                row.append(float(((lo <= q) & (q <= hi)).mean()))
            cov.append(row)
        R["elsewhere"]["designs"][str(S)] = cov

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(R, indent=1))

    # Shared test cases for the browser version
    rng = np.random.default_rng(seeds[5])
    mu_, v_, e_ = cart.draw_mu(rng, 200), *cart.draw_trials(rng, 200)
    cases = dict(policy=w.tolist(), rollouts=[dict(mu=a, v0=b, eps=c, d=x) for a, b, c, x in
                 zip(mu_.tolist(), v_.tolist(), e_.tolist(), cart.final_distance(w, mu_, v_, e_).tolist())],
        wilson=[dict(k=k, n=n, ci=[float(x) for x in iv.wilson(k, n)]) for n in (1, 5, 10, 37, 50, 500) for k in {0, 1, n // 3, n}],
        clopper=[dict(k=k, n=n, ci=[float(x) for x in iv.clopper_pearson(k, n)]) for n in (1, 5, 10, 37, 50, 500) for k in {0, 1, n // 3, n}],
        session=[dict(f=f, m=10, n_eff=float(iv.effective_trials(f, 10)), ci=[float(x) for x in iv.session_wilson(f, 10)])
                 for f in ([0, 0], [3, 0], [0, 5, 1, 0, 0], [1] * 10, [10, 0, 0, 2, 1, 0, 0, 4], [0] * 24 + [9])])
    (OUT / "web_cases.json").write_text(json.dumps(cases))
    write_numbers(R)
    src = {str(f.relative_to(LAB)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
           for f in (Path(__file__), LAB / "rwr/cart.py", LAB / "rwr/intervals.py")}
    (OUT / "record.json").write_text(json.dumps(dict(command="python ch02/run.py", seed=SEED, repeats=REPEATS,
        started_utc=start.isoformat(), seconds=round(time.time() - t0, 1), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(), source_sha256=src,
        results_sha256=hashlib.sha256((OUT / "results.json").read_bytes()).hexdigest()), indent=1))
    print("seconds", round(time.time() - t0, 1))


def write_numbers(R):
    pc = lambda x, d=0: f"{100 * x:.{d}f}\\%"
    iv_ = lambda c, d=0: f"{100 * c[0]:.{d}f}\\% to {100 * c[1]:.{d}f}\\%"
    D = {d["S"]: d for d in R["designs"]}
    E, C, A = R["example"], R["cart"], R["answers"]
    words = {1: "One", 2: "Two", 5: "Five", 10: "Ten", 25: "TwentyFive", 50: "Fifty"}
    n = dict(NineWald=iv_(R["nine_of_ten"]["wald"]), NineWilson=iv_(R["nine_of_ten"]["wilson"]),
        OnceLow=pc(stats.binom.pmf(1, 10, .03)), OnceHigh=pc(stats.binom.pmf(1, 10, .30)),
        NineExact=iv_(R["nine_of_ten"]["clopper"]),
        CartP=pc(C["p"], 1), CartICC=f"{C['icc']:.2f}", CartPLow=pc(C["p_low"]), CartPNom=pc(C["p_nom"]),
        MuGood=f"{R['opener']['good']['mu']:.2f}", MuBad=f"{R['opener']['bad']['mu']:.2f}",
        CrashBad=str(sum(x < 0 for x in R["opener"]["bad"]["d"])),
        IndepNone=pc(R["independent_none"], 1),
        ExFails=", ".join(map(str, E["fails"])), ExK=str(E["k"]), ExNeff=f"{E['n_eff']:.0f}",
        ExWilson=iv_(E["wilson"]), ExSession=iv_(E["session"]),
        WilsonTenMin=pc(min(R["exact"]["wilson_10"])), WaldTenMin=pc(min(R["exact"]["wald_10"])),
        WaldFiftyAtTen=pc(R["exact"]["wald_50"][19], 1), WilsonFiftyAtTen=pc(R["exact"]["wilson_50"][19], 1),
        NeffCeil=f"{5 / C['icc']:.0f}",
        AnsOne=iv_(A["ex1"]), AnsTwo=str(A["ex2"]), AnsThreeBase=f"{A['ex3']['base']:.0f}",
        AnsThreeSess=f"{A['ex3']['sessions']:.0f}", AnsThreeTrials=f"{A['ex3']['trials']:.0f}", AnsThreeCeil=f"{A['ex3']['ceiling']:.0f}",
        AnsFourP=pc(A["ex4"]["p"], 1), AnsFourICC=f"{A['ex4']['icc']:.2f}",
        AnsFourWil=pc(A["ex4"]["wilson"]["value"]), AnsFourSess=pc(A["ex4"]["session_wilson"]["value"]))
    low = {S: np.min(c) for S, c in R["elsewhere"]["designs"].items()}
    clean, one = R["clean_or_one"]["clean"], R["clean_or_one"]["one"]
    n |= dict(CleanUpper=pc(clean[1]), OneUpper=pc(one[1]))
    n |= dict(ElseMin=pc(min(low.values())), ElseCells=str(sum(np.size(c) for c in R["elsewhere"]["designs"].values())),
              ElseBelow=str(sum(int((np.array(c) < .95).sum()) for c in R["elsewhere"]["designs"].values())))
    for k, v in R["zero"].items():
        n["Zero" + {"10": "Ten", "20": "Twenty", "30": "Thirty", "50": "Fifty", "100": "Hundred", "300": "ThreeHundred", "1000": "Thousand"}[k]] = pc(v["exact"], 1)
    for k, v in R["same_rate"].items():
        n["Same" + {"10": "Ten", "20": "Twenty", "50": "Fifty", "100": "Hundred", "500": "FiveHundred", "1000": "Thousand"}[k]] = iv_(v, 1)
    for S, d in D.items():
        n[f"Cov{words[S]}Wil"] = pc(d["wilson"]["value"])
        n[f"None{words[S]}"] = pc(d["none_failed"]["value"], 0 if S < 25 else 1)
        n[f"Deff{words[S]}"] = f"{d['deff']:.1f}"
        n[f"DeffTh{words[S]}"] = f"{d['deff_theory']:.1f}"
        n[f"NeffD{words[S]}"] = f"{N / d['deff']:.0f}"
        if S > 1:
            n[f"Cov{words[S]}Ses"] = pc(d["session_wilson"]["value"])
            n[f"Cov{words[S]}T"] = pc(d["session_t"]["value"])
            n[f"Wid{words[S]}Ses"] = f"{100 * d['session_wilson']['width']:.0f}"
    TEX.write_text("% Written by lab/ch02/run.py. Do not edit.\n" + "".join(
        f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in n.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
