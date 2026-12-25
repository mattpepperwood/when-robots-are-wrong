"""Chapter 4 experiments: python ch04/run.py. CPU only.

SIM is the cart of chapters 2 and 3 in the role of a team's simulator. REAL is a second simulator with
less grip, a short braking delay and a noisier sensor. It stands in for reality; no robot was tested.
"""
import json, sys, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from scipy import optimize, stats
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr import cart, intervals as iv, worlds as W
from rwr.predpower import combine
from rwr.output import save, pct

SEED = 20261225
SIM, REAL = W.SIM, W.REAL
OUT = W.World(grip=.40, noise=.10, delay=.08)                     # outside the randomised ranges
RANGES = dict(grip=(.44, .56), noise=(.02, .08), delay=(0., .06))
N_SIM, NS, REPS = 10_000, (20, 50, 100, 200), 10_000
rnd = lambda s: np.random.default_rng(s)


def share(x):
    lo, hi = iv.wilson(int(np.sum(x)), np.size(x))
    return dict(value=float(np.mean(x)), lo=float(lo), hi=float(hi))


def trials(rng, shape, w):
    """Grip (one fresh day per trial), start speed, standard reading error."""
    return W.draw_grip(rng, shape, w), rng.uniform(cart.V_LO, cart.V_HI, shape), rng.normal(size=shape)


def corr(R, S):
    R, S = np.broadcast_arrays(R, S)
    return float(((R * S).mean() - R.mean() * S.mean()) / np.sqrt(R.var() * S.var()))


class Look:
    """Simulated crash probability given start speed and reading error, averaged over the simulator's own days."""
    def __init__(self, policy, w):
        self.v = np.linspace(cart.V_LO, cart.V_HI, 121); self.e = np.linspace(-4, 4, 161)
        mu = W.grid(w, n_mu=81)[0]
        self.t = W.crash(policy, mu, self.v[None, :, None], self.e[None, None], w).mean(0)
    def __call__(self, v, e):                                     # bilinear look-up
        i = (v - self.v[0]) / (self.v[1] - self.v[0]); j = (np.clip(e, -4, 4) + 4) / (self.e[1] - self.e[0])
        a, b = np.minimum(i.astype(int), 119), np.minimum(j.astype(int), 159); x, y = i - a, j - b; t = self.t
        return (1 - x) * ((1 - y) * t[a, b] + y * t[a, b + 1]) + x * ((1 - y) * t[a + 1, b] + y * t[a + 1, b + 1])


def main():
    t0 = time.time(); S = np.random.SeedSequence(SEED).spawn(12); R = {}
    P3 = json.loads((LAB / "results/ch03/results.json").read_text())["policies"]; A, B, C = (np.array(P3[k]) for k in "ABC")
    F = np.array([.80, 0, 0]); R["worlds"] = dict(sim=asdict(SIM), real=asdict(REAL), out=asdict(OUT)); R["policies"] = dict(A=A, B=B, C=C, F=F)

    # 1. More simulated trials: a narrow interval round the wrong number
    g = rnd(S[0]); n = 100_000; k = np.cumsum(W.crash(B, *trials(g, n, SIM), SIM)); y = W.crash(B, *trials(g, 50, REAL), REAL)
    R["opener"] = dict(n=[10, 100, 1000, 10_000, 100_000], k=[int(k[i - 1]) for i in (10, 100, 1000, 10_000, 100_000)], real_k=int(y.sum()), real_n=50)
    for d, ks, ns in (("ci", R["opener"]["k"], R["opener"]["n"]), ("real_ci", [int(y.sum())], [50])): R["opener"][d] = [[float(q) for q in iv.wilson(a, b)] for a, b in zip(ks, ns)]

    # 2. Rates in both worlds, and each mismatch on its own
    part = dict(sim=SIM, grip=replace(SIM, grip=REAL.grip), delay=replace(SIM, delay=REAL.delay), noise=replace(SIM, noise=REAL.noise), real=REAL)
    R["parts"] = {p: {k: W.rate(w, x) for k, x in part.items()} for p, w in (("A", A), ("B", B), ("C", C), ("F", F))}

    # 3. Thirteen policies: does the simulator put them in the right order?
    g = rnd(S[1]); v = g.uniform(cart.V_LO, cart.V_HI, cart.N_DEMOS); d = v**2 / (2 * cart.MU_NOM * cart.G) + g.normal(0, cart.DEMO_SD, cart.N_DEMOS)
    line = lambda cm: np.append(np.linalg.lstsq(np.stack([np.ones_like(v), v], 1), d + cm / 100, rcond=None)[0], 0.)
    pol = [("curve", "A", A), ("curve", "B", B)] + [("curve", f"curve {c}", cart.fit_policy(v, d + c / 100)) for c in (6, 9, 20)] + \
          [("line", f"line {c}", line(c)) for c in (6, 12, 17, 20)] + [("fixed", nm, w) for nm, w in (("F", F), ("C", C), ("fixed 0.95", np.array([.95, 0, 0])), ("fixed 1.05", np.array([1.05, 0, 0])))]
    s, r = (np.array([W.rate(w, x) for _, _, w in pol]) for x in (SIM, REAL)); i, j = np.triu_indices(len(pol), 1)
    kind = [q[0] for q in pol]; flip = (s[i] - s[j]) * (r[i] - r[j]) < 0; same = np.array([kind[a] == kind[b] for a, b in zip(i, j)])
    R["ranking"] = dict(kind=kind, name=[q[1] for q in pol], sim=s, real=r, pearson=float(np.corrcoef(s, r)[0, 1]), spearman=float(stats.spearmanr(s, r)[0]),
        pairs=len(i), flipped=int(flip.sum()), flipped_same=int((flip & same).sum()), pairs_same=int(same.sum()), best_sim=int(s.argmin()), best_real=int(r.argmin()))

    # 4. Where the order of B and F flips, one mismatch at a time
    axes = dict(grip=np.linspace(.42, .56, 29), delay=np.linspace(0, .06, 25), noise=np.linspace(0, .16, 33)); R["flip"] = {}
    for k, xs in axes.items():
        gap = lambda x: W.rate(B, replace(SIM, **{k: x})) - W.rate(F, replace(SIM, **{k: x})); y = [gap(x) for x in xs]
        cross = [float(optimize.brentq(gap, xs[q], xs[q + 1], xtol=1e-4)) for q in range(len(xs) - 1) if y[q] * y[q + 1] < 0]
        R["flip"][k] = dict(x=xs, B=[W.rate(B, replace(SIM, **{k: x})) for x in xs], F=[W.rate(F, replace(SIM, **{k: x})) for x in xs], cross=cross)

    # 5. What must be copied from the real trial into the simulator? Correlation of outcome and prediction
    p = R["parts"]["B"]["real"]; TR = W.table(B, REAL).astype(float); R["copy"] = {}
    for nm, ax in (("nothing", (0, 1, 2)), ("speed", (0, 2)), ("speed and reading", (0,)), ("speed, reading and grip", ())):
        o = {}
        for lab, w in (("sim", SIM), ("perfect", REAL)):
            T = W.table(B, w).astype(float); q = 0. if len(ax) == 3 else corr(TR, T.mean(ax, keepdims=True) if ax else T)
            o[lab] = dict(corr=q, saving=q * q)
        R["copy"][nm] = o

    # 6. Combining n real trials with 10,000 simulated ones: coverage and width of 95% intervals
    looks = dict(sim=Look(B, SIM), perfect=Look(B, REAL)); R["combine"] = {}; g = rnd(S[2])
    big = {}
    for nm, L in looks.items():
        _, vv, ee = trials(g, (400, N_SIM), REAL); q = L(vv, ee); big[nm] = (q.mean(1), q.var(1, ddof=1))
    pool_k = rnd(S[3]).binomial(N_SIM, R["parts"]["B"]["sim"], REPS)
    for n in NS:
        mu, v, e = trials(g, (REPS, n), REAL); y = W.crash(B, mu, v, e, REAL).astype(float); pick = g.integers(0, 400, REPS); o = {}
        _, v2, e2 = trials(g, (REPS, n), REAL)
        lo, hi = iv.wilson(y.sum(1), n); o["wilson"] = share((lo <= p) & (p <= hi)) | dict(width=float((hi - lo).mean()))
        lo, hi = iv.wilson(y.sum(1) + pool_k, n + N_SIM); o["pooled"] = share((lo <= p) & (p <= hi)) | dict(width=float((hi - lo).mean()))
        for nm, L, a, b, wt in (("real_only", "sim", v, e, 0.), ("ppi", "sim", v, e, 1.), ("tuned", "sim", v, e, None), ("perfect", "perfect", v, e, None), ("useless_ppi", "sim", v2, e2, 1.), ("useless_tuned", "sim", v2, e2, None)):
            many = tuple(x[pick] for x in big[L]); est, h, w = combine(y, looks[L](a, b), many, N_SIM, np.full(REPS, wt) if wt is not None else None)
            o[nm] = share(np.abs(est - p) <= h) | dict(width=float(2 * h.mean()), rmse=float(np.sqrt(((est - p)**2).mean())), bias=float((est - p).mean()), weight=float(np.mean(w)))
        R["combine"][n] = o
    # One worked example, the first the generator produces
    g = rnd(S[4]); mu, v, e = trials(g, 50, REAL); y = W.crash(B, mu, v, e, REAL).astype(float); f = looks["sim"](v, e); _, vv, ee = trials(g, N_SIM, REAL); fm = looks["sim"](vv, ee)
    est, h, w = combine(y, f, fm); e0, h0, _ = combine(y, f, fm, weight=0.)
    R["example"] = dict(k=int(y.sum()), f_mean=float(f.mean()), many_mean=float(fm.mean()), weight=float(w), est=float(est), half=float(h), real=float(e0), real_half=float(h0))
    # Real trials that share days: 20 days of 5. Trial by trial, and with daily averages
    mu = W.draw_grip(g, (REPS, 20), REAL)[..., None]; v, e = g.uniform(cart.V_LO, cart.V_HI, (REPS, 20, 5)), g.normal(size=(REPS, 20, 5))
    y, f = W.crash(B, mu, v, e, REAL).astype(float), looks["sim"](v, e); pick = g.integers(0, 400, REPS); m, s2 = (x[pick] for x in big["sim"]); R["by_day"] = {}
    for nm, (est, h, _) in (("trial", combine(y.reshape(REPS, -1), f.reshape(REPS, -1), (m, s2), N_SIM)), ("day", combine(y.mean(2), f.mean(2), (m, s2 / 5), N_SIM / 5))):
        R["by_day"][nm] = share(np.abs(est - p) <= h) | dict(width=float(2 * h.mean()))

    # 7. Domain randomisation: 300 worlds drawn from the ranges
    g = rnd(S[5]); worlds = [W.World(**{k: float(g.uniform(*RANGES[k])) for k in RANGES}) for _ in range(300)]; q = dict(n=20_000)
    many = {k: np.array([W.rate(w, x, **q) for x in worlds]) for k, w in (("A", A), ("B", B), ("F", F))}
    R["random"] = dict(ranges=RANGES, B=many["B"], F=many["F"], q05=float(np.quantile(many["B"], .05)), q95=float(np.quantile(many["B"], .95)),
        mean={k: float(x.mean()) for k, x in many.items()}, B_beats_F=share(many["B"] < many["F"]), A_beats_B=share(many["A"] < many["B"]))
    R["tune"] = {}
    early = lambda c: B + np.array([c / 100, 0, 0])
    for nm, f in (("nominal", lambda c: W.rate(early(c), SIM)), ("random", lambda c: np.mean([W.rate(early(c), x, **q) for x in worlds]))):
        c = optimize.brentq(lambda c: f(c) - .05, -5, 60, xtol=1e-2); R["tune"][nm] = dict(cm=float(c), **{k: W.rate(early(c), x) for k, x in (("sim", SIM), ("real", REAL), ("out", OUT))})

    # 8. Exercises
    X = dict(ex1=dict(k=8, n=50, sim_paired=.10, sim_many=.06), ex2=dict(var=.16, corr=[0, .3, .6, .9], saving=[c * c for c in (0, .3, .6, .9)]))
    X["ex1"] |= dict(ppi=8 / 50 + (.06 - .10), half=8 / 50 + .5 * (.06 - .10))
    o = {}
    for nm, w in (("grip", part["grip"]), ("delay", part["delay"]), ("noise", part["noise"])):
        T = W.table(B, w).astype(float); q = corr(TR, T.mean(0, keepdims=True)); o[nm] = dict(rate=float(T.mean()), corr=q)
    T = W.table(B, SIM).astype(float); o["none"] = dict(rate=float(T.mean()), corr=corr(TR, T.mean(0, keepdims=True))); o["real"] = dict(rate=p)
    X["ex4"] = o; R["answers"] = X

    # Web data: rates on a grid of mismatches; interval widths; tuned policies
    ax = dict(grip=[.42, .44, .46, .48, .50, .52], delay=[0, .01, .02, .03, .04, .05], noise=[.01, .03, .05, .07, .09, .11])
    grid = {k: [[[round(W.rate(w, W.World(grip=a, delay=b, noise=c), n=50_000), 4) for c in ax["noise"]] for b in ax["delay"]] for a in ax["grip"]] for k, w in (("A", A), ("B", B), ("F", F))}
    web = dict(axes=ax, grid=grid, p=p, combine={n: {k: {a: d[a] for a in ("value", "width")} for k, d in o.items()} for n, o in R["combine"].items()}, copy=R["copy"], tune=R["tune"], opener=R["opener"])
    save("ch04", R, numbers(R), web, seed=SEED, seconds=time.time() - t0, sources=["ch04/run.py", "rwr/cart.py", "rwr/worlds.py", "rwr/predpower.py", "rwr/intervals.py", "rwr/output.py"])
    print("seconds", round(time.time() - t0, 1))


def numbers(R):
    O, Q, K, C, E, X, T, D = (R[k] for k in ("opener", "parts", "ranking", "combine", "example", "random", "tune", "by_day"))
    span = lambda c, d=0: f"{pct(c[0], d)} to {pct(c[1], d)}"
    ratio = np.array(K["real"]) / np.array(K["sim"])
    num = dict(OpSimK=f"{O['k'][-1]}", OpSimCI=span(O["ci"][-1], 1), OpSimP=pct(O["k"][-1] / O["n"][-1], 1), OpRealK=str(O["real_k"]), OpRealCI=span(O["real_ci"][0]),
        Pairs=str(K["pairs"]), Flipped=str(K["flipped"]), FlippedSame=str(K["flipped_same"] or "none"), PairsSame=str(K["pairs_same"]), Policies=str(len(K["sim"])), Spearman=f"{K['spearman']:.2f}",
        RatioLo=f"{ratio.min():.1f}", RatioHi=f"{ratio.max():.0f}", BestSim=pct(K["sim"][K["best_sim"]], 1), BestReal=pct(K["real"][K["best_real"]], 1),
        CrossGrip=f"{R['flip']['grip']['cross'][0]:.2f}", CrossDelay=f"{1000 * R['flip']['delay']['cross'][0]:.0f}", CrossNoise=pct(R["flip"]["noise"]["cross"][0]),
        ExK=str(E["k"]), ExF=pct(E["f_mean"], 1), ExMany=pct(E["many_mean"], 1), ExW=f"{E['weight']:.1f}", ExEst=pct(E["est"]), ExCI=span([E["est"] - E["half"], E["est"] + E["half"]]), ExReal=pct(E["real"]), ExRealCI=span([E["real"] - E["real_half"], E["real"] + E["real_half"]]),
        DayTrial=pct(D["trial"]["value"]), DayDay=pct(D["day"]["value"]), RandLo=pct(X["q05"]), RandHi=pct(X["q95"]), RandB=pct(X["B_beats_F"]["value"]), RandA=pct(X["A_beats_B"]["value"]), RandMean=pct(X["mean"]["B"]),
        CmNom=f"{T['nominal']['cm']:.0f}", CmRand=f"{T['random']['cm']:.0f}")
    for p in "ABCF":
        for k, nm in (("sim", "Sim"), ("grip", "Grip"), ("delay", "Delay"), ("noise", "Noise"), ("real", "Real")): num[f"P{p}{nm}"] = pct(Q[p][k], 1)
    for k, nm in (("nothing", "None"), ("speed", "Speed"), ("speed and reading", "Read"), ("speed, reading and grip", "Grip")):
        for q, l in (("sim", "Sim"), ("perfect", "Perf")): num.update({f"Cor{nm}{l}": f"{R['copy'][k][q]['corr']:.2f}", f"Sav{nm}{l}": pct(R["copy"][k][q]["saving"])})
    for n, nm in ((20, "Twenty"), (50, "Fifty"), (100, "Hundred"), (200, "TwoHundred")):
        for k, l in (("wilson", "Wil"), ("pooled", "Pool"), ("ppi", "One"), ("tuned", "Tun"), ("perfect", "Perf"), ("useless_ppi", "BadOne"), ("useless_tuned", "BadTun")):
            num.update({f"Cov{l}{nm}": pct(C[n][k]["value"], 1), f"Wid{l}{nm}": f"{100 * C[n][k]['width']:.0f}"})
        num[f"W{nm}"] = f"{C[n]['tuned']['weight']:.1f}"
    for k, nm in (("nominal", "Nom"), ("random", "Rand")):
        for q, l in (("sim", "Sim"), ("real", "Real"), ("out", "Out")): num[f"T{nm}{l}"] = pct(T[k][q], 1)
    return num


if __name__ == "__main__":
    main()
