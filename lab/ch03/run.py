"""Chapter 3 experiments: python ch03/run.py. CPU only.

Policy B is chapter 2's cart. Policy A learned from someone who braked 5 cm earlier.
Policy C brakes at one fixed distance chosen so that its failure rate equals B's: a true
"no difference" between two policies that behave differently.
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy import optimize, stats
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr import cart, compare as cp, intervals as iv
from rwr.output import save, pct, rng as span

SEED, CH2_SEED = 20261223, 20261222
EARLIER = 0.05
NS = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000]
G = lambda s: np.random.default_rng(s)


def demos(rng, n, margin, shape=()):
    v = rng.uniform(cart.V_LO, cart.V_HI, (*shape, n))
    return v, v**2 / (2 * cart.MU_NOM * cart.G) + margin + rng.normal(0, cart.DEMO_SD, v.shape)


def fit_many(v, d, curve):
    """One least-squares fit per row. curve: w0+w1 v+w2 v^2. Otherwise w0+w2 v^2, the shape physics suggests."""
    X = np.stack([np.ones_like(v), v, v**2] if curve else [np.ones_like(v), v**2], -1)
    w = np.linalg.solve(np.swapaxes(X, -1, -2) @ X, np.swapaxes(X, -1, -2) @ d[..., None])[..., 0]
    return w if curve else np.stack([w[:, 0], np.zeros(len(w)), w[:, 1]], 1)


def crash(w, mu, v, rng):
    return cart.final_distance(w, mu, v, rng.normal(0, cart.EPS_SD, np.broadcast_shapes(np.shape(mu), np.shape(v)))) < 0


def pairs(wa, wb, rng, shape, per_day=1):
    """Crashes of A and B on the same day from the same start speed. shape = (repeats, days)."""
    mu = cart.draw_mu(rng, shape)[..., None]
    v = rng.uniform(cart.V_LO, cart.V_HI, (*shape, per_day))
    return crash(wa, mu, v, rng), crash(wb, mu, v, rng)


def share(x):
    lo, hi = iv.wilson(int(np.sum(x)), np.size(x))
    return dict(value=float(np.mean(x)), lo=float(lo), hi=float(hi))


def need(power, target=.8, lo=10, hi=2000):
    """Smallest n (to within 1) whose power reaches the target; power is increasing apart from small ripples."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(mid) >= target else (mid, hi)
    return hi


def main():
    t0 = time.time(); S = np.random.SeedSequence(SEED).spawn(13); R = {}
    wB = cart.fit_policy(*cart.demonstrations(G(np.random.SeedSequence(CH2_SEED).spawn(8)[0])))
    vA, dA = demos(G(S[0]), cart.N_DEMOS, 0.0)
    policy_a = lambda cm: cart.fit_policy(vA, dA + cart.DEMO_MARGIN + cm / 100)
    wA = policy_a(100 * EARLIER)
    gap = lambda c: cp.crash_grid(np.array([c, 0, 0])).mean() - cp.crash_grid(wB).mean()
    wC = np.array([optimize.brentq(gap, .5, 2, xtol=1e-6), 0, 0])
    AB, CB = cp.pair_table(wA, wB), cp.pair_table(wC, wB)
    R["policies"] = dict(A=wA, B=wB, C=wC)
    R["AB"], R["CB"] = AB, CB
    pa, pb, D = AB["pa"], AB["pb"], AB["pb"] - AB["pa"]

    # 1. Variance of the observed difference, per trial of each policy: three designs, formula and measured
    ind = pa * (1 - pa) + pb * (1 - pb)
    cov = lambda r: 2 * r * np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    form = dict(separate=ind, day=ind - cov(AB["corr_day"]), pair=ind - cov(AB["corr_pair"]))
    g = G(S[1]); n = 1_000_000
    mu, mu2 = cart.draw_mu(g, n), cart.draw_mu(g, n); v, v2 = (g.uniform(cart.V_LO, cart.V_HI, n) for _ in "ab")
    b = crash(wB, mu, v, g).astype(float)
    meas = {k: float((b - crash(wA, m, u, g)).var()) for k, m, u in (("separate", mu2, v2), ("day", mu, v2), ("pair", mu, v))}
    R["variance"] = {k: dict(formula=float(form[k]), measured=meas[k], saving=float(1 - form[k] / ind)) for k in form}

    # 2. The opening story: 20 trials each, A on one day and B on the next, or both on the same day
    g = G(S[2]); reps = 20_000
    mu = cart.draw_mu(g, (reps, 2)); v = g.uniform(cart.V_LO, cart.V_HI, (reps, 2, 20))
    ka = crash(wA, mu[:, :1], v[:, 0], g).sum(1); ks = crash(wB, mu[:, 1:], v[:, 1], g).sum(1); kp = crash(wB, mu[:, :1], v[:, 0], g).sum(1)
    R["story"] = {k: dict(wrong=share(x < ka), tie=share(x == ka), right=share(x > ka)) for k, x in (("separate", ks), ("paired", kp))}
    # Opening picture: the first 12 days the generator produces, one pair a day
    g = G(S[3]); mu = cart.draw_mu(g, (2, 12)); v = g.uniform(cart.V_LO, cart.V_HI, (2, 12)); e = g.normal(0, cart.EPS_SD, (3, 12))
    dist = lambda w, i, j: cart.final_distance(w, mu[i], v[i], e[j])
    R["opener"] = dict(A=dist(wA, 0, 0), B_same=dist(wB, 0, 1), B_other=dist(wB, 1, 2), mu=mu[0])

    # 3. Size and power, exact (each trial or pair on its own day)
    R["power"] = dict(n=NS, by_cm={})
    for cm in (2, 5, 8, 12):
        T = cp.pair_table(policy_a(cm), wB)
        R["power"]["by_cm"][cm] = dict(pa=T["pa"], pb=T["pb"], p10=T["p10"], p01=T["p01"],
            separate=[cp.fisher_power(n, T["pa"], T["pb"]) for n in NS], paired=[cp.sign_power(n, T["p10"], T["p01"]) for n in NS])
    R["size"] = dict(n=NS, separate=[sum(cp.fisher_power(n, pb, pb)) for n in NS],
                     paired=[sum(cp.sign_power(n, (CB["p10"] + CB["p01"]) / 2, (CB["p10"] + CB["p01"]) / 2)) for n in NS])
    R["need"] = dict(separate=need(lambda n: cp.fisher_power(n, pa, pb)[0]), paired=need(lambda n: cp.sign_power(n, AB["p10"], AB["p01"])[0]),
        separate_formula=float(7.849 * ind / D**2), paired_formula=float(7.849 * (AB["p10"] + AB["p01"] - D**2) / D**2))

    # How much does the plan depend on this particular policy A? Fifty others from the same method, each on 40 new demonstrations
    R["other_A"] = dict(pa=[], pairs=[], separate=[], saving=[])
    for w in fit_many(*demos(G(S[12]), cart.N_DEMOS, cart.DEMO_MARGIN + EARLIER, (50,)), True):
        T = cp.pair_table(w, wB); d = T["pb"] - T["pa"]; a = 7.849 * (T["pa"] * (1 - T["pa"]) + T["pb"] * (1 - T["pb"])) / d**2; b = 7.849 * (T["p10"] + T["p01"] - d**2) / d**2
        for k, x in zip(("pa", "pairs", "separate", "saving"), (T["pa"], b, a, 1 - b / a)): R["other_A"][k].append(float(x))

    R["z_test"] = dict(power50=cp.z_power(50, pa, pb), size50=cp.z_power(50, pb, pb))

    # 4. Several pairs a day: 10 days x 10 pairs. True no-difference (C, B) and true difference (A, B)
    R["shared"] = {}
    for key, w, s in (("null", wC, S[4]), ("real", wA, S[5])):
        out = {}
        for (days, m), s2 in zip(((10, 10), (20, 10), (40, 10)), s.spawn(3)):
            x, y = pairs(w, wB, G(s2), (10_000, days), m)
            z = (y.astype(int) - x).sum(-1) / m
            n10, n01 = (x & ~y).sum((1, 2)), (y & ~x).sum((1, 2))
            sd = z.std(1, ddof=1); t = np.where(sd > 0, z.mean(1) / np.maximum(sd, 1e-12) * np.sqrt(days), 0)
            out[days] = dict(sign=share(cp.sign_p(n10, n01) <= .05), t=share(np.abs(t) > stats.t.ppf(.975, days - 1)),
                bet=share((cp.day_log_wealth(z) >= np.log(20)).any(1)),
                penalty=float(z.mean(1).var() / ((z.mean()**2 * -1 + (n10 + n01).mean() / (days * m)) / (days * m))))
        R["shared"][key] = out

    # 5. Peeking after every pair, exact, under a true no-difference (C against B) and for A against B
    q0, q1 = CB["p10"] + CB["p01"], AB["p10"] + AB["p01"]; grid = np.unique(np.r_[1, np.arange(10, 1001, 10)])
    J = 200
    naive = lambda a, b: cp.sign_p(a, b) <= .05
    bet = lambda a, b: cp.bet_log_wealth(a, b) >= np.log(20)
    pk = dict(n=grid)
    for nm, rule in (("naive", naive), ("bet", bet)):
        A0, B0 = cp.ever_reject(rule, .5, J); pk[nm] = cp.over_pairs(A0 + B0, grid, q0)
        A1, B1 = cp.ever_reject(rule, AB["p01"] / q1, J); pk[nm + "_power"] = cp.over_pairs(A1, grid, q1); pk[nm + "_wrong"] = cp.over_pairs(B1, grid, q1)
        far = cp.ever_reject(rule, .5, 1000); pk[nm + "_1000"] = float(far[0][-1] + far[1][-1])
    pk["once"] = [sum(cp.sign_power(int(k), q0 / 2, q0 / 2)) for k in grid]
    x, y = pairs(wC, wB, G(S[6]), (20_000, 200)); x, y = x[..., 0], y[..., 0]
    a, b = np.cumsum(x & ~y, 1), np.cumsum(y & ~x, 1)
    pk["sim200"] = dict(naive=share(naive(a, b).any(1)), bet=share(bet(a, b).any(1)),
                        every10=share(naive(a, b)[:, 9::10].any(1)), once=share(naive(a, b)[:, -1]))
    R["peek"] = pk
    pk["null_log"] = cp.bet_log_wealth(*(np.cumsum(k, 1) for k in ((lambda u, w: (u & ~w, w & ~u))(*(q[..., 0] for q in pairs(wC, wB, G(S[6]), (4, 400)))))))
    # How long the betting test takes when A really is better, against a test of fixed size
    x, y = pairs(wA, wB, G(S[7]), (10_000, 1500)); x, y = x[..., 0], y[..., 0]
    hit = bet(np.cumsum(x & ~y, 1), np.cumsum(y & ~x, 1)); stop = np.where(hit.any(1), hit.argmax(1) + 1, 1500)
    R["wealth"] = dict(real=[[int(k) for k in np.cumsum(y[i, :400].astype(int) - x[i, :400])] for i in range(4)],
        real_log=cp.bet_log_wealth(np.cumsum(x[:4, :400] & ~y[:4, :400], 1), np.cumsum(y[:4, :400] & ~x[:4, :400], 1)))
    R["stop"] = dict(quantiles=np.quantile(stop, [.1, .25, .5, .75, .8, .9]), mean=float(stop.mean()), before_fixed=share(stop <= R["need"]["paired"]))

    # 6. Training again: new demonstrations every time. Two methods, three sizes of demonstration set
    R["training"] = {}; pool = {}
    q = dict(n_mu=61, n_side=32)
    mu = stats.truncnorm.ppf((np.arange(61) + .5) / 61, (cart.MU_LO - .5) / cart.MU_SD, (cart.MU_HI - .5) / cart.MU_SD, .5, cart.MU_SD)[:, None, None]
    u = (np.arange(32) + .5) / 32; vv = (cart.V_LO + u * (cart.V_HI - cart.V_LO))[:, None]; ee = stats.norm.ppf(u) * cart.EPS_SD
    truth = lambda W: np.array([(cart.final_distance(w, mu, vv, ee) < 0).mean() for w in W])
    for nd, s in zip((10, 20, 40), S[8].spawn(3)):
        g = G(s); T = {}
        for nm, curve, early in (("curve", True, 0), ("physics", False, 0), ("early", True, EARLIER)):
            T[nm] = truth(fit_many(*demos(g, nd, cart.DEMO_MARGIN + early, (1000,)), curve)); pool[nd, nm] = T[nm]
        R["training"][nd] = {nm: dict(mean=float(x.mean()), se=float(x.std(ddof=1) / len(x)**.5), sd=float(x.std(ddof=1)), q05=float(np.quantile(x, .05)), q95=float(np.quantile(x, .95))) for nm, x in T.items()}
        for other in ("physics", "early"):
            m = (T["curve"][:, None] < T[other][None]).mean()   # every pairing of one training run each
            R["training"][nd]["curve_beats_" + other] = float(m)
    # One training run each, tested for ever; and Welch's t test on several runs each
    g = G(S[9]); W = {}
    for runs in (3, 5, 10, 20):
        for nm, o in (("null", "curve"), ("physics", "physics"), ("early", "early")):
            x, y = g.choice(pool[10, "curve"], (20_000, runs)), g.choice(pool[10, o], (20_000, runs))
            W.setdefault(nm, {})[runs] = share(stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue <= .05)
    R["welch"] = W
    R["training_dots"] = {nm: pool[10, nm][:40] for nm in ("curve", "physics", "early")}

    # 7. Many equal policies at once
    g = G(S[10]); R["many"] = {}; P = cp.fisher_p(100, 40)
    for K in (1, 5, 10, 20):
        base = np.minimum(g.binomial(100, pb, (50_000, 1)), 40); k = np.minimum(g.binomial(100, pb, (50_000, K)), 40)
        p = P[k, base]
        R["many"][K] = dict(best=float(k.min(1).mean() / 100), any_better=share(((p <= .05) & (k < base)).any(1)), any_diff=share((p <= .05).any(1)), bonferroni=share((p <= .05 / K).any(1)))

    # 8. Exercises
    R["answers"] = dict(ex1=dict(p=float(cp.sign_p(2, 9)), p_more=float(cp.sign_p(2, 10))),
        ex2=dict(separate=7.849 * (.10 * .90 + .05 * .95) / .05**2, paired=7.849 * (.03 + .08 - .05**2) / .05**2),
        ex3=dict(wealth=[float(np.exp(cp.bet_log_wealth(a, b))) for a, b in ((0, 5), (0, 6), (0, 7), (0, 8), (1, 9), (2, 9), (1, 10))], first=next(b for b in range(1, 50) if cp.bet_log_wealth(0, b) >= np.log(20))))
    g = G(S[11]); x, y = pairs(wC, wB, g, (10_000, 500)); x, y = x[..., 0], y[..., 0]
    a, b = np.cumsum(x & ~y, 1), np.cumsum(y & ~x, 1); r = naive(a, b)
    R["answers"]["ex4"] = {str(k): share(r[:, k - 1::k].any(1)) for k in (1, 10, 50, 100, 250, 500)}

    # Web data: power table, 100 no-difference comparisons watched for 400 pairs, retraining results
    x, y = pairs(wC, wB, G(S[6]), (100, 400)); x, y = x[..., 0], y[..., 0]
    a, b = np.cumsum(x & ~y, 1), np.cumsum(y & ~x, 1); step = np.arange(10, 401, 10)
    first = lambda h: np.where(h.any(1), h.argmax(1) + 1, 0)       # 0 = never
    web = dict(pa=pa, pb=pb, power=R["power"], step=step, peek=first(naive(a, b)), bet=first(bet(a, b)),
        once=["".join("01"[int(k)] for k in row) for row in naive(a, b)[:, step - 1]], n10=a[:, step - 1], n01=b[:, step - 1],
        expected={k: cp.over_pairs(np.add(*cp.ever_reject(r, .5, J)), step, q0) for k, r in (("peek", naive), ("bet", bet))},
        runs={k: np.round(pool[10, k][:200], 5) for k in ("curve", "physics", "early")}, means={k: R["training"][10][k]["mean"] for k in ("curve", "physics", "early")},
        flip={k: R["training"][10]["curve_beats_" + k] for k in ("physics", "early")})
    save("ch03", R, numbers(R), web, seed=SEED, seconds=time.time() - t0, sources=["ch03/run.py", "rwr/cart.py", "rwr/compare.py", "rwr/intervals.py", "rwr/output.py"])
    print("seconds", round(time.time() - t0, 1))


def numbers(R):
    AB, CB, V, P, K = R["AB"], R["CB"], R["variance"], R["power"], R["peek"]
    A5, T, W, M, X = P["by_cm"][5], R["training"], R["welch"], R["many"], R["answers"]
    val = lambda d, k=0: pct(d["value"], k)
    at = lambda key, n: P["n"].index(n) if key else 0
    pk = lambda name, n: pct(K[name][list(K["n"]).index(n)], 0)
    pw = lambda d, n: pct(A5[d][at(1, n)][0], 0)
    num = dict(PA=pct(AB["pa"], 1), PB=pct(AB["pb"], 1), Delta=f"{100 * (AB['pb'] - AB['pa']):.1f}", PC=pct(CB["pa"], 1), PBnull=pct(CB["pb"], 1),
        CDist=f"{R['policies']['C'][0]:.2f}",
        OnlyA=pct(AB["p10"], 1), OnlyB=pct(AB["p01"], 1), Both=pct(AB["both"], 1), Neither=pct(1 - AB["both"] - AB["p10"] - AB["p01"], 1),
        Disc=pct(AB["p10"] + AB["p01"], 1), DiscNull=pct(CB["p10"] + CB["p01"], 1),
        CorrDay=f"{AB['corr_day']:.2f}", CorrPair=f"{AB['corr_pair']:.2f}",
        WrongSep=val(R["story"]["separate"]["wrong"]), TieSep=val(R["story"]["separate"]["tie"]), RightSep=val(R["story"]["separate"]["right"]),
        WrongPair=val(R["story"]["paired"]["wrong"]), TiePair=val(R["story"]["paired"]["tie"]), RightPair=val(R["story"]["paired"]["right"]),
        PowSepFifty=pw("separate", 50), PowPairFifty=pw("paired", 50), PowSepHundred=pw("separate", 100), PowPairHundred=pw("paired", 100),
        PowSepTwoHundred=pw("separate", 200), PowPairTwoHundred=pw("paired", 200),
        ZPower=pct(R["z_test"]["power50"]), ZSize=pct(R["z_test"]["size50"], 1), SizeMaxSep=pct(max(R["size"]["separate"]), 1), SizeMaxPair=pct(max(R["size"]["paired"]), 1),
        SizeSepFifty=pct(R["size"]["separate"][3], 1), SizePairFifty=pct(R["size"]["paired"][3], 1),
        NeedSep=str(R["need"]["separate"]), NeedPair=str(R["need"]["paired"]), NeedSepF=f"{R['need']['separate_formula']:.0f}", NeedPairF=f"{R['need']['paired_formula']:.0f}",
        NeedSave=pct(1 - R["need"]["paired"] / R["need"]["separate"]),
        PeekHundred=pk("naive", 100), PeekTwoHundred=pk("naive", 200), PeekFourHundred=pk("naive", 400), PeekThousand=pk("naive", 1000),
        OnceFourHundred=pk("once", 400), PeekDisc=pct(K["naive_1000"]), BetThousand=pct(K["bet"][-1], 1), BetFourHundred=pct(K["bet"][list(K["n"]).index(400)], 1), BetDisc=pct(K["bet_1000"], 1),
        PeekSim=val(K["sim200"]["naive"], 1), PeekTen=val(K["sim200"]["every10"], 1), BetSim=val(K["sim200"]["bet"], 1),
        StopMedian=f"{R['stop']['quantiles'][2]:.0f}", StopEighty=f"{R['stop']['quantiles'][4]:.0f}", StopTen=f"{R['stop']['quantiles'][0]:.0f}", StopNinety=f"{R['stop']['quantiles'][5]:.0f}", StopBefore=val(R["stop"]["before_fixed"]),
        AnsOne=f"{X['ex1']['p']:.3f}", AnsOneMore=f"{X['ex1']['p_more']:.3f}")
    q = {k: np.quantile(x, [.05, .95]) for k, x in R["other_A"].items()}
    num.update(OtherN=str(len(R["other_A"]["pa"])), OtherPairLo=f"{q['pairs'][0]:.0f}", OtherPairHi=f"{q['pairs'][1]:.0f}", OtherSaveLo=pct(q["saving"][0]), OtherSaveHi=pct(q["saving"][1]))
    for k, nm in (("separate", "Sep"), ("day", "Day"), ("pair", "Pair")):
        num.update({f"Var{nm}": f"{V[k]['formula']:.4f}", f"VarM{nm}": f"{V[k]['measured']:.4f}", f"Save{nm}": pct(V[k]["saving"])})
    for d, nm in ((10, "Ten"), (20, "Twenty"), (40, "Forty")):
        for k, q in (("null", "Null"), ("real", "Real")):
            for m, l in (("sign", "Sign"), ("t", "T")): num[f"Sh{q}{l}{nm}"] = val(R["shared"][k][d][m], 1 if k == "null" else 0)
        num.update({f"Tr{nm}Curve": pct(T[d]["curve"]["mean"], 1), f"Tr{nm}Phys": pct(T[d]["physics"]["mean"], 1), f"Tr{nm}Early": pct(T[d]["early"]["mean"], 1),
            f"Sd{nm}Curve": f"{100 * T[d]['curve']['sd']:.1f}", f"Sd{nm}Phys": f"{100 * T[d]['physics']['sd']:.1f}", f"Sd{nm}Early": f"{100 * T[d]['early']['sd']:.1f}",
            f"Flip{nm}Phys": pct(T[d]["curve_beats_physics"]), f"Flip{nm}Early": pct(T[d]["curve_beats_early"], 1)})
    num.update(CurveLo=pct(T[10]["curve"]["q05"]), CurveHi=pct(T[10]["curve"]["q95"]), PenaltyNull=f"{R['shared']['null'][10]['penalty']:.1f}", DiffTen=f"{100 * (T[10]['curve']['mean'] - T[10]['physics']['mean']):.1f}")
    for r, nm in ((3, "Three"), (5, "Five"), (10, "Ten"), (20, "Twenty")):
        num.update({f"WNull{nm}": val(W["null"][r], 1), f"WPhys{nm}": val(W["physics"][r]), f"WEarly{nm}": val(W["early"][r])})
    for k, nm in ((1, "One"), (5, "Five"), (10, "Ten"), (20, "Twenty")):
        num.update({f"Best{nm}": pct(M[k]["best"], 1), f"Any{nm}": val(M[k]["any_diff"]), f"Bonf{nm}": val(M[k]["bonferroni"], 1)})
    return num


if __name__ == "__main__":
    main()
