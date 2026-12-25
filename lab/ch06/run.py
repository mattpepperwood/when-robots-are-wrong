"""Chapter 6 experiments: python ch06/run.py. CPU only.

The cart predicts its stopping distance y = v^2 / (2 mu g) from a slightly wrong speed reading, and
states a bound U: "with probability 1 - alpha I stop within U". Coverage of a given bound is computed
by quadrature over speed, sensor error and floor grip, so it carries no simulation noise.
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy import special, stats
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr import cart, conformal as cf, intervals as iv
from rwr.output import save, pct

SEED = 20261224
N_TRAIN, N_CAL, REPS = 30, 100, 2000
LEVELS = [.5, .6, .7, .8, .9, .95]
ALPHA = .1
GRIPS = [.40, .42, .44, .46, .48, .50, .52, .54]
G9 = 2 * cart.G
V = cart.V_LO + (np.arange(60) + .5) / 60 * (cart.V_HI - cart.V_LO)
EPS = stats.norm.ppf((np.arange(24) + .5) / 24) * cart.EPS_SD
VR = V[:, None] * (1 + EPS)                                        # readings on the grid (speed, error)
GROUPS = [1.5, 2.0, 2.5, 3.0]                                      # true-speed groups for reporting
CUTS = [2.0, 2.5]                                                  # reading groups for group-wise calibration
rnd = lambda s: np.random.default_rng(s)


def floors(rng, shape, centre=cart.MU_NOM, sd=cart.MU_SD):
    """Grip per day. A shifted floor moves the whole distribution, limits included."""
    return cart.draw_mu(rng, shape, sd) + centre - cart.MU_NOM


def stops(rng, shape, centre=cart.MU_NOM, sd=cart.MU_SD):
    """shape = (..., days, stops per day): speed reading, stopping distance."""
    mu = floors(rng, shape[:-1], centre, sd)[..., None]
    v = rng.uniform(cart.V_LO, cart.V_HI, shape)
    return v * (1 + rng.normal(0, cart.EPS_SD, shape)), v**2 / (G9 * mu)


def basis(x, degree):
    z = (np.asarray(x) - 2.25) / .75
    return np.stack([z**k for k in range(degree + 1)], -1)


def fit(x, y, degree):
    """One least-squares fit per row; returns weights and the residual spread on the training stops."""
    X = basis(x, degree); w = (np.linalg.pinv(X) @ y[..., None])[..., 0]
    return w, (y - (X @ w[..., None])[..., 0]).std(-1)


def predict(w, x):
    return (basis(x, w.shape[-1] - 1) * w.reshape(w.shape[:-1] + (1,) * (np.ndim(x) - w.ndim + 1) + w.shape[-1:])).sum(-1)


def covered(U, centre=cart.MU_NOM, sd=cart.MU_SD):
    """Chance that the cart stops within U(reading), for each grid cell; U broadcasts to (..., 60, 24)."""
    need = V[:, None]**2 / (G9 * np.maximum(U, 1e-9)) - (centre - cart.MU_NOM)     # grip needed
    a, b = (special.ndtr((m - cart.MU_NOM) / sd) for m in (cart.MU_LO, cart.MU_HI))
    return np.clip((b - special.ndtr((need - cart.MU_NOM) / sd)) / (b - a), 0, 1)


def by_group(C):
    """Average coverage in each true-speed group: (..., 60, 24) -> (..., 3)."""
    return np.stack([C[..., (V >= a) & (V < b), :].mean((-1, -2)) for a, b in zip(GROUPS, GROUPS[1:])], -1)


def by_reading(C):
    """The same for groups of the speed reading, which is what the robot can see."""
    g = np.digitize(VR, CUTS)
    return np.stack([C[..., g == k].mean(-1) for k in range(3)], -1)


def summary(c):
    """Average over repeats, its standard error, and the spread between repeats."""
    c = np.asarray(c)
    return dict(mean=float(c.mean()), se=float(c.std(ddof=1) / len(c)**.5), q05=float(np.quantile(c, .05)), q95=float(np.quantile(c, .95)), below80=float((c < .8).mean()))


def margins(x, s, kind, alpha=ALPHA):
    """Calibrated room to add to the prediction, on the reading grid: (repeats, 60, 24). x, s: (repeats, n)."""
    if kind == "constant": return cf.threshold(s, alpha)[:, None, None] * np.ones_like(VR)
    if kind == "scaled": return cf.threshold(s / x**2, alpha)[:, None, None] * VR**2
    out = np.empty((len(s), *VR.shape)); gx, gv = np.digitize(x, CUTS), np.digitize(VR, CUTS)
    for g in range(3):                                             # group-wise: a separate threshold per reading group
        q = [cf.threshold(si[gi == g], alpha) for si, gi in zip(s, gx)]
        out = np.where(gv == g, np.array(q)[:, None, None], out)
    return out


def main():
    t0 = time.time(); S = np.random.SeedSequence(SEED).spawn(12); R = {}

    # 1. Reliability: a flexible curve that trusts its training errors, before and after calibration
    g = rnd(S[0]); x, y = (a[..., 0] for a in stops(g, (REPS, N_TRAIN, 1))); cx, cy = (a[..., 0] for a in stops(g, (REPS, N_CAL, 1)))
    R["reliability"] = dict(level=LEVELS)
    keep = {}
    for nm, deg in (("flexible", 7), ("simple", 2)):
        w, sd = fit(x, y, deg); P = predict(w, np.broadcast_to(VR, (REPS, *VR.shape))); s = cy - predict(w, cx); keep[nm] = (w, sd, s)
        raw = [covered(P + sd[:, None, None] * stats.norm.ppf(L)).mean((1, 2)) for L in LEVELS]
        con = [covered(P + cf.threshold(s, 1 - L)[:, None, None]).mean((1, 2)) for L in LEVELS]
        R["reliability"][nm] = dict(raw=[summary(c) for c in raw], conformal=[summary(c) for c in con],
            sd_train=float(sd.mean()), room_raw=float(np.median(sd * stats.norm.ppf(.9))), room=float(np.median(cf.threshold(s, .1))))
    # Opening picture and page replay: one new stop for each of the first 300 repeats, so 300 separately
    # trained and calibrated carts. Room left = bound minus distance needed; negative means it overran.
    k = 300; w, _, s = (a[:k] for a in keep["simple"]); nx, ny = (a[..., 0] for a in stops(rnd(S[1]), (k, 1, 1)))
    left = predict(w, nx)[:, 0] - ny[:, 0]; nx = nx[:, 0]
    R["opener"] = dict(x=nx, need=ny[:, 0], constant=[left + cf.threshold(s, 1 - L) for L in LEVELS],
        scaled=[left + cf.threshold(s / cx[:k]**2, 1 - L) * nx**2 for L in LEVELS])

    # 2. How much one calibration set can vary: law against simulation, simple curve
    g = rnd(S[2]); R["law"] = {}
    w, _ = fit(x, y, 2); P = predict(w, np.broadcast_to(VR, (REPS, *VR.shape)))
    for n in (9, 20, 50, 100, 500):
        a, b = (q[..., 0] for q in stops(g, (REPS, n, 1))); c = covered(P + cf.threshold(b - predict(w, a), ALPHA)[:, None, None]).mean((1, 2))
        L = cf.coverage_law(n, ALPHA)
        R["law"][n] = dict(sim=summary(c), exact=dict(mean=float(L.mean()), q05=float(L.ppf(.05)), q95=float(L.ppf(.95)), below80=float(L.cdf(.8))), hist=np.histogram(c, np.linspace(.6, 1, 41))[0])

    # 3. Coverage by speed, and 4. on other floors. Simple curve, three kinds of calibration
    cs = cy - predict(w, cx); R["speed"], R["floor"], R["room"] = {}, {}, {}
    U = {k: P + margins(cx, cs, k) for k in ("constant", "groups", "scaled")}
    for k, u in U.items():
        C = covered(u)
        R["speed"][k] = dict(all=summary(C.mean((1, 2))), groups=[summary(q) for q in by_group(C).T], reading=[summary(q) for q in by_reading(C).T], curve=C.mean((0, 2)))
        R["floor"][k] = [dict(grip=m, all=summary((D := covered(u, m)).mean((1, 2))), groups=by_group(D).mean(0)) for m in GRIPS]
        q = u - P; R["room"][k] = [float(np.median(q[:, (VR >= a) & (VR < b)].mean(-1))) for a, b in zip(GROUPS, GROUPS[1:])]
    R["speed_axis"] = V
    # New floor, new calibration: few stops on the slippery floor, one per day
    g = rnd(S[3]); R["recalibrate"] = {}
    for n in (9, 20, 50):
        a, b = (q[..., 0] for q in stops(g, (REPS, n, 1), .42)); R["recalibrate"][n] = summary(covered(P + margins(a, b - predict(w, a), "scaled"), .42).mean((1, 2)))

    # 5. A hundred calibration stops that share days
    g = rnd(S[4]); R["days"] = []
    for D in (1, 2, 5, 10, 20, 50, 100):
        m = 100 // D; a, b = stops(g, (REPS, D, m)); s = (b - predict(w, a.reshape(REPS, -1)).reshape(a.shape)) / a**2
        row = dict(days=D, stops=m, pooled=summary(covered(P + cf.threshold(s.reshape(REPS, -1), ALPHA)[:, None, None] * VR**2).mean((1, 2))))
        if D >= cf.smallest_n(ALPHA): row["one_per_day"] = summary(covered(P + cf.threshold(cf.one_per_day(s, g), ALPHA)[:, None, None] * VR**2).mean((1, 2)))
        R["days"].append(row)

    # 6. Brake when the distance left equals the bound: does the crash rate match the stated risk?
    g = rnd(S[5]); R["brake"] = {}; q = 50
    for al in (.1, .05, .01):
        qh = cf.threshold(cs / cx**2, al)
        mu = floors(g, (REPS, q)); v = g.uniform(cart.V_LO, cart.V_HI, (REPS, q)); vr = v * (1 + g.normal(0, cart.EPS_SD, v.shape))
        U1 = predict(w, vr) + qh[:, None] * vr**2; dv = mu * cart.G * cart.DT; n = np.floor(v / dv)
        coast = np.maximum(np.ceil((cart.D0 - U1) / (v * cart.DT)), 0)
        crash = cart.D0 - cart.DT * (coast * v + n * v - dv * n * (n + 1) / 2) < 0
        lo, hi = iv.session_t(crash.sum(1), q); R["brake"][al] = dict(value=float(crash.mean()), lo=float(lo), hi=float(hi), room=float(np.median(U1 - v**2 / (G9 * mu))))
    R["smallest"] = {al: cf.smallest_n(al) for al in (.2, .1, .05, .01, .001)}

    # 7. Exercises
    scores = [.02, -.05, .11, .04, -.01, .07, .15, .00, .03, .09, -.03, .06]
    R["answers"] = dict(ex1=dict(scores=scores, q20=float(cf.threshold(scores, .2)), rank20=cf.rank(12, .2), rank5=cf.rank(12, .05)),
        ex3=dict(fast=(.90 - .7 * .97) / .3))
    g = rnd(S[6]); o = {}
    for nm, sc, st in (("same", .055, .055), ("both", .10, .10), ("test", .055, .10)):
        a, b = (q[..., 0] for q in stops(g, (REPS, N_CAL, 1), sd=sc)); u = P + margins(a, b - predict(w, a), "scaled")
        o[nm] = dict(coverage=summary(covered(u, sd=st).mean((1, 2))), room=float(np.median((u - P).mean((1, 2)))))
    R["answers"]["ex4"] = o

    # Web data
    web = dict(levels=LEVELS, reliability={k: {q: [c["mean"] for c in R["reliability"][k][q]] for q in ("raw", "conformal")} for k in ("flexible", "simple")},
        floor=R["floor"], days=R["days"], replay={k: np.round(R["opener"][k], 4) for k in ("x", "need", "constant", "scaled")})
    save("ch06", R, numbers(R), web, seed=SEED, seconds=time.time() - t0, sources=["ch06/run.py", "rwr/cart.py", "rwr/conformal.py", "rwr/intervals.py", "rwr/output.py"])
    print("seconds", round(time.time() - t0, 1))


def numbers(R):
    L, P, F, X = R["reliability"], R["speed"], R["floor"], R["answers"]; at = LEVELS.index(.9); O = R["opener"]
    m = lambda d, k=0: pct(d["mean"], k)
    cm = lambda x: f"{100 * x:.0f}"
    miss = np.array(O["constant"][at]) < 0; fast = np.array(O["x"]) >= 2.5
    num = dict(RawFlex=m(L["flexible"]["raw"][at]), RawFlexHigh=m(L["flexible"]["raw"][-1]), RawSimple=m(L["simple"]["raw"][at]),
        ConFlex=m(L["flexible"]["conformal"][at], 1), ConSimple=m(L["simple"]["conformal"][at], 1),
        RoomFlexRaw=cm(L["flexible"]["room_raw"]), RoomFlex=cm(L["flexible"]["room"]), RoomSimpleRaw=cm(L["simple"]["room_raw"]), RoomSimple=cm(L["simple"]["room"]),
        OpMiss=str(int(miss.sum())), OpMissFast=str(int((miss & fast).sum())), OpFast=str(int(fast.sum())), OpSlow=str(int((~fast).sum())), OpMissSlow=str(int((miss & ~fast).sum())),
        TopSpeed=pct(P["constant"]["curve"][-1]), TopScaled=pct(P["scaled"]["curve"][-1]), TopGroups=pct(P["groups"]["curve"][-1]),
        Small=str(R["smallest"][.1]), SmallTwenty=str(R["smallest"][.05]), SmallHundred=str(R["smallest"][.01]), SmallThousand=str(R["smallest"][.001]),
        AnsRank=str(X["ex1"]["rank20"]), AnsQ=f"{X['ex1']['q20']:.2f}", AnsFast=pct(X["ex3"]["fast"]))
    wil = lambda k, n: "{} to {}".format(*(pct(x) for x in iv.wilson(k, n)))
    num.update(ChkAll=wil(int(miss.sum()), len(miss)).replace(" to ", " and "), ChkFast=wil(int((miss & fast).sum()), int(fast.sum())))
    for k, nm in (("constant", "Const"), ("groups", "Group"), ("scaled", "Scale")):
        num[f"All{nm}"] = m(P[k]["all"])
        for q, gr in enumerate(("Slow", "Mid", "Fast")):
            num.update({f"{gr}{nm}": m(P[k]["groups"][q]), f"{gr}Read{nm}": m(P[k]["reading"][q]), f"{gr}Room{nm}": cm(R["room"][k][q])})
        for f in F[k]:
            num[f"Floor{nm}" + {.40: "Forty", .42: "FortyTwo", .44: "FortyFour", .46: "FortySix", .48: "FortyEight", .50: "Fifty", .52: "FiftyTwo", .54: "FiftyFour"}[f["grip"]]] = m(f["all"])
    for n, nm in ((9, "Nine"), (20, "Twenty"), (50, "Fifty"), (100, "Hundred"), (500, "FiveHundred")):
        e = R["law"][n]["exact"]; num.update({f"Law{nm}": f"{pct(e['q05'])} to {pct(e['q95'])}", f"LawLow{nm}": pct(e["below80"], 1 if n > 20 else 0)})
    for n, nm in ((9, "Nine"), (20, "Twenty"), (50, "Fifty")): num[f"Re{nm}"] = m(R["recalibrate"][n])
    for d in R["days"]:
        nm = {1: "One", 2: "Two", 5: "Five", 10: "Ten", 20: "Twenty", 50: "Fifty", 100: "Hundred"}[d["days"]]
        num.update({f"Day{nm}": m(d["pooled"]), f"DayLow{nm}": pct(d["pooled"]["below80"]), f"DayFrom{nm}": pct(d["pooled"]["q05"])})
        if "one_per_day" in d: num.update({f"Pick{nm}": m(d["one_per_day"]), f"PickLow{nm}": pct(d["one_per_day"]["below80"])})
    for a, nm in ((.1, "Ten"), (.05, "Five"), (.01, "One")): num.update({f"Crash{nm}": pct(R["brake"][a]["value"], 1), f"Stop{nm}": cm(R["brake"][a]["room"])})
    return num


if __name__ == "__main__":
    main()
