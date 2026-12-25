"""Chapter 10 experiments. One command, CPU only:  python ch10/run.py"""
import sys, time
from pathlib import Path

import numpy as np
from scipy import stats

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import learned_brake as lb, safeset as ss
from rwr.output import save, pct, rng as rng_

SEED = 20261010
DRAWS, SEEDS = 60, 10                                  # data draws, training seeds on each
RHO = np.round(np.arange(0, 8.01, .25), 2)             # how many sigma_e
SLOPE = np.round(np.arange(0, 6.01, .25), 3)          # braking taken off per m/s of distance to the data
FLAT = np.round(np.arange(0, 3.01, .125), 4)          # braking taken off everywhere
E = ss.E_MAX
stronger = lambda v: 2 * ss.B0 - ss.fading_brake(v)    # control world: brakes improve at high speed


def draw_mean(x):
    """x (draws, seeds): mean, and a 95% t interval over draw means, so that it carries both kinds of variation."""
    m = x.mean(1); h = stats.t.ppf(.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))
    return dict(mean=float(m.mean()), lo=float(m.mean() - h), hi=float(m.mean() + h))


def study(seq, learner="net", draws=DRAWS, seeds=SEEDS, truth=ss.fading_brake, extra=0, **kw):
    """Fit draws x seeds ensembles. Returns the data, mean curves and sigma_e, each (draws, seeds, nodes)."""
    data, mu, sd = [], [], []
    for s in seq.spawn(draws):
        a, b = s.spawn(2); r = np.random.default_rng(a); v, y = lb.readings(r, truth=truth, **kw)
        if extra:
            v2, y2 = lb.readings(r, n=extra, lo=lb.V_DATA[1], hi=ss.V_MAX, truth=truth); v, y = np.r_[v, v2], np.r_[y, y2]
        fits = [lb.fit(v, y, np.random.default_rng(q), learner) for q in b.spawn(seeds)]
        data.append((v, y)); mu.append([f.mean(0) for f in fits]); sd.append([f.std(0) for f in fits])
    return data, np.array(mu), np.array(sd)


def sweep(mu, take_off, settings, true):
    """FSV and FUV (settings, draws, seeds) when setting * take_off is subtracted from the learned braking."""
    out = np.array([ss.shares_from_stops(lb.edges(mu - E - k * take_off), true) for k in settings])
    return out[:, 0], out[:, 1]


def summary(fs, fu, settings, at):
    return {str(k): dict(fsv=draw_mean(fs[i]), fuv=draw_mean(fu[i]), some=float((fs[i] > 1e-3).mean()),
                         survives=float(fs[i].sum() / fs[0].sum())) for k in at for i in [int(np.argmin(np.abs(settings - k)))]}


def parts(x):
    """Variance between data draws and between training seeds within a draw."""
    w = x.var(1, ddof=1).mean(); b = max(x.mean(1).var(ddof=1) - w / x.shape[1], 0)
    m = x.mean(1); honest = m.std(ddof=1) / np.sqrt(len(m)); naive = x.std(ddof=1) / np.sqrt(x.size); one = x[0].std(ddof=1) / np.sqrt(x.shape[1])
    return dict(draw_sd=float(np.sqrt(b)), seed_sd=float(np.sqrt(w)), draw_share=float(b / (b + w)), honest_over_naive=float(honest / naive),
                honest_over_one_draw=float(honest / one))


def at_equal_fuv(fs, fu, target):
    """Mean FSV of a margin at the setting where its mean FUV reaches target, per draw (setting interpolated)."""
    m = fu.mean((1, 2)); j = int(np.argmax(m >= target)); f = (target - m[j - 1]) / (m[j] - m[j - 1])
    return ((1 - f) * fs[j - 1] + f * fs[j]), float(j - 1 + f)


def approach(rng, edge, n=40):
    """Closing the loop. The cart cruises at v and brakes fully at the last moment its map allows.

    edge (draws, seeds, nodes): the stopping distance the map assumes. Truth: b*(v) - e with one e per approach. Stepped.
    """
    D, K, _ = edge.shape
    v = rng.uniform(.5, 4, (D, K, n)); e = rng.uniform(-E, E, v.shape); d = np.full(v.shape, 6.0) + rng.uniform(0, .04, v.shape)
    q = v / .01; i = np.minimum(q.astype(int), 399); f = q - i; g = np.take_along_axis
    need = np.where(f > 0, (1 - f) * g(edge, i, 2) + f * g(edge, i + 1, 2), g(edge, i, 2)); v0 = v.copy()
    braking = np.zeros(v.shape, bool)
    for _ in range(3000):
        braking |= d - v * ss.DT < need
        v = np.where(braking, np.maximum(v - (ss.fading_brake(v) - e) * ss.DT, 0), v); d = d - v * ss.DT
        if not v[d >= 0].any(): break
    return d < 0, v0


def main():
    t0 = time.time(); R = {}
    seqs = np.random.SeedSequence(SEED).spawn(12)
    truth = ss.fading_brake(lb.NODES); true = lb.edges(truth - E)
    R["truth"] = dict(v=lb.NODES[::5], brake=truth[::5], unsafe=float(np.minimum(true, 3).mean() / 3), stop4=float(ss.stop_table(truth - E, lb.NODES, [4.])[0, 0]))

    # Main study
    data, mu, sd = study(seqs[0])
    fs, fu = sweep(mu, sd, RHO, true)
    near = np.array([lb.distance_to_data(v) for v, _ in data])[:, None, :]
    ds, du = sweep(mu, near, SLOPE, true)
    cs, cu = sweep(mu, np.ones_like(mu), FLAT, true)
    R["rho"] = RHO; R["curves"] = {k: dict(fsv=a.mean((1, 2)), fuv=b.mean((1, 2))) for k, a, b in (("sigma", fs, fu), ("distance", ds, du), ("flat", cs, cu))}
    R["at"] = summary(fs, fu, RHO, (0, 1, 2, 3, 4)); R["parts"] = {"0": parts(fs[0]), "2": parts(fs[8])}
    R["spread0"] = [float(x) for x in np.quantile(fs[0], [0, .05, .5, .95, 1])]
    target = fu[8].mean(); R["equal"] = dict(target=float(target))
    for k, a, b, grid in (("distance", ds, du, SLOPE), ("flat", cs, cu, FLAT)):
        q, j = at_equal_fuv(a, b, target)
        R["equal"][k] = dict(fsv=draw_mean(q), setting=float(np.interp(j, np.arange(len(grid)), grid)), minus_sigma=draw_mean(q - fs[8]))
    # What it costs each margin to bring mean FSV down to 0.1% of the region
    R["cost"] = {k: float(np.interp(-1e-3, -a.mean((1, 2)), b.mean((1, 2)))) for k, a, b in (("sigma", fs, fu), ("distance", ds, du), ("flat", cs, cu))}
    x = np.linspace(.01, .08, 701); c = R["curves"]; lead = np.interp(x, c["flat"]["fuv"], c["flat"]["fsv"]) - np.interp(x, c["sigma"]["fuv"], c["sigma"]["fsv"])
    R["flat_overtakes_at"] = float(x[np.argmax(lead < 0)])
    # Is the truth inside the ensemble's own band?
    R["band"] = {str(s): dict(inside2=float((np.abs(mu - truth)[..., i] <= 2 * sd[..., i]).mean()), over2=float((mu - truth > 2 * sd)[..., i].mean()),
                              sd=float(sd[..., i].mean()), error=float((mu - truth)[..., i].mean())) for s in (1, 2, 3, 3.5, 4) for i in [int(round(s * 100))]}
    worst = np.unravel_index(np.argsort(fs[8], axis=None), fs[8].shape); mid = np.unravel_index(np.argsort(fs[0], axis=None)[fs[0].size // 2], fs[0].shape)
    def show(i, j):
        c = {str(r): np.where(np.isinf(q := ss.stop_integral(mu[i, j] - E - r * sd[i, j], lb.NODES)), 99, q)[::5] for r in (0, 2)}
        return dict(draw=int(i), seed=int(j), v=data[i][0], y=data[i][1], mean=mu[i, j][::5], sd=sd[i, j][::5], edge=c, fsv={str(r): float(fs[int(4 * r)][i, j]) for r in (0, 2)}, fuv={str(r): float(fu[int(4 * r)][i, j]) for r in (0, 2)})
    R["median"] = show(*mid); R["worst"] = show(worst[0][-1], worst[1][-1])
    R["exact_edge"] = ss.stop_integral(truth - E, lb.NODES)[::5]
    R["sample"] = dict(fsv0=fs[0], fsv2=fs[8])

    # Close the loop
    hits = {}
    for (name, curve), s in zip((("trusting", ss.stop_integral(mu - E, lb.NODES)), ("rho2", ss.stop_integral(mu - E - 2 * sd, lb.NODES)),
                                 ("truth", np.broadcast_to(ss.stop_table(truth - E, lb.NODES, lb.NODES)[0], mu.shape))), seqs[1].spawn(3)):
        c, v0 = approach(np.random.default_rng(s), curve); b = np.digitize(v0, [1, 1.5, 2, 2.5, 3, 3.5])
        hits[name] = dict(crash=draw_mean(c.mean(2)), n=int(c.size), by_speed=[float(c[b == k].mean()) for k in range(7)], count=int(c.sum()))
    R["loop"] = hits
    r = np.random.default_rng(seqs[2]); n = 200_000
    i, j = r.integers(0, DRAWS, n), r.integers(0, SEEDS, n); d, v = r.uniform(0, 3, n), r.uniform(0, 4, n); k = np.round(v * 100).astype(int)
    claimed = ss.stop_integral(mu - E, lb.NODES)[i, j, k]; need = ss.stop_integral(truth - E, lb.NODES)[k]; v = k * .01
    pick = (d >= claimed) & (d < need); e = r.uniform(-E, E, pick.sum()); far = ss.stop_distance(v[pick], lambda s: ss.fading_brake(s) - e)
    R["inside"] = dict(states=int(pick.sum()), crash=float((far > d[pick]).mean()), crash_worst=float((ss.stop_distance(v[pick], lambda s: ss.fading_brake(s) - E) > d[pick] - 1e-3).mean()))

    # The same data, other learners; other data; other worlds. 40 draws x 5 seeds each
    def quick(seq, truth_fn=ss.fading_brake, **kw):
        _, m, s = study(seq, draws=40, seeds=5, truth=truth_fn, **kw); a, b = sweep(m, s, RHO[:17], lb.edges(truth_fn(lb.NODES) - E))
        return dict(summary(a, b, RHO[:17], (0, 2, 4)), sd4=float(s[..., -1].mean()), sd3=float(s[..., 300].mean()), b4=float(m[..., -1].mean()), b4_sd=float(m[..., -1].std()))
    R["learners"] = {k: quick(np.random.SeedSequence([SEED, 77]), learner=k) for k in ("net", "line", "raw")}
    R["data"] = dict(more=quick(seqs[4], n=600), five=quick(seqs[5], n=55, extra=5), full=quick(seqs[6], hi=4.0))
    R["worlds"] = dict(stronger=quick(seqs[7], stronger))

    # Answers
    _, m, s = study(seqs[8], draws=40, seeds=5, hi=2.6); a, b = sweep(m, s, RHO[:17], true)
    R["answers"] = dict(ex1=dict(model=16 / 8.8, truth=9 / 8.8 + 7 / 4.8), ex2=dict(net=(4.7 - 2.95) / .8, line=(4.9 - 2.95) / .17),
                        ex3=dict(few=1.1**2 / 10 + .4**2 / 100, many=1.1**2 / 50 + .4**2 / 100, seeds=1.1**2 / 10 + .4**2 / 500), ex4=summary(a, b, RHO[:17], (0, 2)))

    A, P, L, Q = R["at"], R["parts"], R["learners"], R["equal"]
    ci = lambda q, d=1: rng_((q["lo"], q["hi"]), d)
    N = dict(Draws=str(DRAWS), Seeds=str(SEEDS), Fits=str(DRAWS * SEEDS), Unsafe=pct(R["truth"]["unsafe"]), StopFour=f"{R['truth']['stop4']:.2f}",
        TargetFU=pct(Q["target"], 1), Slope=f"{Q['distance']['setting']:.1f}", Flat=f"{Q['flat']['setting']:.1f}",
        SpreadLo=pct(R["spread0"][1], 1), SpreadHi=pct(R["spread0"][3], 1), DrawSD=f"{100 * P['0']['draw_sd']:.2f}", SeedSD=f"{100 * P['0']['seed_sd']:.2f}", DrawShare=pct(P["0"]["draw_share"]),
        Overtake=pct(R["flat_overtakes_at"]), TooNarrow=f"{P['0']['honest_over_naive']:.1f}", OneDraw=f"{P['0']['honest_over_one_draw']:.1f}", WorstTwo=pct(R["worst"]["fsv"]["2"], 1), WorstZero=pct(R["worst"]["fsv"]["0"], 1),
        InsideCrash=pct(R["inside"]["crash"]), InsideN=f"{R['inside']['states']:,}".replace(",", "\\,"), LoopN=f"{hits['truth']['n']:,}".replace(",", "\\,"), LoopTruth=str(hits["truth"]["count"]))
    for k, w in zip("01234", ("Zero", "One", "Two", "Three", "Four")):
        q = A[k]; N |= {f"FS{w}": pct(q["fsv"]["mean"], 2 if q["fsv"]["mean"] < .01 else 1), f"FS{w}CI": ci(q["fsv"], 2 if q["fsv"]["mean"] < .01 else 1), f"FU{w}": pct(q["fuv"]["mean"], 2 if q["fuv"]["mean"] < .001 else 1), f"FU{w}CI": ci(q["fuv"], 2 if q["fuv"]["mean"] < .001 else 1), f"Some{w}": pct(q["some"]), f"Left{w}": pct(q["survives"], 0 if q["survives"] > .01 else 1)}
    for k, w in (("distance", "Dist"), ("flat", "Flat")):
        N |= {f"Eq{w}": pct(Q[k]["fsv"]["mean"], 2), f"Eq{w}CI": ci(Q[k]["fsv"], 2), f"Diff{w}CI": rng_(sorted(abs(Q[k]["minus_sigma"][z]) for z in ("lo", "hi")), 2)}
    N |= {f"Cost{w}": pct(R["cost"][k], 1) for k, w in (("sigma", "Sigma"), ("distance", "Dist"), ("flat", "Flat"))}
    for k, w in (("2", "Two"), ("3", "Three"), ("4", "Four")):
        N |= {f"Over{w}": pct(R["band"][k]["over2"]), f"Sd{w}": f"{R['band'][k]['sd']:.2f}", f"Err{w}": f"{R['band'][k]['error']:.1f}"}
    for k, w in (("trusting", "Trust"), ("rho2", "Two")):
        N |= {f"Loop{w}": pct(hits[k]["crash"]["mean"], 1), f"Loop{w}CI": ci(hits[k]["crash"]), f"Loop{w}Fast": pct(hits[k]["by_speed"][-1])}
    for g, ks in ((L, (("net", "Net"), ("line", "Line"), ("raw", "Raw"))), (R["data"], (("more", "More"), ("five", "Five"), ("full", "Full"))), (R["worlds"], (("stronger", "Strong"),))):
        for k, w in ks:
            q = g[k]
            for r, x in (("0", "Zero"), ("2", "Two")):
                N |= {f"{w}FS{x}": pct(q[r]["fsv"]["mean"], 1), f"{w}FU{x}": pct(q[r]["fuv"]["mean"], 1)}
            N |= {f"{w}Sd": f"{q['sd4']:.2f}", f"{w}Bfour": f"{q['b4']:.1f}", f"{w}Left": pct(q["2"]["survives"])}

    # Test cases and a few ensembles for the web page: 6 data draws x 6 training seeds, every 0.05 m/s
    web = dict(v=lb.NODES[::5], truth=np.round(truth[::5], 4), draws=[dict(v=np.round(data[i][0], 3), y=np.round(data[i][1], 3)) for i in range(6)],
               mean=np.round(mu[:6, :6, ::5], 4), sd=np.round(sd[:6, :6, ::5], 4))
    w = web["v"]; f = lambda c: np.array([np.interp(lb.NODES, w, x) for x in c.reshape(-1, len(w))]).reshape(c.shape[:-1] + (401,))
    m6, s6, t6 = f(web["mean"]), f(web["sd"]), lb.edges(np.interp(lb.NODES, w, web["truth"]) - E)
    n6 = np.array([lb.distance_to_data(np.array(q["v"])) for q in web["draws"]])[:, None, :]
    web["cases"] = [dict(kind=k, setting=r, fsv=a, fuv=b) for k, t in (("sigma", s6), ("distance", n6), ("flat", np.ones_like(m6))) for r in (0, .5, 1, 2) for a, b in [ss.shares_from_stops(lb.edges(m6 - E - r * t), t6)]]
    save("ch10", R, N, web, seed=SEED, seconds=time.time() - t0, sources=["ch10/run.py", "rwr/learned_brake.py", "rwr/safeset.py", "rwr/ensemble.py"])
    print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
