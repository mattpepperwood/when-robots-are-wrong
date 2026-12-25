"""Chapter 8 experiments. One command, CPU only:  python ch08/run.py"""
import sys, time
from pathlib import Path

import numpy as np
from scipy import stats

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import cart, safeset as ss
from rwr.output import save, pct

SEED = 20260808
CELLS = (0.2, 0.1, 0.05, 0.025, 0.0125)
RULES = (("nearest", 1), ("linear", 1), ("worst", 1), ("worst", 10), ("worst", 20))   # rule, steps per decision
BRAKE = ss.B0 - ss.E_MAX                       # worst-case braking
BUILD = 0.3                                    # seconds for the brake to come on fully


def plane(nd=600, nv=800):
    d, v = ss.midpoints(nd, nv)
    D, V = np.meshgrid(d, v, indexing="ij")
    return d, v, D, np.stack([D.ravel(), V.ravel()], 1)


def grid_error(cell, rule, hold, D, pts, true, **kw):
    axes, V, sweeps = ss.solve_cart(cell, rule, hold=hold, **kw)
    claimed = ss.read(axes, V, pts, rule).reshape(D.shape) >= 0
    fsv, fuv = ss.shares(claimed, true)
    return dict(cell=cell, rule=rule, hold=hold, fsv=fsv, fuv=fuv, sweeps=sweeps, nodes=V.size)


def film(d, v, every=10):
    """A cart braking fully against the worst push. Every step is computed; every tenth is returned."""
    path = [(d, v)]
    while v > 0 and d >= 0:
        v = max(v - BRAKE * ss.DT, 0.0); d -= v * ss.DT; path.append((d, v))
    return dict(path=path[::every] + ([path[-1]] if (len(path) - 1) % every else []), steps=len(path) - 1, end=path[-1])


def probe(rng, n=2000, steps=250):
    """Controls. Inside S: brake fully against random pushes. Outside S: any random plan against the worst push."""
    v = rng.uniform(0.5, ss.V_MAX, n); stop = ss.stop_constant(v, BRAKE)
    out = {}
    for name, off in (("inside", 0.001), ("outside", -0.001)):
        d, s = stop + off, v.copy(); crashed = np.zeros(n, bool)
        for t in range(steps):
            u = np.full(n, -ss.B0) if name == "inside" else rng.uniform(-ss.B0, ss.U_GO, n)
            e = rng.uniform(-ss.E_MAX, ss.E_MAX, n) if name == "inside" else ss.E_MAX
            s = np.maximum(s + (u + e) * ss.DT, 0); d = d - s * ss.DT; crashed |= d < 0
        out[name] = dict(crashes=int(crashed.sum()), n=n)
    return out


def main():
    t0 = time.time(); R = {}
    d, v, D, pts = plane()
    stop = ss.stop_constant(v, BRAKE); true = D >= stop
    speeds = np.round(np.arange(0, 4.0001, .05), 4)
    R["exact"] = dict(v=speeds, stop=ss.stop_constant(speeds, BRAKE), at={str(s): float(ss.stop_constant(s, BRAKE)) for s in (1, 2, 3, 4)},
                      smooth={str(s): s**2 / (2 * BRAKE) for s in (1, 2, 3, 4)}, unsafe=float((~true).mean()), brake=BRAKE)
    R["opener"] = dict(d=1.2, slow=film(1.2, 2.0), fast=film(1.2, 3.6),
                       need_slow=float(ss.stop_constant(2.0, BRAKE)), need_fast=float(ss.stop_constant(3.6, BRAKE)))
    R["probe"] = probe(np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0]))

    # How the answer grows, sweep by sweep
    axes = [ss.grid(.025, ss.D_LO, ss.D_MAX), ss.grid(.025, 0, ss.V_MAX)]
    V, k, kept = ss.value_iteration(axes, ss.cart_step(), (-1, 0., ss.U_GO), (-ss.E_MAX, ss.E_MAX), keep=(10, 25, 50))
    edge = lambda V: [float(np.interp(0, c, axes[0])) for c in V.T]
    R["growth"] = dict(v=axes[1], sweeps=k, edges={str(j): edge(W) for j, W in kept.items()} | {"final": edge(V)})

    # Grid error, three rules
    R["rules"] = [grid_error(c, r, h, D, pts, true) for r, h in RULES for c in CELLS]
    shows = {}
    for r, h in (("nearest", 1), ("linear", 1), ("worst", 20)):
        axes, V, _ = ss.solve_cart(.1, r, hold=h)
        q = np.stack([g.ravel() for g in np.meshgrid(*ss.midpoints(150, 200), indexing="ij")], 1)
        shows[r] = (ss.read(axes, V, q, r).reshape(150, 200) >= 0).astype(int).tolist()
    R["maps"] = shows
    R["edge"] = [grid_error(c, "linear", 1, D, pts, true, d_lo=-.4) for c in CELLS[:3]]
    drag = lambda s: 0.6 + 6 * s**2                 # brakes almost gone, enormous air drag
    dt = D >= ss.stop_distance(v, lambda s: drag(s) - ss.E_MAX)
    R["drag"] = [grid_error(c, "linear", 1, D, pts, dt, brake=drag) for c in CELLS[:3]]

    # No closed form: the brake fades with speed and takes time to come on
    fb = ss.fading_brake
    R["fade"] = dict(v=speeds, brake=fb(speeds))
    exact = {a: ss.stop_with_lag(speeds, a, fb, BUILD) for a in (0., .5, 1.)}
    ax3 = [ss.grid(.05, ss.D_LO, ss.D_MAX), ss.grid(.05, 0, ss.V_MAX), ss.grid(.05, 0, 1)]
    V, k = ss.value_iteration(ax3, ss.lag_step(fb, BUILD), (0, 1), (-ss.E_MAX, ss.E_MAX), tol=1e-6)
    d2, v2, D2, p2 = plane(300, 400)
    lag = dict(sweeps=k, nodes=V.size, v=speeds, slices={})
    for a in (0., .5, 1.):
        t = D2 >= ss.stop_with_lag(v2, a, fb, BUILD)
        c = ss.read(ax3, V, np.c_[p2, np.full(len(p2), a)]).reshape(D2.shape) >= 0
        fsv, fuv = ss.shares(c, t)
        lag["slices"][str(a)] = dict(exact=np.minimum(exact[a], 9), grid=[float(np.interp(0, V[:, j, int(round(a * 20))], ax3[0])) for j in range(len(speeds))],
                                     fsv=fsv, fuv=fuv, unsafe=float((~t).mean()), at3=float(ss.stop_with_lag(3., a, fb, BUILD)))
    f, _ = ss.shares_from_stops(ss.stop_with_lag(v, 1., fb, BUILD), ss.stop_with_lag(v, 0., fb, BUILD))
    lag["ignored_fsv"] = float(f)
    R["lag"] = lag

    # The curse
    R["curse"] = [dict(dims=n, coarse=20.**n, fine=100.**n) for n in (2, 3, 4, 6, 14)]
    # How often chapter 2's floor is worse than the bound assumed here
    a, b = (cart.MU_LO - cart.MU_NOM) / cart.MU_SD, (cart.MU_HI - cart.MU_NOM) / cart.MU_SD
    mu = BRAKE / cart.G
    R["floors"] = dict(mu=mu, share=float(stats.truncnorm.cdf(mu, a, b, cart.MU_NOM, cart.MU_SD)))

    # Answers
    b1 = ss.B0 - 1.0; s1 = ss.stop_constant(v, b1)
    R["answers"] = dict(ex1=dict(need=2.5**2 / (2 * BRAKE), vmax=float(np.sqrt(2 * BRAKE * .5)), need_weak=2.5**2 / (2 * b1)),
        ex2=[[dd - s * (s - 1) / 2 for s in range(4)] for dd in range(5)], ex3=dict(freeze=.05 / (2 * .01), hold=.05 / (2 * .5)),
        ex4=dict(unsafe=float((D < s1).mean()), stop3=float(ss.stop_constant(3, b1)),
                 fsv=float(ss.shares_from_stops(stop, s1)[0])))

    g = {(r["rule"], r["hold"], r["cell"]): r for r in R["rules"]}
    cw = dict(zip(CELLS, ("Twenty", "Ten", "Five", "TwoHalf", "One")))
    N = {}
    show = lambda x: "0\\%" if x == 0 else ("under 0.01\\%" if x < 1e-4 else pct(x, 1 if x >= .001 else 2))
    for (r, h), nm in zip(RULES, ("Near", "Lin", "Worst", "WorstTen", "WorstTwenty")):
        for c in CELLS:
            N[nm + cw[c] + "FS"] = show(g[r, h, c]["fsv"]); N[nm + cw[c] + "FU"] = show(g[r, h, c]["fuv"])
    E = R["exact"]; O = R["opener"]; L = lag["slices"]
    sci = lambda x: f"{x:,.0f}".replace(",", "\\,") if x < 1e7 else (lambda m, e: (f"$10^{{{e}}}$" if m == 1 else f"${m:.1f}\\times10^{{{e}}}$"))(round(x / 10**int(np.floor(np.log10(x * 1.0000001))), 1), int(np.floor(np.log10(x * 1.0000001))))
    for c, w in zip(R["curse"], ("Two", "Three", "Four", "Six", "Fourteen")):
        N["Coarse" + w] = sci(c["coarse"]); N["Fine" + w] = sci(c["fine"])
    N |= dict(StopOne=f"{100 * E['at']['1']:.0f}", StopTwo=f"{100 * E['at']['2']:.0f}", StopThree=f"{E['at']['3']:.2f}", StopFour=f"{E['at']['4']:.2f}",
        SmoothThree=f"{E['smooth']['3']:.2f}", Unsafe=pct(E["unsafe"]), Safe=pct(1 - E["unsafe"]), SlowLeft=f"{100 * O['slow']['end'][0]:.0f}", FastHit=f"{O['fast']['end'][1]:.1f}",
        SlowNeed=f"{O['need_slow']:.2f}", FastNeed=f"{O['need_fast']:.2f}", FastTime=f"{O['fast']['steps'] * ss.DT:.2f}", ProbeN=f"{R['probe']['inside']['n']}",
        ProbeIn=str(R["probe"]["inside"]["crashes"]), ProbeOut=str(R["probe"]["outside"]["crashes"]), GrowSweeps=str(R["growth"]["sweeps"]),
        EdgeTwentyFS=show(R["edge"][0]["fsv"]), EdgeTenFS=show(R["edge"][1]["fsv"]), DragTwentyFS=show(R["drag"][0]["fsv"]), DragTenFS=show(R["drag"][1]["fsv"]),
        LagOff=f"{L['0.0']['at3']:.2f}", LagHalf=f"{L['0.5']['at3']:.2f}", LagOn=f"{L['1.0']['at3']:.2f}", LagIgnored=pct(lag["ignored_fsv"], 1),
        LagNodes=sci(lag["nodes"]), LagSweeps=str(lag["sweeps"]), LagFU=pct(max(s["fuv"] for s in L.values()), 1), LagFS=show(max(s["fsv"] for s in L.values())),
        UnsafeOff=pct(L["0.0"]["unsafe"]), UnsafeOn=pct(L["1.0"]["unsafe"]), FloorMu=f"{mu:.2f}", FloorShare=pct(R["floors"]["share"]),
        PlaneNodes=sci(g["linear", 1, .1]["nodes"]), Brake=f"{BRAKE:.1f}")

    web = dict(stop=[dict(v=x, s=float(ss.stop_constant(x, BRAKE))) for x in (0, .3, 1, 1.77, 2.5, 3.99, 4)],
        value=[dict(cell=c, rule=r, hold=h, e=e, sweeps=(q := ss.solve_cart(c, r, hold=h, e_max=e))[2],
                    V=[round(float(x), 9) for x in q[1].ravel()[::37]]) for c in (.2, .1) for r, h in (("nearest", 1), ("linear", 1), ("worst", 10), ("worst", 20)) for e in (.5, 1.)])
    save("ch08", R, N, web, seed=SEED, seconds=time.time() - t0, sources=["ch08/run.py", "rwr/safeset.py", "rwr/cart.py"])
    print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
