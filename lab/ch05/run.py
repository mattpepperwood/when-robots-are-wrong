"""Chapter 5 experiments. One command, CPU only:  python ch05/run.py

A. A steering gear learned from data with a hole, in two worlds that agree everywhere outside the hole.
B. The cart's brake learned at low speed and used at high speed, by three model families.
C. The rover and the post: demonstrators pass left or right, and a policy averages them or picks a side.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, time
from pathlib import Path
import numpy as np
from scipy import stats

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from rwr import intervals as iv, output, rover as rv
from rwr.ensemble import Ensemble, ridge

SEED, M = 20261225, 10


# --- A. The steering gear ----------------------------------------------------------------------
HOLE, N_GEAR, DRAWS = (0.1, 0.6), 120, 400
GRID = np.linspace(-1, 1, 201)
IN_HOLE, IN_DATA = (GRID > .15) & (GRID < .55), (GRID < .05) | (GRID > .65)


def gear(u, worn=False):
    """Turn rate (rad/s) for a steering command. A worn tooth slips for commands near 0.35."""
    y = 1.5 * np.tanh(1.6 * u)
    return y - 0.9 * np.exp(-0.5 * ((u - 0.35) / 0.07) ** 2) if worn else y


def gear_noise(u):
    return 0.04 + 0.05 * (u + 1)


def gear_commands(rng, n):
    """Uniform on [-1, 1] with the hole cut out."""
    u = rng.uniform(-1, 1 - (HOLE[1] - HOLE[0]), n)
    return np.where(u > HOLE[0], u + HOLE[1] - HOLE[0], u)


def gear_draw(rng, n=N_GEAR):
    """Readings from the sound gear. The worn gear would give the same log to within 0.002 rad/s, because no command lies in the hole."""
    u = gear_commands(rng, n)
    y = gear(u) + gear_noise(u) * rng.normal(size=n)
    return u, y


def gear_study(rng, draws=DRAWS):
    hit = {k: np.zeros((draws, len(GRID)), bool) for k in ("sound", "worn", "new", "new_worn")}
    sn, se = np.zeros((2, draws, len(GRID)))
    for i in range(draws):
        u, y = gear_draw(rng)
        m, sn[i], se[i] = Ensemble(rng, M=M).fit(u[:, None], y, rng, noise=True).predict(GRID[:, None])
        hit["sound"][i] = abs(gear(GRID) - m) < 2 * se[i]
        hit["worn"][i] = abs(gear(GRID, True) - m) < 2 * se[i]
        new = gear_noise(GRID) * rng.normal(size=len(GRID))
        tot = np.hypot(sn[i], se[i])
        hit["new"][i] = abs(gear(GRID) + new - m) < 2 * tot
        hit["new_worn"][i] = abs(gear(GRID, True) + new - m) < 2 * tot
    out = {}
    for region, sel in (("data", IN_DATA), ("hole", IN_HOLE)):
        out[region] = {k: mean_ci(h[:, sel].mean(1)) for k, h in hit.items()}
        out[region] |= dict(sd_n=float(np.sqrt((sn[:, sel] ** 2).mean())), sd_e=float(np.sqrt((se[:, sel] ** 2).mean())),
                            true_noise=float(np.sqrt((gear_noise(GRID[sel]) ** 2).mean())))
    out["by_u"] = dict(u=GRID, sound=hit["sound"].mean(0), worn=hit["worn"].mean(0))
    return out


def mean_ci(x):
    """Mean over independent repeats with a 95% interval (Student t: the trained-network check has few repeats)."""
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(value=x.mean(), lo=max(x.mean() - h, 0), hi=min(x.mean() + h, 1))


def more_data(rng):
    rows = []
    for n in (30, 100, 300, 1000, 3000):
        v = []
        for _ in range(60):
            u, y = gear_draw(rng, n)
            _, sn, se = Ensemble(rng, M=M).fit(u[:, None], y, rng, noise=True).predict(GRID[:, None])
            v.append([(sn[IN_DATA] ** 2).mean(), (se[IN_DATA] ** 2).mean(), (se[IN_HOLE] ** 2).mean()])
        rows.append(dict(n=n, **dict(zip(("sd_n", "sd_e_data", "sd_e_hole"), np.sqrt(np.mean(v, 0))))))
    return rows


def trained_networks(rng, sets=40, width=24, steps=2000, lr=0.02):
    """Check: the same study with networks whose layers are all trained, by gradient descent (Adam)."""
    u = np.empty((sets, M, N_GEAR)); y = np.empty_like(u)
    for i in range(sets):
        a, b = gear_draw(rng); k = rng.integers(0, N_GEAR, (M, N_GEAR)); u[i], y[i] = a[k], b[k]
    u, y = u.reshape(-1, N_GEAR), y.reshape(-1, N_GEAR); J = len(u)
    P = [rng.normal(0, 3, (J, width)), rng.uniform(-3, 3, (J, width)), rng.normal(0, 1 / np.sqrt(width), (J, width)), np.zeros((J, 1))]
    u, y, P = u.astype(np.float32), y.astype(np.float32), [p.astype(np.float32) for p in P]
    m1, m2 = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        h = np.tanh(u[:, :, None] * P[0][:, None] + P[1][:, None])
        e = ((h @ P[2][:, :, None])[:, :, 0] + P[3] - y) * 2 / N_GEAR
        d = e[:, :, None] * (1 - h**2) * P[2][:, None]
        G = [(d * u[:, :, None]).sum(1), d.sum(1), (h * e[:, :, None]).sum(1), e.sum(1, keepdims=True)]
        for p, g, a, b in zip(P, G, m1, m2):
            a += .1 * (g - a); b += .001 * (g * g - b)
            p -= lr * min(1, 2 - 2 * t / steps) * (a / (1 - .9**t)) / (np.sqrt(b / (1 - .999**t)) + 1e-8)
    f = (np.tanh(GRID[None, :, None] * P[0][:, None] + P[1][:, None]) @ P[2][:, :, None])[:, :, 0] + P[3]
    f = f.reshape(sets, M, -1); m, s = f.mean(1), f.std(1); j = int(np.argmin(abs(GRID - 0.35)))
    return dict(sets=sets, worn_mid=int((abs(gear(GRID, True) - m) < 2 * s)[:, j].sum())) | {r: dict(sd_e=float(np.sqrt((s[:, sel] ** 2).mean())), **{w: mean_ci((abs(gear(GRID, w == "worn") - m) < 2 * s)[:, sel].mean(1))
            for w in ("sound", "worn")}) for r, sel in (("data", IN_DATA), ("hole", IN_HOLE))}


# --- B. The cart's brake -----------------------------------------------------------------------
V = np.linspace(0, 3, 301)
V_SEEN, N_BRAKE, BRAKE_SD = (0.5, 2.0), 60, 0.3


def brake(v):
    """True braking deceleration (m/s^2). It weakens gently with speed."""
    return 5.2 - 0.25 * v**2


def stopping(a):
    """Distance needed to stop from each speed in V, for decelerations a on V (last axis): sum of v dv / a."""
    f = V / np.maximum(a, 0.5)
    return np.concatenate([np.zeros(a.shape[:-1] + (1,)), np.cumsum((f[..., 1:] + f[..., :-1]) / 2 * np.diff(V), -1)], -1)


def brake_members(kind, v, y, rng):
    k = rng.integers(0, len(v), (M, len(v)))
    if kind.startswith("network"):
        mid = 0.0 if kind == "network_raw" else y.mean()                               # fit around the mean, or the penalty pulls guesses towards zero
        return mid + Ensemble(rng, M=M).fit((v / 1.5 - 1)[:, None], y - mid, rng, index=k).members((V / 1.5 - 1)[:, None])
    p = {"constant": 0, "quadratic": 2}[kind]
    return np.stack([np.polyval(np.polyfit(v[i], y[i], p), V) for i in k])


def cart_study(rng, draws=DRAWS):
    truth, out, first = stopping(brake(V)), {}, None
    acc = {k: [] for k in ("constant", "quadratic", "network", "network_raw")}
    for i in range(draws):
        v = rng.uniform(*V_SEEN, N_BRAKE); y = brake(v) + BRAKE_SD * rng.normal(size=N_BRAKE)
        if i == 0: first = dict(v=v, y=y, V=V, truth=brake(V), fit={})
        for kind in acc:
            a = brake_members(kind, v, y, rng); d = stopping(a)
            if i == 0: first["fit"][kind] = dict(mean=a.mean(0), sd=a.std(0))
            acc[kind].append((d.mean(0), d.std(0)))
    for kind, x in acc.items():
        m, s = np.array(x).transpose(1, 0, 2)
        short = m + 2 * s < truth                    # the cart asks for less room than it needs
        inside = abs(m - truth) < 2 * s
        out[kind] = dict(v=V[50::25], inside=inside.mean(0)[50::25], short=short.mean(0)[50::25],
            **{f"at_{int(q * 10)}": dict(mean=m[:, j].mean(), sd_e=np.median(s[:, j]), inside=prop(inside[:, j]), short=prop(short[:, j]))
               for q, j in ((1.5, 150), (3.0, 300))})
    return dict(truth_15=truth[150], truth_30=truth[300], families=out, first=first)


def prop(x):
    lo, hi = iv.wilson(int(np.sum(x)), len(x))
    return dict(value=float(np.mean(x)), lo=float(lo), hi=float(hi))


# --- C. The rover and the post -----------------------------------------------------------------
N_DEMO, T, K = 60, 120, 40                 # demonstrations, steps in a trip (6 s), longest plan (2 s)
PLANS = (1, 5, 10, 20, 30, 40)
SCALE = np.array([3.0, 1.0, 1.0])


def starts(rng, n):
    return np.stack([np.full(n, -3.0), rng.normal(0, 0.1, n), rng.normal(0, 0.05, n)], 1)


def demonstrate(rng, p_left=0.5):
    """Each demonstrator picks a side by personal preference, not because of anything the rover can see."""
    side = np.where(rng.random(N_DEMO) < p_left, 1, -1)
    width, jitter = rng.normal(0.7, 0.05, N_DEMO), rng.normal(0, 0.1, (T + K, N_DEMO))
    return rv.rollout(lambda o, t: rv.detour_expert(o, side, width) + jitter[t], starts(rng, N_DEMO), T + K) | dict(side=side)


class Policies:
    """Learns 'state -> next K turns' in two ways from the same demonstrations: one average, or one plan per side."""
    def __init__(self, demo, rng):
        nt = T // 2
        x = (demo["s"][:T:2] / SCALE).reshape(-1, 3)
        y = np.stack([demo["u"][t:t + K].T for t in range(0, T, 2)]).reshape(-1, K)
        rows = lambda d: (np.arange(nt)[:, None] * N_DEMO + np.asarray(d)).ravel()
        kw = dict(dim=3, width=60, scale=1.5, lam=1e-4)
        # resample whole demonstrations, because steps of one demonstration are not independent
        self.avg = Ensemble(rng, M=M, **kw).fit(x, y, rng, index=[rows(rng.integers(0, N_DEMO, N_DEMO)) for _ in range(M)])
        # two plans: guess the groups, fit each, move every demonstration to the plan that explains it better, repeat
        self.sides = Ensemble(rng, M=2, **kw)
        F, z = [self.sides.features(x, j) for j in (0, 1)], rng.integers(0, 2, N_DEMO)
        for self.rounds in range(1, 50):
            self.sides.c = [ridge(F[j][rows(np.flatnonzero(z == j))], y[rows(np.flatnonzero(z == j))], 1e-4 * nt * (z == j).sum()) for j in (0, 1)]
            new = np.stack([((F[j] @ self.sides.c[j] - y) ** 2).sum(1).reshape(nt, N_DEMO).sum(0) for j in (0, 1)]).argmin(0)
            if (new == z).all(): break
            z = new
        self.z = z
        self.which = Ensemble(rng, M=1, **kw).fit(x, np.tile(z, nt).astype(float), rng, index=[np.arange(len(x))])

    def share(self, o):
        """Estimated share of demonstrators in state o who were in group 1."""
        return np.clip(self.which.members(o / SCALE)[0], 0, 1)

    def plan(self, kind, k, rng, n):
        """A policy that plans k turns, carries them out, then looks again."""
        fixed, memory = rng.integers(0, 2, n), {}
        def act(o, t):
            if t % k == 0:
                q = o / SCALE
                if kind == "average":
                    memory["p"] = np.mean([self.avg.features(q, i) @ c[:, :k] for i, c in enumerate(self.avg.c)], 0)
                else:
                    pick = fixed if kind == "commit" else (rng.random(n) < self.share(o)).astype(int)
                    memory["p"] = np.stack([self.sides.features(q, i) @ c[:, :k] for i, c in enumerate(self.sides.c)])[pick, np.arange(n)]
            return memory["p"][:, t % k]
        return act


KINDS = ("average", "redraw", "commit")


def rover_study(seeds, sets, n, p_left=0.5, plans=PLANS):
    cnt = {(q, k): [] for q in KINDS for k in plans}
    grouped, first = [], None
    for i, s in enumerate(seeds[:sets]):
        rng = np.random.default_rng(s)
        demo = demonstrate(rng, p_left); P = Policies(demo, rng); S0 = starts(rng, n)
        same = (P.z == (demo["side"] > 0)).mean(); grouped.append(max(same, 1 - same))
        for (q, k), c in cnt.items():
            r = rv.rollout(P.plan(q, k, rng, n), S0, T)
            c.append(((r["t_hit"] >= 0).sum(), (r["t_fell"] >= 0).sum()))
            if i == 0 and k == max(plans) and q != "redraw":
                first = (first or {}) | {q: r["s"][:, :40, :2]}
        if i == 0: keep = (demo, P)
    rows = []
    for (q, k), c in cnt.items():
        c = np.array(c); lost = c.sum(1)
        lo, hi = iv.session_wilson(lost, n)
        rows.append(dict(policy=q, plan=k, hit=c[:, 0].sum() / (sets * n), fell=c[:, 1].sum() / (sets * n), lost=lost.sum() / (sets * n),
                         lo=lo, hi=hi, per_set=lost / n))
    return rows, dict(grouped=grouped, sets=sets, n=n), first, keep


def spreads(demo, P):
    """At the start line, for each turn of the plan: how the demonstrators' spread splits up, and what the ensemble's is."""
    y = demo["u"][:K]; side = demo["side"]; q = np.array([[-3.0, 0, 0]]) / SCALE
    L, Rr = y[:, side > 0], y[:, side < 0]; w = (side > 0).mean()
    mean = P.avg.members(q)[:, 0]
    return dict(t=np.arange(K) * rv.DT, total=y.std(1), within=np.sqrt(w * L.var(1) + (1 - w) * Rr.var(1)),
                between=np.sqrt(w * (1 - w)) * abs(L.mean(1) - Rr.mean(1)), left=L.mean(1), right=Rr.mean(1), average=mean.mean(0), sd_e=mean.std(0))


def main():
    t0 = time.time()
    seeds = np.random.SeedSequence(SEED).spawn(8)
    g = [np.random.default_rng(s) for s in seeds]
    R = dict(gear=gear_study(g[0]), more_data=more_data(g[1]), trained=trained_networks(g[2]), cart=cart_study(g[3]))
    # one data set, drawn before anything was looked at, for the pictures and the web page
    u, y = gear_draw(g[4]); e = Ensemble(g[4], M=M).fit(u[:, None], y, g[4], noise=True)
    m, sn, se = e.predict(GRID[:, None])
    R["example"] = dict(u=u, y=y, grid=GRID, sound=gear(GRID), worn=gear(GRID, True), noise=gear_noise(GRID), mean=m, sd_n=sn, sd_e=se, members=e.members(GRID[:, None]))
    rows, info, paths, (demo, P) = rover_study(seeds[5].spawn(20), 20, 200)
    R["rover"] = dict(rows=rows, **info, paths={k: np.round(v, 4) for k, v in paths.items()}, demos=np.round(demo["s"][:T + 1, :, :2], 4), side=demo["side"], spread=spreads(demo, P))
    # answers
    mu3, sd3 = np.array([1.0, 1.2, 1.7]), np.array([.3, .4, .5])
    ex4, info4, _, _ = rover_study(seeds[6].spawn(20), 20, 200, p_left=0.9, plans=(40,))
    p, a, s = .7, .8, .1
    R["answers"] = dict(ex1=dict(mean=mu3.mean(), sd_n=np.sqrt((sd3**2).mean()), sd_e=mu3.std(), total=np.sqrt((sd3**2).mean() + mu3.var())),
        ex2=dict(mean=(2 * p - 1) * a, within=s**2, between=4 * p * (1 - p) * a**2, total=np.sqrt(s**2 + 4 * p * (1 - p) * a**2)),
        ex3=dict(n=100, bias_z=0.05 / (0.2 / np.sqrt(100))), ex4=ex4, ex4_grouped=info4["grouped"])

    # what the web page is checked against: it carries a three-member average to keep the file small
    rng = g[7]
    few = Policies.__new__(Policies); few.__dict__ |= P.__dict__
    few.avg = Ensemble(rng, dim=3, M=3, width=60); few.avg.a, few.avg.b, few.avg.c = P.avg.a[:3], P.avg.b[:3], P.avg.c[:3]
    one = rv.rollout(few.plan("average", 5, rng, 1), starts(rng, 1), T, post=False, cliff=False)
    many = rv.rollout(few.plan("average", 40, rng, 2000), starts(rng, 2000), T)
    web = dict(gear=dict(a=e.a[:, :, 0], b=e.b, u=u, y=y, index=e.index, lam=e.lam, grid=GRID[::10], mean=m[::10], sd_n=sn[::10], sd_e=se[::10]),
        rover=dict(avg=dict(a=P.avg.a[:3], b=P.avg.b[:3], c=np.array(P.avg.c[:3])), sides=dict(a=P.sides.a, b=P.sides.b, c=np.array(P.sides.c)),
                   which=dict(a=P.which.a, b=P.which.b, c=np.array(P.which.c)[:, :, None]), scale=SCALE,
                   test=dict(q=starts(rng, 5), path=one["s"][:, 0], turn=one["u"][:, 0], rate_average=((many["t_hit"] >= 0) | (many["t_fell"] >= 0)).mean())))
    q = web["rover"]["test"]["q"]
    web["rover"]["test"] |= dict(avg=few.avg.members(q / SCALE).mean(0), sides=P.sides.members(q / SCALE), share=P.share(q))
    seconds = time.time() - t0
    output.save("ch05", R, numbers(R), web, seed=SEED, seconds=seconds, sources=["ch05/run.py", "rwr/ensemble.py", "rwr/rover.py", "rwr/intervals.py"])
    print("seconds", round(seconds, 1))


def numbers(R):
    pc = output.pct
    n = {}
    G, C, Q = R["gear"], R["cart"], R["rover"]
    for r in ("data", "hole"):
        for k, name in (("sound", "Sound"), ("worn", "Worn"), ("new", "New"), ("new_worn", "NewWorn")):
            n[f"Gear{name}{r.title()}"] = pc(G[r][k]["value"])
        n[f"GearSdN{r.title()}"], n[f"GearSdE{r.title()}"] = f"{G[r]['sd_n']:.3f}", f"{G[r]['sd_e']:.3f}"
        n[f"GearNoise{r.title()}"] = f"{G[r]['true_noise']:.3f}"
        for w in ("sound", "worn"): n[f"Net{w.title()}{r.title()}"] = pc(R["trained"][r][w]["value"])
        n[f"NetSdE{r.title()}"] = f"{R['trained'][r]['sd_e']:.3f}"
    for x, w in zip(R["more_data"], ("Thirty", "Hundred", "ThreeHundred", "Thousand", "ThreeThousand")):
        for k, a in (("sd_n", "Noise"), ("sd_e_data", "IgnData"), ("sd_e_hole", "IgnHole")): n[f"More{a}{w}"] = f"{x[k]:.3f}"
    n["StopTruth"], n["StopTruthLow"] = f"{C['truth_30']:.2f}", f"{C['truth_15']:.2f}"
    for f, x in C["families"].items():
        F = f.title().replace("_", "")
        for q, w in (("at_15", "Low"), ("at_30", "High")):
            n[f"Cart{F}{w}"], n[f"Cart{F}{w}Sd"] = f"{x[q]['mean']:.2f}", f"{x[q]['sd_e']:.3f}"
            n[f"Cart{F}{w}In"], n[f"Cart{F}{w}Short"] = pc(x[q]["inside"]["value"]), pc(x[q]["short"]["value"])
    words = {1: "One", 5: "Five", 10: "Ten", 20: "Twenty", 30: "Thirty", 40: "Forty"}
    for x in Q["rows"]:
        a = f"{x['policy'].title()}{words[x['plan']]}"
        n[a], n[a + "CI"], n[a + "Fell"], n[a + "Hit"] = pc(x["lost"], 1), output.rng((x["lo"], x["hi"]), 1), pc(x["fell"], 1), pc(x["hit"], 1)
    c = next(np.array(x["per_set"]) for x in Q["rows"] if x["policy"] == "commit" and x["plan"] == 40)
    n["CommitClean"], n["CommitWorst"], n["WorstGrouped"] = str(int((c == 0).sum())), pc(c.max()), pc(min(Q["grouped"]))
    n["CommitWorstLowest"] = pc(min(max(x["per_set"]) for x in Q["rows"] if x["policy"] == "commit"))
    a = next(np.array(x["per_set"]) for x in Q["rows"] if x["policy"] == "average" and x["plan"] == 1)
    n["AvgOneWorst"] = pc(a.max()); n["Sets"], n["Trips"] = str(Q["sets"]), str(Q["n"]); n["TripsAll"] = f"{Q['sets'] * Q['n']:,}".replace(",", "\\,")
    j = int(np.argmin(abs(GRID - 0.35))); n["GearWornMid"], n["GearSoundMid"] = pc(G["by_u"]["worn"][j]), pc(G["by_u"]["sound"][j])
    for w in ("sound", "worn"): n[f"Net{w.title()}HoleCI"] = output.rng((R["trained"]["hole"][w]["lo"], R["trained"]["hole"][w]["hi"]))
    n["NetSets"], n["NetWornMid"] = str(R["trained"]["sets"]), str(R["trained"]["worn_mid"])
    n["CommitBadCI"] = output.rng(iv.wilson(int((c > 0).sum()), len(c)))
    X = R["example"]
    n |= dict(MidMean=f"{X['mean'][j]:.2f}", MidE=f"{X['sd_e'][j]:.2f}", MidN=f"{X['sd_n'][j]:.2f}", MidWorn=f"{X['worn'][j]:.2f}".replace("-", "$-$"), MidSound=f"{X['sound'][j]:.2f}",
              MidErr=f"{(X['mean'][j] - X['worn'][j]) / X['sd_e'][j]:.0f}")
    E = R["answers"]["ex4"]
    for x in E: n[f"Ex{x['policy'].title()}"] = pc(x["lost"], 1)
    s = Q["spread"]; j = int(np.argmax(s["between"]))
    n |= dict(PeakT=f"{s['t'][j]:.2f}", PeakTotal=f"{s['total'][j]:.2f}", PeakWithin=f"{s['within'][j]:.2f}", PeakBetween=f"{s['between'][j]:.2f}",
              PeakE=f"{s['sd_e'][j]:.2f}", PeakLeft=f"{s['left'][j]:.2f}", PeakRight=f"{abs(s['right'][j]):.2f}", PeakAvg=f"{s['average'][j]:+.2f}",
              LeftCount=str(int((Q["side"] > 0).sum())), RightCount=str(int((Q["side"] < 0).sum())))
    return n


if __name__ == "__main__":
    main()
