"""Trains the walker's policies with the cross-entropy method. CPU, 4 processes, about 12 minutes each:
   python ch12/train.py        A, B and the fallback of the first audit
   python ch12/train.py 2      C, D and the fallback of the second audit, which start from A

A  candidate: practised with pushes          B  baseline: the same method and budget, practised without pushes
brace  the fallback: practised from walks interrupted at random moments
C  A, practised further in many varied simulators      D  A, practised further in the original one
Writes results/ch12/policies.json and policies2.json (parameters, learning curves, provenance). run.py only reads that file.
Practice uses the simulator's days only, never the stand-in for reality, and its own seeds.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import hashlib, json, platform, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, mujoco
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr import walker as wk

SEED, SEED2 = 20261232, 20261235
ROUNDS_CD, TRIALS_CD = 24, 8
STARTS, ROUNDS1, ROUNDS2, ROUNDS3, POP, ELITE, TRIALS = 3, 16, 20, 16, 64, 10, 6
BRACE0, BRACE_SD = np.array([.9, 1.1, -.1, 1.1, .2, 100., 10., 0.]), np.array([.25, .3, .25, .3, .15, 80., 8., .08])


def hashes():
    return {f: hashlib.sha256((LAB / f).read_bytes()).hexdigest() for f in ("ch12/train.py", "rwr/walker.py")}


def walk_score(job):
    th, conditions = job; s = 0
    for w, push, seed in conditions:
        r = wk.trial(th, w, push, seed=seed); alive = 1 if r["fell"] < 0 else r["fell"] / (wk.SECONDS / wk.DT)
        s += alive + (r["fell"] < 0) * (1 - min(1, abs(r["dist"] / wk.SECONDS - .6)))      # stay up, and cover 0.6 m/s
    return s / len(conditions)


def one_walk(job):
    th, w, push, seed = job
    return dict(wk.trial(th, w, push, seed=seed, log=True), w=w, push=push, seed=seed)


def brace_score(job):
    """Continue recorded walks with the fallback from a chosen step on; 1 if it stays up, less if it ends restless."""
    phi, cases = job; s = 0
    for L, at in cases:
        r = wk.trial(None, L["w"], L["push"], seconds=wk.SECONDS, seed=L["seed"], brace=phi, brace_at=at, begin=(at, L), stop=at + 250)
        s += 1 - .3 * min(r["calm"], 1) if r["fell"] < 0 else .5 * (r["fell"] - at) / 250 - .1 * max(r["hit"], 0)
    return s / len(cases)


def cem(ex, rng, mu, sd, draw, score, rounds, label):
    curve, floor = [], .08 * sd
    for i in range(rounds):
        cond = draw(rng); P = np.r_[mu[None], mu + sd * rng.normal(size=(POP - 1, len(mu)))]
        f = np.array(list(ex.map(score, [(p, cond) for p in P], chunksize=4)))
        e = P[np.argsort(-f)[:ELITE]]; mu, sd = e.mean(0), e.std(0) + floor
        curve.append([float(f[0]), float(np.sort(f)[-ELITE:].mean())]); print(label, i, np.round(curve[-1], 3), flush=True)
    return mu, curve


def walks(k, draw_world, pushed):
    return lambda rng: [(draw_world(rng), [wk.draw_push(rng)] if pushed else [], int(rng.integers(2**31))) for _ in range(k)]


def train_brace(ex, seed, th, draw_world):
    """The fallback, practised from walks of the finished policy at random moments in the first 0.6 s after a push."""
    rng = np.random.default_rng(seed)
    logs = list(ex.map(one_walk, [(th, draw_world(rng), [(t, 1.5 * j)], int(rng.integers(2**31))) for t, j in (wk.draw_push(rng) for _ in range(300))]))
    def moments(rng):
        c = []
        for i in rng.integers(0, len(logs), 16):
            L = logs[i]; at = round((L["push"][0][0] + rng.uniform(0, .6)) / wk.DT); at = min(at, len(L["q"]) - 15); at = max(at, 1)
            c.append(({k: (L[k] if k in ("w", "push", "seed") else L[k][:at + 1]) for k in ("w", "push", "seed", "q", "v", "o", "warm")}, at))
        return c
    mu, curve = cem(ex, rng, BRACE0, BRACE_SD, moments, brace_score, ROUNDS3, "brace"); return dict(phi=mu.tolist(), curve=curve)


def write(name, out, code, t0, seed, **kw):
    out["record"] = dict(command="python ch12/train.py" + (" 2" if "2" in name else ""), seed=seed, **kw, population=POP, elite=ELITE, seconds=round(time.time() - t0, 1),
        finished_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__, source_sha256=code)
    p = LAB / "results/ch12"; p.mkdir(parents=True, exist_ok=True); (p / name).write_text(json.dumps(out, indent=1)); print(out["record"]["seconds"], "s")


def main2():
    t0 = time.time(); seeds = np.random.SeedSequence(SEED2).spawn(3); code = hashes(); out = {}
    th = np.array(json.loads((LAB / "results/ch12/policies.json").read_text())["A"]["theta"])
    with ProcessPoolExecutor(4) as ex:
        for name, world, s in (("C", wk.draw_varied, seeds[0]), ("D", wk.draw_day, seeds[1])):
            mu, curve = cem(ex, np.random.default_rng(s), th, .8 * wk.SCALE, walks(TRIALS_CD, world, True), walk_score, ROUNDS_CD, name)
            out[name] = dict(theta=mu.tolist(), curve=curve)
        out["brace"] = train_brace(ex, seeds[2], np.array(out["C"]["theta"]), wk.draw_varied)
    out |= dict(A=out["C"], B=out["D"])          # run.py calls the candidate A and the baseline B in either audit
    write("policies2.json", out, code, t0, SEED2, rounds=ROUNDS_CD, trials_per_candidate=TRIALS_CD)


def main():
    t0 = time.time(); seeds = np.random.SeedSequence(SEED).spawn(4); out = {}
    code = hashes()
    with ProcessPoolExecutor(4) as ex:
        # 1. Learn to walk on the nominal floor, from three starts; keep the best on fresh trials. Shared by A and B.
        runs = [cem(ex, np.random.default_rng(s), wk.THETA0, 1.5 * wk.SCALE, walks(2, lambda rng: wk.SIM, False), walk_score, ROUNDS1, "first") for s in seeds[0].spawn(STARTS)]
        test = walks(40, wk.draw_day, False)(np.random.default_rng(seeds[0].spawn(1)[0])); val = [walk_score((mu, test)) for mu, _ in runs]
        first = runs[int(np.argmax(val))][0]; out["first"] = dict(theta=first.tolist(), starts=val, curves=[c for _, c in runs]); print("starts", np.round(val, 3))
        # 2. The same budget again on the simulator's days: A with pushes, B without
        for name, pushed, s in (("A", True, seeds[1]), ("B", False, seeds[2])):
            mu, curve = cem(ex, np.random.default_rng(s), first, .6 * wk.SCALE, walks(TRIALS, wk.draw_day, pushed), walk_score, ROUNDS2, name)
            out[name] = dict(theta=mu.tolist(), curve=curve)
        out["brace"] = train_brace(ex, seeds[3], np.array(out["A"]["theta"]), wk.draw_day)
    write("policies.json", out, code, t0, SEED, starts=STARTS, rounds=[ROUNDS1, ROUNDS2, ROUNDS3], trials_per_candidate=TRIALS)


if __name__ == "__main__": main2() if "2" in sys.argv[1:] else main()
