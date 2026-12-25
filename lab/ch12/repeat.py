"""Do the main findings depend on the training seed? Trains A, B, C and D again from three other seeds and tests each on the
stand-in and in the simulator, without monitor or fallback. CPU, 4 processes, about 20 minutes per seed:  python ch12/repeat.py
Results are saved after every seed in results/ch12/repeat.json. It decides no gate. run.py reads the file if it is there.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(LAB), str(LAB / "ch12")]
from rwr import intervals as iv, walker as wk
import train as tr, watch as sk

SEEDS, TEST_SEED = (301, 302, 303), 20261255


def test_walk(job):
    th, c = job; r = wk.trial(np.array(th), c["w"], c["push"], seed=c["seed"]); return sk.outcome(r), r["dist"], r["fell"], round(c["push"][0][0] / wk.DT)


def main():
    out, path = {}, LAB / "results/ch12/repeat.json"
    with ProcessPoolExecutor(4) as ex:
        for seed in SEEDS:
            t0 = time.time(); q = np.random.SeedSequence(seed).spawn(5); g = lambda i: np.random.default_rng(q[i])
            runs = [tr.cem(ex, np.random.default_rng(s), wk.THETA0, 1.5 * wk.SCALE, tr.walks(2, lambda rng: wk.SIM, False), tr.walk_score, tr.ROUNDS1, "first") for s in q[0].spawn(tr.STARTS)]
            check = tr.walks(40, wk.draw_day, False)(np.random.default_rng(q[0].spawn(1)[0])); first = runs[int(np.argmax([tr.walk_score((m, check)) for m, _ in runs]))][0]; P = {}
            for k, pushed, i in (("A", True, 1), ("B", False, 2)): P[k] = tr.cem(ex, g(i), first, .6 * wk.SCALE, tr.walks(tr.TRIALS, wk.draw_day, pushed), tr.walk_score, tr.ROUNDS2, k)[0]
            for k, world, i in (("C", wk.draw_varied, 3), ("D", wk.draw_day, 4)): P[k] = tr.cem(ex, g(i), P["A"], .8 * wk.SCALE, tr.walks(tr.TRIALS_CD, world, True), tr.walk_score, tr.ROUNDS_CD, k)[0]
            out[seed] = {}
            for world, real in (("sim", False), ("real", True)):
                cs = sk.conditions(np.random.default_rng(TEST_SEED), real, 30, 10)
                for k, th in P.items():
                    r = list(ex.map(test_walk, [(th.tolist(), c) for c in cs], chunksize=10)); fell = np.array(["fall" in x[0] for x in r]); lo, hi = iv.session_wilson(fell.reshape(30, 10).sum(1), 10)
                    out[seed].setdefault(k, dict(theta=th.tolist()))[world] = dict(falls=int(fell.sum()), n=300, lo=float(lo), hi=float(hi), complete=sum(x[0] == "complete" for x in r), before_push=sum(0 <= x[2] < x[3] for x in r), dist=float(np.median([x[1] for x, f in zip(r, fell) if not f])) if (~fell).any() else None)
            path.write_text(json.dumps(out, indent=1)); print(seed, round(time.time() - t0), "s", {k: (v["sim"]["falls"], v["real"]["falls"], v["real"]["complete"], v["real"]["dist"]) for k, v in out[seed].items()}, flush=True)


if __name__ == "__main__": main()
