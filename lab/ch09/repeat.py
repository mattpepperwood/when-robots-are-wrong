"""Repeats the rover study of chapter 9 with two other seeds:  python ch09/repeat.py  (then run.py, which reads the summary).

The rates rest on 16 trained policies, so they move from one set of policies to the next. This says by how much.
Writes results/ch09/repeat.json.
"""
import json
import numpy as np
import run

SEEDS = (1111, 2222)


def main():
    out = []
    for s in SEEDS:
        P = run.laps(np.random.SeedSequence(s).spawn(8)[3].spawn(run.R_SETS))
        out.append(dict(seed=s) | {k: {j: P[k][j]["rate"] for j in ("fell", "lost", "away")} for k in run.RUNS})
    (run.LAB / "results/ch09/repeat.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
