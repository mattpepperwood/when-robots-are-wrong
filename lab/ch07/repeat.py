"""Repeats the chapter 7 study with two other seeds:  python ch07/repeat.py  (then run.py, which reads the summary).

The rates move from one draw of demonstration sets to the next. This says by how much. Writes results/ch07/repeat.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import run
from rwr.output import _plain

SEEDS = (302612271, 302612272)


def growth(errors):
    """Error on the policy's own states after ten seconds, as a multiple of its start; both averaged over one second."""
    g = np.convolve(errors, np.ones(20) / 20, "valid")
    return float(g[190] / g[0])


def main():
    out = []
    with ProcessPoolExecutor(4) as pool:
        for s in SEEDS:
            seeds = np.random.SeedSequence(s).spawn(4)
            I = run.imitation(seeds[0].spawn(run.SETS), pool); M, _ = run.monitoring(seeds[2].spawn(run.W_SETS), pool)
            out.append(dict(seed=s, smooth={k: x["lost"] for k, x in I["tests"]["smooth"].items()}, growth={k: growth(g[1]) for k, g in I["grow"].items()},
                falls={k: x["n"] for k, x in M["falls"].items()}, together={k: M["table"][k]["any"][5]["saved"] for k in run.EVENTS[1:]},
                knock_one_second=M["table"]["knock"]["prediction"][5]["by_delay"][10]))
    (run.LAB / "results/ch07/repeat.json").write_text(json.dumps(_plain(out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
