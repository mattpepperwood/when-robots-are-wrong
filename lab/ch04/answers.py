"""Writes answers/ch04.md from results.json, so the answers cannot drift from the lab."""
import json, math
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch04/results.json").read_text()); A = R["answers"]; e1, e2, e4 = A["ex1"], A["ex2"], A["ex4"]
pc = lambda x, d=0: f"{100 * x:.{d}f}%"
rows2 = "\n".join(f"| {c} | {.16 / 40 * (1 - s):.5f} | {40 / (1 - s):.0f} |" for c, s in zip(e2["corr"], e2["saving"]))
name = dict(none="none", grip="grip", delay="delay", noise="sensor error")
rows4 = "\n".join(f"| {name[k]} | {pc(e4[k]['rate'], 1)} | {e4[k]['corr']:.3f} |" for k in name)
rate = min(("grip", "delay", "noise"), key=lambda k: abs(e4[k]["rate"] - e4["real"]["rate"])); cor = max(("grip", "delay", "noise"), key=lambda k: e4[k]["corr"])
same = "The same repair wins on both counts here." if rate == cor else "The two questions have different answers."
(L.parent / "answers/ch04.md").write_text(f"""# Answers: Chapter 4, Simulation as Evidence

**4.1** The observed rate is 8/50 = 16%. The correction is 6% - 10% = -4 points.
With a weight of 1 the estimate is **{pc(e1['ppi'])}**; with 0.5 it is **{pc(e1['half'])}**.
The simulator found the 50 real objects harder than usual, so the real sample was probably an unlucky one and the estimate moves down.
The 6% is the failure rate of the simulator. A thousand simulated objects pin that number down well and say nothing about how far it lies from the gripper's own rate. For the 50 objects where both are known, the simulator said 10% and the gripper delivered 16%.

**4.2** The variance is 0.16 / 40 x (1 - correlation squared), and it equals that of 40 / (1 - correlation squared) real trials alone:

| Correlation | Variance | Real trials worth |
|---|---|---|
{rows2}

The gain goes with the square of the correlation. A "fairly good" simulator, with a correlation of 0.6, is worth about 22 extra trials, and one with 0.3 is worth 4. Only the step from good to excellent brings large savings.

**4.3** With a weight of 1 the bracket is Var(Y) - 2 Cov(Y, Ysim) + Var(Ysim). Without a simulator it is Var(Y). The weight 1 helps only if **2 Cov(Y, Ysim) > Var(Ysim)**. If the covariance is zero, the simulator adds its whole variance and the estimate gets worse. It stays unbiased. (With a finite number N of simulated trials the simulator's variance counts a factor 1 + n/N more, so the condition becomes 2 Cov > Var x (1 + n/N).)

**4.4** Policy B, repairing one fault of the simulator at a time. The floor's failure rate is {pc(e4['real']['rate'], 1)}.

| Repaired | Failure rate in the simulator | Correlation (speed and reading copied) |
|---|---|---|
{rows4}

Closest failure rate: repair the **{name[rate]}**. Highest correlation: repair the **{name[cor]}**. {same}
A repair can bring the average closer without telling the simulator much more about *which* trials are dangerous, and only the second matters for the combined estimate.
To reproduce it, use `World(grip=.47)`, `World(delay=.03)` and `World(noise=.07)` from `rwr/worlds.py`, with `rate` for the first column and `table` averaged over grip for the second.
""", encoding="utf-8")
