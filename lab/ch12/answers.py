"""Writes answers/ch12.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]; R = json.loads((L / "results/ch12/results.json").read_text()); A = R["answers"]
pc = lambda x, d=0: f"{100 * x:.{d}f}%"
e1, e2, e3 = A["ex1"], A["ex2"], A["ex3"]; row = lambda x: f"| {pc(x['level'])} | " + ("none: too few calibration walks | 0% | 0% |" if x["tau"] is None else f"{x['tau']:.2f} | {pc(x['caught'])} | {pc(x['false'])} |")
both = [x for x in A["ex4"] if x["tau"] is not None and x["caught"] >= .9 and x["false"] <= .1]
(L.parent / "answers/ch12.md").write_text(f"""# Answers: Chapter 12, A Full Audit and Its Safety Case

**12.1** The observed failure rate is 4 / 100 = 4%.
Ignoring the days, the 95% Wilson interval is {pc(e1["naive"][0], 1)} to {pc(e1["naive"][1], 1)}. The upper end is {"below" if e1["naive"][1] <= .1 else "above"} 10%: the gate would be {"passed" if e1["naive"][1] <= .1 else "not passed"}.
Counting the days: the daily rates 0.1, 0, 0, 0.2, 0, 0, 0, 0.1, 0, 0 have a sample variance of 0.00489, so n_eff = 0.04 x 0.96 / (0.00489 / 10) = {e1["n_eff"]:.0f}. With t = 2.26 the interval is {pc(e1["days"][0], 1)} to {pc(e1["days"][1], 1)}. The upper end is {"below" if e1["days"][1] <= .1 else "above"} 10%: the gate is **{"passed" if e1["days"][1] <= .1 else "not passed"}**.
Reply to the project leader: 4% is what we saw, and the gate asks what the truth could still be. With failures bunched on a few days, a rate above 10% is not ruled out.

**12.2** A clean test of n independent walks supports "at most p" with error rate alpha if (1 - p)^n <= alpha, so n >= ln(alpha) / ln(1 - p).

| Limit p | 95% confidence | 97.5% confidence |
|---|---|---|
| 5% | {e2["0.05"]["0.05"]} | {e2["0.05"]["0.025"]} |
| 1% | {e2["0.01"]["0.05"]} | {e2["0.01"]["0.025"]} |
| 0.1% | {e2["0.001"]["0.05"]} | {e2["0.001"]["0.025"]} |

At ten walks a day the last row takes about {e2["0.001"]["0.05"] / 10:.0f} to {e2["0.001"]["0.025"] / 10:.0f} days, and only if walks on one day were independent. Testing alone cannot carry a claim much stronger than one in a hundred.

**12.3** If every attempt has a 5% chance of passing by luck, K independent attempts pass at least once with probability 1 - 0.95^K: 2 attempts {pc(e3["2"], 1)}, 5 attempts {pc(e3["5"], 1)}, 10 attempts {pc(e3["10"], 1)}.
Using alpha / K at each of K attempts keeps the total at or below alpha, because the chance of at least one lucky pass is no more than the sum of the separate chances. A team that does not know K in advance can spend half of what is left each time: alpha/2, alpha/4, alpha/8 and so on, which adds up to less than alpha. The safety case should list every attempt, since the reader cannot otherwise know K.

**12.4** Threshold set on the {R["tau"]["n"]} usable calibration walks, then applied to the 300 stand-in walks of C alone:

| False alarms accepted | Threshold | Falls caught in time | False alarms seen |
|---|---|---|---|
""" + "\n".join(row(x) for x in A["ex4"]) + f"""

{"At " + ", ".join(pc(x["level"]) for x in both) + " both gates would have passed on these walks." if both else "No level passes both gates (at least 90% caught, at most 10% false)."} Whatever the table shows, choosing the level from it uses the test walks as calibration data. The chosen level would need a fresh set of days before it could support a claim.
""", encoding="utf-8")
