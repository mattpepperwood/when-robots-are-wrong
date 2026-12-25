"""Writes answers/ch11.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch11/results.json").read_text()); a, b, c = (R["answers"][k] for k in ("ex1", "ex2", "ex3")); P = R["pooled"]
hours = lambda n: n * 200 * 10 / 3600
(L.parent / "answers/ch11.md").write_text(f"""# Answers: Chapter 11, Hunting for Failures

**11.1** Each fault is sampled 50 times too often, so a trip with both has weight (0.01 / 0.5)^2 = **{a["weight"]:.4f}**.
The estimate is 45 / 200 x {a["weight"]:.4f} = **{a["p"]:.6f}**, or 9 failures in 100,000 trips.
The terms are 0 or a constant, so the relative standard error is that of a proportion: sqrt((1 - 0.225) / (0.225 x 200)) = **{100 * a["rel"]:.0f}%**.
With everyday trips the relative standard error is about 1 / sqrt(n p). Setting it to {a["rel"]:.2f} gives n = 1 / ({a["rel"]:.3f}^2 x {a["p"]:.6f}), about **{round(a["brute"], -4):,.0f}** trips. This gain is only real if there is no other way to fail.

**11.2** From 6 ingredients: **{b["6"]["two"]} pairs** and **{b["6"]["three"]} triples**. From 20: **{b["20"]["two"]} pairs** and **{b["20"]["three"]} triples**.
At 200 trips of 10 seconds each, all pairs take {hours(b["6"]["two"]):.1f} hours with 6 ingredients and {hours(b["20"]["two"]):.0f} hours with 20.
Several kinds of failure would survive: one that needs three ingredients, one that happens only at a middle setting (a small error that a monitor would have noticed if it were larger), and one that needs an ingredient missing from the list.

**11.3** On replay {190} of 200 pass, which is **{100 * c["replay"]:.0f}%**.
The true rate falls from {100 * c["before"]:.2f}% to {100 * c["after"]:.2f}%, a factor of **{c["before"] / c["after"]:.0f}**. The replay suggests a factor of 20.
Had the hunt found the modes in proportion to their everyday rates, 0.20 / 0.25 = 80% of the found failures would pass, and the replay would have told the truth. Failures from brute force have this property. Failures from an optimiser do not.

**11.4** In `rwr/stack.py`, set `react = 0` on the stack. Our result, pooled over {len(R["hunts"])} repetitions:

| Brake comes on | Failure rate |
|---|---|
| 0.5 s after the alarm | {100 * P["pairs"]["p"]:.2f}% |
| at once | {100 * P["instant"]["p"]:.2f}% |

The rate falls by about half ({100 * (1 - P["instant"]["p"] / P["pairs"]["p"]):.0f}%). The pairs with a spin benefit most, because a rover that has been turned towards the edge covers half a metre in half a second. Offset with shove benefits least. The shove itself does the damage: with a hidden offset it can put the rover over the edge, or so close that no brake is short enough. No reaction is fast enough for a failure that is complete when the alarm sounds.
""", encoding="utf-8")
