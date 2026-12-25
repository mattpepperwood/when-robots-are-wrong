"""Writes answers/ch07.md from results.json."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch07/results.json").read_text()); a, b, c, M = R["answers"]["ex1"], R["answers"]["ex2"], R["answers"]["ex3"], R["monitors"]
pc = lambda x, d=0: f"{100 * x:.{d}f}%"
row = lambda k: "| " + k + " | " + " | ".join(f"{pc(M['ahead'][k][s]['alarmed'] / M['trips'])} / {pc(M['ahead'][k][s]['saved'] / M['ahead'][k][s]['falls'])}" for s in ("1", "10", "30")) + " |"
(L.parent / "answers/ch07.md").write_text(f"""# Answers: Chapter 7, Noticing the Unfamiliar

**7.1** Starting from zero, the offset after n steps is 0.01 (1 + g + ... + g^(n-1)), where g is the growth factor.

| Growth factor | Offset after 100 steps | First step at 0.5 m or more |
|---|---|---|
| 0.95 | {a["at100"]["0.95"]:.3f} m, close to its limit 0.01 / 0.05 = {a["limit"]:.1f} m | never |
| 1.00 | {a["at100"]["1.0"]:.1f} m | {a["reach"]["1.0"]} |
| 1.05 | {a["at100"]["1.05"]:.0f} m on paper | {a["reach"]["1.05"]} |

A test on the driver's own states would have measured the nudge of 0.01 m, which is the same in all three. Only what happens to an existing offset differs, and that decides whether the rover stays on the path.

**7.2** With no recovery, the expected number of wrong steps is the sum of 1 - 0.999^t for t = 1 to H: **{b["100"]["exact"]:.1f}** for H = 100 and **{b["400"]["exact"]:.1f}** for H = 400. The approximation 0.001 H^2 / 2 gives 5 and 80. It overshoots for the longer trip because the chance of having slipped cannot grow in a straight line for ever. With immediate recovery the numbers are {b["100"]["recover"]:.1f} and {b["400"]["recover"]:.1f}. A trip four times as long has about {b["400"]["exact"] / b["100"]["exact"]:.0f} times as many wrong steps without recovery, and 4 times as many with it.

**7.3** The chance of at least one false alarm in 400 independent steps is 1 - 0.99^400 = **{pc(c["trip"], 1)}**. For 5% per trip, each step may raise a false alarm with probability 1 - 0.95^(1/400) = **{c["step"]:.6f}**, about one step in {1 / c["step"]:.0f}. Neighbouring steps look alike, so false alarms come in clusters. The independence assumption then makes the true rate per trip lower than calculated and the threshold stricter than necessary. Setting the threshold from the largest score of each whole normal trip, as the chapter does, needs no such assumption.

**7.4** Change `LOOKS` in `ch07/run.py`. Each cell shows trips with an alarm / falls prevented, with every threshold reset to 5% of normal trips:

| Event | 1 step ahead (0.05 s) | 10 steps (0.5 s) | 30 steps (1.5 s) |
|---|---|---|---|
{row("knock")}
{row("slip")}
{row("drift")}
{row("stuck")}

Sudden changes are caught at every length. The slow drift is different: over one step it is a few millimetres and drowns in the bumps of the floor. Over 1.5 s the drift adds up in a straight line, while the bumps partly cancel, so it stands out better. Even then some falls are missed.
""", encoding="utf-8")
