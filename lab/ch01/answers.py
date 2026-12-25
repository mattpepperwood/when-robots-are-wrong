"""Writes answers/ch01.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch01/results.json").read_text()); A = R["answers"]
def verdict(q):
    b, t = q["d"] >= q["need"], q["d"] >= q["true"]
    return {(1, 1): "right: safe", (0, 0): "right: too late", (1, 0): "**false-safe**", (0, 1): "false-unsafe"}[b, t]
rows = "\n".join(f"| {n} | {q['d']:.2f} m, {q['v']:.1f} m/s | {q['need']:.2f} m | {'can stop' if q['d'] >= q['need'] else 'cannot'} | {q['true']:.2f} m | {verdict(q)} |" for n, q in zip("abcd", A["ex1"]))
ex4 = "\n".join(f"| {k} m/s | {100 * q['fsv']:.1f}% | {100 * q['fuv']:.1f}% |" for k, q in A["ex4"].items())
q = A["ex1"][2]
(L.parent / "answers/ch01.md").write_text(f"""# Answers: Chapter 1, The Robot That Was Sure

**1.1** The believed distance is v^2 / (2 x 4.4).

| | State | Believes it needs | Believes it | Truly needs | Verdict |
|---|---|---|---|---|---|
{rows}

Only (b) is false-safe. In (c) the cart is lost, and its model agrees. In (d) the model is badly wrong about the distance, and it does not matter, because there is room for both. The false-safe states at 3.5 m/s are those between {q["need"]:.2f} m and {q["true"]:.1f} m from the wall. A cart 1.6 m away is one of them: it believes it has {100 * (1.6 - q["need"]):.0f} cm to spare and is {100 * (q["true"] - 1.6):.0f} cm short.

**1.2** If only a broken vase is a failure, 48 of 50 succeed: 96%. If anything but a clean room is a failure, 38 of 50 succeed: 76%. The first suits somebody asking whether the robot may be left alone in a furnished flat. The second suits somebody who wants a clean floor.
A fair report: "50 trials: 38 rooms finished, 7 flat batteries, 3 stuck, 2 vases broken. It broke something in 2 of 50 trials and did the job in 38 of 50." Adding the intervals of Chapter 2 would make it better still.

**1.3** One good answer: the distance between the present speed and the fastest speed in its recordings. At 3.6 m/s that is 1.4 m/s, far outside its experience, so it should warn. (Chapters 7 and 10 build on this idea.)
It stays silent when something else changes that the recordings do not list. If the cart carries a heavy load, or the floor is wet, it may crash at 2 m/s, a speed it has seen many times. A warning can only watch the quantities it was given.

**1.4** Our run, with 400 fitted lines per row, 60 stops each:

| Recorded stops up to | False-safe area | False-unsafe area |
|---|---|---|
{ex4}

The false-safe area shrinks and the false-unsafe area grows. Neither reaches zero, even with data at every speed. The truth bends and a straight line cannot, so the line is too low at some speeds and too high at others. More data cures a gap. It does not cure a model of the wrong shape.
""", encoding="utf-8")
