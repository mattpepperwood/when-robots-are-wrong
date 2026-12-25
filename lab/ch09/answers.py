"""Writes answers/ch09.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch09/results.json").read_text()); A = R["answers"]; a, b, c = A["ex1"], A["ex2"], A["ex3"]
g = {(r["gain"], r["assumed"]): r for r in A["ex4"]}; pc = lambda x: f"{100 * x:.0f}%"
(L.parent / "answers/ch09.md").write_text(f"""# Answers: Chapter 9, Safety Filters

**9.1** In the worst case the speed after the step is v+ = 3 + (2 + 0.5) x 0.01 = **{a["next"]:.3f} m/s**. The left side of the condition is v+ T + d_stop(v+) = **{a["uses"]:.2f} m**.
The cart needs d_stop(3) = {a["need"]:.2f} m now, so the spare floor is h = 1.2 - {a["need"]:.2f} = {a["h"]:.2f} m.
With kappa = 1 it may commit to all {a["allowed_one"]:.1f} m, so the push **is allowed**. With kappa = 0.1 it may commit to {a["need"]:.2f} + 0.1 x {a["h"]:.2f} = {a["allowed_tenth"]:.2f} m, so the push **is not allowed**. The filter returns about {a["limit_tenth"]:.1f} m/s^2, which is already gentle braking.

**9.2** The rule is safe while v <= 2bT / kappa. At 0.01 s that is **{b["vmax"]["0.03"]:.1f} m/s**, and at 0.02 s it is **{2 * b["vmax"]["0.03"]:.1f} m/s**.
So the slower computer is the safer of the two with this rule, which is the opposite of what one would hope. The reason is that kappa belongs to a time step: with half as many steps the cart may use its distance only half as fast. Its speed limit is kappa d / T, which is 3d per second at 0.01 s and 1.5d per second at 0.02 s. It pays by slowing down twice as far from the wall and creeping in for twice as long.

**9.3** At a steady 3 m/s the filter overestimates the distance by 3 x 0.1 = **{c["move"]:.1f} m**.
In the worse case the speed has grown by 2.5 x 0.1 to **{c["faster"]:.2f} m/s**, and the cart has travelled about 3.125 x 0.1 = **{c["worst_move"]:.2f} m**. The filter also believes that the cart is slower than it is. The missing stopping distance is d_stop(3.25) - d_stop(3) = {c["extra"]:.2f} m. The margin must cover both: about **{c["worst_move"] + c["extra"]:.2f} m**. Rolling the reading forward is much cheaper than carrying that margin all the time.

**9.4** Our result, with a filter that assumes a grip of 80%:

| Floor delivers | 80% | 70% | 50% |
|---|---|---|---|
| Angles at which the rover falls | {pc(g[.8, .8]["fell"])} | {pc(g[.7, .8]["fell"])} | {pc(g[.5, .8]["fell"])} |

A small error in the assumed grip already matters, because the steep angles use up the whole circle. Assuming 50% (`grip=0.5` in `rover_filter`) is safe on the 50% floor: {pc(g[.5, .5]["fell"])} fall. The price is that the filter acts earlier on every floor. Heading for the edge at about 48 degrees it steps in at {g[.8, .5]["starts"]:.2f} m in place of {g[.8, .8]["starts"]:.2f} m, and on a good floor that room was not needed.
""", encoding="utf-8")
