"""Writes answers/ch08.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch08/results.json").read_text()); A = R["answers"]; e1, e2, e3, e4 = A["ex1"], A["ex2"], A["ex3"], A["ex4"]
near = next(r for r in R["rules"] if r["rule"] == "nearest" and r["cell"] == .05)
cell = lambda x: f"{x:.0f}"
(L.parent / "answers/ch08.md").write_text(f"""# Answers: Chapter 8, Safe Sets

**8.1** With b = {R["exact"]["brake"]:.1f}, the cart needs 2.5^2 / (2b) = **{e1["need"]:.2f} m** and has 0.75 m, so the state is **safe**.
At 0.5 m the highest safe speed solves v^2 / (2b) = 0.5, so v = **{e1["vmax"]:.1f} m/s**.
With a limit of 1, b falls to 3.9 and the cart needs {e1["need_weak"]:.2f} m, so the same state is **unsafe**. Nothing about the cart changed, only what we are willing to assume about the world.

**8.2** The values at d = 3, sweep by sweep:

| | v = 0 | v = 1 | v = 2 | v = 3 |
|---|---|---|---|---|
| V0 | 3 | 3 | 3 | 3 |
| V1 | 3 | 3 | 2 | 1 |
| V2 and after | {cell(e2[3][0])} | {cell(e2[3][1])} | {cell(e2[3][2])} | {cell(e2[3][3])} |

The value at v = 3 stops changing after **two sweeps**. The formula is V(d, v) = d - v(v - 1)/2, because the cart still covers (v - 1) + (v - 2) + ... + 0. It satisfies the equation: V(d - (v - 1), v - 1) = d - (v - 1) - (v - 1)(v - 2)/2 = d - v(v - 1)/2.

**8.3** The cart moves v x 0.01 per step, and is put back where it was if that is less than half a cell, 0.025 m. So it never gets closer below **{e3["freeze"]:.1f} m/s**. In the table the row for 0.05 has {100 * near["fsv"]:.1f}% false-safe: every truly unsafe state below that speed is called safe, and some above it as well, since a cart that slows down gets stuck later.
At 0.5 m/s the decision must be held for at least 0.025 / 0.5 = **{e3["hold"]:.2f} s**.
Longer steps are no complete cure because rounding to the nearest node still moves the cart by up to half a cell in either direction, so errors on the unsafe side remain. The controller also reacts less often.

**8.4** Set `E_MAX = 1.0` in `rwr/safeset.py`, or call the functions with braking B0 - 1.0. Our result:

| | Limit 0.5 | Limit 1.0 |
|---|---|---|
| Unsafe share of the region | {100 * R["exact"]["unsafe"]:.1f}% | {100 * e4["unsafe"]:.1f}% |
| Stopping distance from 3 m/s | {R["exact"]["at"]["3"]:.2f} m | {e4["stop3"]:.2f} m |

A team that assumes 0.5 where the truth is 1.0 has **{100 * e4["fsv"]:.1f}%** of the region false-safe, which is the difference between the two unsafe shares.
""", encoding="utf-8")
