"""Writes answers/ch02.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch02/results.json").read_text()); A = R["answers"]; B = R["designs"][2]
pc = lambda x, d=0: f"{100 * x:.{d}f}%"
e1, e3, e4 = A["ex1"], A["ex3"], A["ex4"]
(L.parent / "answers/ch02.md").write_text(f"""# Answers: Chapter 2, How Many Trials?

**2.1** With k = 2, n = 20 and z = 1.96, the Wilson interval is **{pc(e1[0], 1)} to {pc(e1[1], 1)}**.
A better sentence: "2 failures in 20 trials; the 95% Wilson interval for the failure rate is {pc(e1[0])} to {pc(e1[1])}, assuming independent trials."

**2.2** We need 0.99^n to be at most 0.05, so n is at least ln 0.05 / ln 0.99 = 298.1, which means **{A["ex2"]} trials**.
With all trials on one day, the step that fails is writing the chance of a clean record as (1 - p)^n. That multiplies probabilities of independent events, and trials sharing a day are not independent. The clean record may only show that it was a good day.

**2.3** Using n_eff = n / (1 + (m - 1) r) with r = 0.3:

| Plan | Trials | Effective trials |
|---|---|---|
| Now: 8 days x 6 | 48 | {e3["base"]:.1f} |
| Two more days: 10 x 6 | 60 | {e3["sessions"]:.1f} |
| Four more trials a day: 8 x 10 | 80 | {e3["trials"]:.1f} |

Two more days add 12 trials and beat 32 extra trials on the old days. Eight days can never give more than 8 / 0.3 = {e3["ceiling"]:.1f} effective trials.

**2.4** Change `cart.MU_SD` to 0.10, or pass `sd=0.10` to `evaluate` and `true_rate` in `ch02/run.py`. Our run, with 10,000 evaluations of five days by ten trials:

| | Standard deviation 0.055 | Standard deviation 0.10 |
|---|---|---|
| True failure rate | {pc(R["cart"]["p"], 1)} | {pc(e4["p"], 1)} |
| Correlation r | {R["cart"]["icc"]:.2f} | {e4["icc"]:.2f} |
| Coverage, ignoring days | {pc(B["wilson"]["value"])} | {pc(e4["wilson"]["value"])} |
| Coverage, counting days | {pc(B["session_wilson"]["value"])} | {pc(e4["session_wilson"]["value"])} |

The failure rate rises because slippery days add more crashes than grippy days can remove. The days differ more, so r rises, and ignoring them costs more.
""", encoding="utf-8")
