"""Writes answers/ch10.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch10/results.json").read_text()); A = R["answers"]; a, b, c, d = (A[f"ex{i}"] for i in (1, 2, 3, 4)); N = R["learners"]["net"]
p = lambda q: f"{100 * q['mean']:.1f}% ({100 * q['lo']:.1f}% to {100 * q['hi']:.1f}%)"
(L.parent / "answers/ch10.md").write_text(f"""# Answers: Chapter 10, When the Model Is Learned

**10.1** Believed: 4^2 / (2 x 4.4) = **{a["model"]:.2f} m**.
True: 3^2 / (2 x 4.4) + (4^2 - 3^2) / (2 x 2.4) = 1.02 + 1.46 = **{a["truth"]:.2f} m**.
At 2 m the model says "safe" and the truth says "unsafe", so the state **is false-safe**. The strip is {a["truth"]:.2f} - {a["model"]:.2f} = **{a["truth"] - a["model"]:.2f} m** wide at this speed.

**10.2** The assumed braking must not exceed the truth: mean - rho x sigma_e <= 2.95.
Networks: (4.7 - 2.95) / 0.8 = **{b["net"]:.1f}**. Lines: (4.9 - 2.95) / 0.17 = **{b["line"]:.1f}**.
Using 11.5 for the networks would take off 9.2, far more than the braking there is. The networks' map would call every state above the data unsafe. More basically, both numbers were worked out from the truth, which a real team does not have.

**10.3**

| Plan | Ensembles trained | Variance | Standard deviation |
|---|---|---|---|
| 10 draws x 10 seeds | 100 | {c["few"]:.4f} | {c["few"]**.5:.2f} |
| 50 draws x 2 seeds | 100 | {c["many"]:.4f} | {c["many"]**.5:.2f} |
| 10 draws x 50 seeds | 500 | {c["seeds"]:.4f} | {c["seeds"]**.5:.2f} |

The third plan trains five times as many ensembles as the first and gains almost nothing. It spends them on measuring the seed variation more finely, while the variation between draws, 1.1^2 / 10 = 0.121, stays untouched.

**10.4** In `rwr/learned_brake.py` set `V_DATA = (0.2, 2.6)`, or pass `hi=2.6` to `study` in `ch10/run.py`. Our run, with 40 data draws and 5 training seeds each (95% intervals over draws):

| | Readings up to 2.2 | Readings up to 2.6 |
|---|---|---|
| FSV, no margin | {p(N["0"]["fsv"])} | {p(d["0"]["fsv"])} |
| FSV, rho = 2 | {p(N["2"]["fsv"])} | {p(d["2"]["fsv"])} |
| FUV, rho = 2 | {p(N["2"]["fuv"])} | {p(d["2"]["fuv"])} |

Without a margin the FSV falls by **a little under half**. The first signs of sliding are in the data, but the models do not carry the drop far enough. With the margin little is left on average, though {100 * d["2"]["some"]:.0f}% of the ensembles still have a false-safe region above 0.1%.
""", encoding="utf-8")
