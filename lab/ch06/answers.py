"""Writes answers/ch06.md from results.json, so the answers cannot drift from the lab."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch06/results.json").read_text()); A = R["answers"]; e1, e4 = A["ex1"], A["ex4"]
row = lambda k, name: f"| {name} | {100 * e4[k]['coverage']['mean']:.0f}% | {100 * e4[k]['room']:.0f} cm |"
(L.parent / "answers/ch06.md").write_text(f"""# Answers: Chapter 6, Honest Error Bars

**6.1** Sorted: {', '.join(f'{s:.2f}' for s in sorted(e1['scores']))}. The position is 13 x 0.8 = 10.4, rounded up to {e1['rank20']}, so the threshold is the 11th smallest score, **{e1['q20']:.2f} m**, and the bound is 0.60 + {e1['q20']:.2f} = **{.6 + e1['q20']:.2f} m**.
For a tolerated error rate of 0.05 the position is 13 x 0.95 = 12.35, rounded up to {e1['rank5']}. There are only 12 scores, so no finite bound can be stated. At least {R['smallest']['0.05']} calibration stops are needed.

**6.2** The position is 6 x 0.8 = 4.8, rounded up to 5, the largest of the five scores. The new score is equally likely to stand in any of six places, and it is covered in five of them: coverage is exactly **5/6 = 83%**, above the promised 80%.
The shortcut gives 5 x 0.8 = 4, the fourth smallest score. The new score is then covered with probability **4/6 = 67%**, well below 80%. The mistake fades as n grows, since the two positions differ by at most one.

**6.3** Coverage over all trials is 0.7 x 0.97 + 0.3 x f = 0.90, so f = (0.90 - 0.679) / 0.3 = **{100 * A['ex3']['fast']:.0f}%**. In the fast trials the bound fails about one time in four.
A 95% bound needs at least {R['smallest']['0.05']} calibration stops in each group, so **{2 * R['smallest']['0.05']} in all**, and as only 30% of ordinary trials are fast, the fast ones must be collected on purpose. With 19 stops the threshold is the largest score of the group, so one odd stop decides it, and the true coverage of the result scatters widely. A hundred per group is a more sensible target.

**6.4** Our run, 2000 trained carts with 100 calibration stops each:

| Daily grip | Coverage of a 90% bound | Typical margin |
|---|---|---|
{row('same', '0.055 throughout')}
{row('both', '0.10 for calibration and test')}
{row('test', '0.10 for the test only')}

When the calibration stops see the wilder floors as well, coverage stays at 90% and the margin grows: the cart becomes visibly more cautious. When only the test changes, the margin stays short and coverage drops. That is the worrying case, because on the day nothing looks different. The stated bounds are as short and as confident as before.
To reproduce it, pass `sd=0.10` to `stops` and `covered` in `ch06/run.py`.
""", encoding="utf-8")
