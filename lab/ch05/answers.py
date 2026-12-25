"""Writes answers/ch05.md from results.json."""
import json
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch05/results.json").read_text()); A = R["answers"]; a, b, c = A["ex1"], A["ex2"], A["ex3"]
pc = lambda x: f"{100 * x:.1f}%"
E = {x["policy"]: x for x in A["ex4"]}; B = {x["policy"]: x for x in R["rover"]["rows"] if x["plan"] == 40}
row = lambda q, name: f"| {name} | {pc(B[q]['lost'])} ({pc(B[q]['lo'])} to {pc(B[q]['hi'])}) | {pc(E[q]['lost'])} ({pc(E[q]['lo'])} to {pc(E[q]['hi'])}) |"
(L.parent / "answers/ch05.md").write_text(f"""# Answers: Chapter 5, Two Kinds of Uncertainty

**5.1** The average prediction is {a["mean"]:.1f}. The noise variance is the mean of 0.09, 0.16 and 0.25, which is {a["sd_n"]**2:.4f}, so **sigma_n = {a["sd_n"]:.2f}**. The three predictions differ from their average by -0.3, -0.1 and 0.4, so the ignorance variance is 0.26 / 3 = {a["sd_e"]**2:.4f} and **sigma_e = {a["sd_e"]:.2f}**. The total standard deviation is **{a["total"]:.2f}**.
More data of the same kind can only reduce the ignorance part. However much is collected, the total stays near {a["sd_n"]:.2f} or above, if the noise estimates are right.

**5.2** The mean action is 0.7 x 0.8 - 0.3 x 0.8 = **{b["mean"]:.2f} rad/s**. The within-side variance is {b["within"]:.2f} and the between-side variance is {b["between"]:.4f}, so the total standard deviation is **{b["total"]:.2f} rad/s**. None of it is ignorance: every number in the question is known. No demonstrator turns at {b["mean"]:.2f}. The nearest group turns at 0.8, which is 4.8 within-side standard deviations away.

**5.3** The spread between members is 0.2 / sqrt(n). It falls to a tenth of the noise when sqrt(n) = 10, so **n = {c["n"]}**. Adding 0.05 to every reading adds exactly 0.05 to every member's average. The differences between members do not change, so sigma_e does not change either. At n = {c["n"]} the ensemble reports sigma_e = 0.02, and its average is wrong by 0.05, or {c["bias_z"]:.1f} times what it admits.

**5.4** Pass `p_left=0.9` and `plans=(40,)` to `rover_study` in `ch05/run.py`. Trips that ended in failure, with 95% intervals that count demonstration sets (20 sets of 200 trips):

| Policy, 2-second plans | Half pass left | Nine in ten pass left |
|---|---|---|
{row("average", "Averages the demonstrators")}
{row("redraw", "Picks a side at every plan")}
{row("commit", "Picks a side once")}

The averaging policy is almost cured. Its average turn is now about 0.9 - 0.1 = 0.8 of a full left turn, which is enough to clear the post. The two policies that learn both sides start from low rates, and their intervals are too wide to show a change in either direction. The right-hand group now has only about six demonstrations, and in {sum(g < .95 for g in A['ex4_grouped'])} of the 20 sets the grouping step fails to separate it cleanly. Picking once chooses each group with equal chance, so half of its trips still depend on that small group. Averaging is dangerous when the options are balanced, not whenever there are options.
""", encoding="utf-8")
