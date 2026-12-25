"""Writes answers/ch03.md from results.json, so the answers cannot drift from the lab."""
import json, math
from pathlib import Path
L = Path(__file__).resolve().parents[1]
R = json.loads((L / "results/ch03/results.json").read_text()); A = R["answers"]
e1, e2, e3, e4 = (A[f"ex{i}"] for i in range(1, 5))
best = 7.849 * (.05 - .05**2) / .05**2
rows = "\n".join(f"| {k} | {500 // int(k)} | {100 * v['value']:.1f}% ({100 * v['lo']:.1f}% to {100 * v['hi']:.1f}%) |" for k, v in e4.items())
(L.parent / "answers/ch03.md").write_text(f"""# Answers: Chapter 3, Is Policy A Better Than B?

**3.1** The 69 pairs that agree drop out. A fair coin tossed 11 times gives a split of 2 to 9 or worse with probability 2 x (1 + 11 + 55) / 2048 = 134 / 2048 = **{e1['p']:.3f}**, not significant at 5%.
After one more pair against B the split is 2 to 10: 2 x (1 + 12 + 66) / 4096 = 158 / 4096 = **{e1['p_more']:.3f}**.
The second value should not be reported as it stands because the decision to continue was made after seeing the first. Had the extra pair gone the other way, testing would probably have gone on. The 5% promise covers one look at a number of pairs fixed in advance. Report both looks, or use a test made for watching.

**3.2** With 2.8 squared taken as 7.85 (that is, (1.96 + 0.8416) squared):

- Separate trials: 7.85 x (0.10 x 0.90 + 0.05 x 0.95) / 0.05^2 = **about {e2['separate']:.0f} trials of each policy**.
- Paired: 7.85 x (0.03 + 0.08 - 0.05^2) / 0.05^2 = **about {e2['paired']:.0f} pairs**.
- Pairing gains most when every failure of the better policy is also a failure of the worse one. Then only-A-failed never happens, p10 = 0 and p01 = 0.05, and about {best:.0f} pairs are enough.

Using 2.8^2 = 7.84 exactly gives numbers one lower or equal. The exact tests in the chapter are a little cautious and need somewhat more.

**3.3** With no pair against A, the wealth is 2^b / (b + 1): {', '.join(f'{w:.1f}' for w in e3['wealth'][:4])} for b = 5, 6, 7, 8. It passes 20 at **b = {e3['first']}**.
A fixed exact test needs 2 / 2^b to be at most 0.05, so **b = 6**, with p = {2 / 2**6:.3f}. The extra two pairs are the price of being allowed to look after every pair.

**3.4** Our run, 10,000 evaluations of 500 pairs of the equally good policies B and C:

| Check every k pairs | Number of looks | False winners (95% interval) |
|---|---|---|
{rows}

Only the single look at the end stays under 5%. Even two looks go slightly over. To reproduce it, compute the running counts as in section 5 of `ch03/run.py` and test only the columns k, 2k, 3k and so on.
""", encoding="utf-8")
