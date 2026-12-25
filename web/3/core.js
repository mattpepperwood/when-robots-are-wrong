// Look-ups over the lab's results for the chapter 3 page. No statistics are computed here.
export function teams(D, i) {                        // state of the 100 comparisons after D.step[i] pairs
  const n = D.step[i], by = t => t > 0 && t <= n;
  return D.peek.map((t, k) => ({ peek: by(t), bet: by(D.bet[k]), once: D.once[k][i] === "1", n10: D.n10[k][i], n01: D.n01[k][i] }));
}
export const count = (T, key) => T.filter(t => t[key]).length;
export const powerAt = (D, cm, i) => { const T = D.power.by_cm[cm]; return { n: D.power.n[i], pa: T.pa, pb: T.pb, separate: T.separate[i], paired: T.paired[i] }; };
export const draw = (D, other, rand = Math.random) => { const pick = a => a[Math.floor(rand() * a.length)]; return [pick(D.runs.curve), pick(D.runs[other])]; };
