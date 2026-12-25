// Look-ups over the lab's results for the chapter 4 page. Nothing is simulated here.
export const POLICIES = ["A", "B", "F"];
export const rates = (D, g, d, n) => Object.fromEntries(POLICIES.map(p => [p, D.grid[p][g][d][n]]));
export const order = r => POLICIES.slice().sort((a, b) => r[a] - r[b]);
export const interval = (D, i, kind) => { const n = Object.keys(D.combine)[i], c = D.combine[n]; return { n: +n, wilson: c.wilson, mine: c[kind], pooled: c.pooled }; };
