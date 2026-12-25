// node test.mjs : the page's maths against the Python lab's answers
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch02/" + f, import.meta.url)));
const T = read("web_cases.json"), R = read("results.json");
let n = 0, bad = 0;
const near = (a, b, tol, what) => { n++; if (!(Math.abs(a - b) <= tol)) { bad++; console.log("MISMATCH", what, a, b); } };
for (const t of T.wilson) c.wilson(t.k, t.n).forEach((x, i) => near(x, t.ci[i], 1e-9, `wilson ${t.k}/${t.n}`));
for (const t of T.clopper) c.clopperPearson(t.k, t.n).forEach((x, i) => near(x, t.ci[i], 1e-8, `exact ${t.k}/${t.n}`));
for (const t of T.session) { near(c.effectiveTrials(t.f, t.m), t.n_eff, 1e-8, "n_eff " + t.f); c.sessionWilson(t.f, t.m).forEach((x, i) => near(x, t.ci[i], 1e-8, "session " + t.f)); }
for (const t of T.rollouts) near(c.finalDistance(T.policy, t.mu, t.v0, t.eps), t.d, 1e-9, "rollout");
// the random simulator should reproduce the lab's coverage at 5 x 10
let s = 1; const rand = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
let hw = 0, hs = 0; const N = 10000, p = R.cart.p, crit = c.tCrit(4);
for (let i = 0; i < N; i++) { const f = c.testDays(T.policy, 5, 10, rand), k = f.reduce((a, b) => a + b, 0); const a = c.wilson(k, 50), b = c.wilsonP(k / 50, c.effectiveTrials(f, 10), crit); hw += a[0] <= p && p <= a[1]; hs += b[0] <= p && p <= b[1]; }
near(hw / N, R.designs[2].wilson.value, 0.02, "coverage, ignoring days"); near(hs / N, R.designs[2].session_wilson.value, 0.02, "coverage, by day");
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
