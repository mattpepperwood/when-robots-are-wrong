// node test.mjs : the page's maths against the Python lab's answers
import { readFileSync } from "node:fs";
import * as c from "./core.js";
import data from "./data.mjs";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch05/" + f, import.meta.url)));
const T = read("web.json"), R = read("results.json");
let n = 0, bad = 0;
const near = (a, b, tol, what) => { n++; if (!(Math.abs(a - b) <= tol)) { bad++; console.log("MISMATCH", what, a, b); } };
const G = T.gear, E = c.fitEnsemble(G.a, G.b, G.u, G.y, G.index, G.lam);
G.grid.forEach((x, i) => { const p = c.predict(E, x); near(p.mean, G.mean[i], 1e-7, "mean " + x); near(p.sdE, G.sd_e[i], 1e-7, "ignorance " + x); near(p.sdN, G.sd_n[i], 1e-7, "noise " + x); });
const D = data.GEAR, F = c.fitEnsemble(D.a, D.b, D.u, D.y, D.index, D.lam);
G.grid.forEach((x, i) => { const p = c.predict(F, x); near(p.mean, G.mean[i], 1e-4, "embedded mean " + x); near(p.sdE, G.sd_e[i], 1e-4, "embedded ignorance " + x); });
R.example.grid.forEach((u, i) => { near(c.gear(u), R.example.sound[i], 1e-12, "gear"); near(c.gear(u, 0.9), R.example.worn[i], 1e-12, "worn gear"); });
const Q = T.rover.test, P = data.ROVER;
Q.q.forEach((s, i) => { c.averagePlan(P, s, 40).forEach((v, j) => near(v, Q.avg[i][j], 1e-4, "average plan")); for (const z of [0, 1]) c.planOf(P.sides, z, s, P.scale, 40).forEach((v, j) => near(v, Q.sides[z][i][j], 1e-4, "side plan")); near(c.share(P, s), Q.share[i], 1e-4, "share"); });
Q.path.forEach((s, t) => { if (t + 1 < Q.path.length) c.step(s, Q.turn[t]).forEach((v, j) => near(v, Q.path[t + 1][j], 1e-9, "step")); });
// the whole simulator should reproduce the lab's failure rates for this demonstration set
let z = 1; const rand = () => { z = (z + 0x6D2B79F5) | 0; let t = Math.imul(z ^ z >>> 15, 1 | z); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const rate = (kind, k, N = 400) => { let f = 0; for (let i = 0; i < N; i++) f += c.trip(P, kind, k, c.startLine(rand), rand).end !== ""; return f / N; };
const lab = (q, k) => R.rover.rows.find(r => r.policy === q && r.plan === k).per_set[0];
near(rate("average", 40), Q.rate_average, 0.08, "average, 2 s plans"); near(rate("commit", 40), lab("commit", 40), 0.03, "one side"); near(rate("redraw", 1), lab("redraw", 1), 0.07, "redraw every step");
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
