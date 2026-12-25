// node test.mjs : the page's maths against the Python lab's answers
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch01/" + f, import.meta.url)));
const T = read("web.json"), R = read("results.json");
let n = 0, bad = 0;
const near = (a, b, tol, what) => { n++; if (!(Math.abs(a - b) <= tol)) { bad++; console.log("MISMATCH", what, a, b); } };
const line = c.fitLine(T.v, T.y); line.forEach((x, i) => near(x, T.line[i], 1e-9, "line"));
for (const t of T.brake) near(c.trueBrake(t.v), t.b, 1e-9, "brake");
for (const t of T.stops) { near(c.trueStop(t.v), t.true, 1e-9, "true stop"); near(c.believedStop(line, t.v), t.believed, 1e-9, "believed stop"); }
for (const t of T.rollouts) { const r = c.trial(line, T.margin, t.v, t.eps, t.e); near(r.d, t.d, 1e-9, "final distance"); near(c.outcome(r), t.kind, 0, "outcome"); }
const [a, b] = c.areas(line); near(a, R.model.fsv, 1e-3, "false-safe area"); near(b, R.model.fuv, 1e-3, "false-unsafe area");
near(c.verdict(line, R.crash.d, R.crash.v) === "false-safe" ? 1 : 0, 1, 0, "opening state"); near(c.verdict(line, 2.5, 1) === "safe" ? 1 : 0, 1, 0, "easy state"); near(c.verdict(line, .1, 3) === "too late" ? 1 : 0, 1, 0, "hopeless state");
const p = c.brakeNow(R.crash.d, R.crash.v, 0); near(p[p.length - 1][1], R.crash.real.end[1], 1e-9, "impact speed");
let s = 7; const rand = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
let k = 0; for (let i = 0; i < 4000; i++) k += c.outcome(c.trial(line, .1, .6 + 3.4 * rand(), .05 * c.normal(rand), rand() - .5)) === 0; near(k / 4000, R.rubric.A.fail.touch.rate, .035, "crash rate");
let f = 0; for (let i = 0; i < 100; i++) { const q = c.record(2.2, 60, rand); f += c.areas(c.fitLine(q.v, q.y), 100)[0] / 100; } near(f, R.others.mean, 2e-3, "false-safe area over new data");
const html = readFileSync(new URL("./page.src.html", import.meta.url), "utf8"), ids = new Set([...html.matchAll(/ id="(\w+)"/g)].map(x => x[1]));
for (const x of html.matchAll(/\$\("(\w+)"\)/g)) near(ids.has(x[1]) ? 1 : 0, 1, 0, "element " + x[1]);
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
