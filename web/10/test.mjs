// node test.mjs : the page's maths against the Python lab's answers
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch10/" + f, import.meta.url)));
const T = read("web.json"), R = read("results.json");
let n = 0, bad = 0;
const near = (a, b, tol, what) => { n++; if (!(Math.abs(a - b) <= tol)) { bad++; console.log("MISMATCH", what, a, b); } };
const truth = c.fine(T.truth), t = c.stopping(truth.map(b => b - c.E));
near(t[400], R.truth.stop4, 2e-3, "true stop from 4"); 
for (const q of T.cases) for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
  const off = q.kind === "sigma" ? c.fine(T.sd[i][j]) : q.kind === "distance" ? c.distanceToData(T.draws[i].v) : new Float64Array(c.N).fill(1);
  const [a, b] = c.shares(c.stopping(c.assumed(c.fine(T.mean[i][j]), off, q.setting)), t);
  near(a, q.fsv[i][j], 1e-9, `FSV ${q.kind} ${q.setting}`); near(b, q.fuv[i][j], 1e-9, `FUV ${q.kind} ${q.setting}`);
}
// positive control: the true map never crashes, even against the worst disturbance. Negative control: a map that promises too much does.
for (let v = .5; v <= 4; v += .07) { near(c.approach(t, truth, v, c.E)[0] >= -.002 ? 1 : 0, 1, 0, "true map, speed " + v); }
near(c.approach(t.map(s => .6 * s), truth, 3.9, c.E)[0] < 0 ? 1 : 0, 1, 0, "short map must crash");
// closed loop on the 36 embedded ensembles should resemble the lab's 600 at high speed
let hit = 0, m = 0; for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) { const s = c.stopping(c.assumed(c.fine(T.mean[i][j]), new Float64Array(c.N), 0)); for (let k = 0; k < 50; k++) { m++; hit += c.approach(s, truth, 3.5 + .5 * (k % 10 + .5) / 10, -.5 + (Math.floor(k / 10) + .5) / 5)[0] < 0; } }
near(hit / m, R.loop.trusting.by_speed[6], .2, "crash rate at high speed");
const html = readFileSync(new URL("./page.src.html", import.meta.url), "utf8"), ids = new Set([...html.matchAll(/ id="(\w+)"/g)].map(x => x[1]));
for (const x of html.matchAll(/\$\("(\w+)"\)/g)) near(ids.has(x[1]) ? 1 : 0, 1, 0, "element " + x[1]);
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
