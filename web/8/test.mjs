// node test.mjs : the page's maths against the Python lab's answers
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch08/" + f, import.meta.url)));
const T = read("web.json"), R = read("results.json");
let n = 0, bad = 0;
const near = (a, b, tol, what) => { n++; if (!(Math.abs(a - b) <= tol)) { bad++; console.log("MISMATCH", what, a, b); } };
for (const t of T.stop) { near(c.stopConstant(t.v, c.B0 - .5), t.s, 1e-9, "stop " + t.v); const p = c.drive(9, t.v, c.B0 - .5); near(9 - p[p.length - 1][0], t.s, 1e-9, "drive " + t.v); }
for (const t of T.value) { const S = c.solve(t.cell, t.rule, t.hold, t.e); near(S.sweeps, t.sweeps, 1, "sweeps"); t.V.forEach((x, i) => near(S.V[i * 37], x, 1e-7, `V ${t.cell} ${t.rule} ${t.hold}`)); }
for (const r of R.rules.filter(r => r.cell >= .05 && r.hold !== 10)) { const q = c.compare(c.solve(r.cell, r.rule, r.hold, .5), .5); near(q.fsv, r.fsv, 2e-3, "FSV"); near(q.fuv, r.fuv, 2e-3, "FUV"); }
near(c.unsafeShare(.5), R.exact.unsafe, 1e-3, "unsafe share"); near(c.unsafeShare(1), R.answers.ex4.unsafe, 1e-3, "unsafe share, limit 1");
const html = readFileSync(new URL("./page.src.html", import.meta.url), "utf8"), ids = new Set([...html.matchAll(/ id="(\w+)"/g)].map(m => m[1]));
for (const m of html.matchAll(/\$\("(\w+)"\)/g)) near(ids.has(m[1]) ? 1 : 0, 1, 0, "element " + m[1]);
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
