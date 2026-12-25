// node test.mjs : the embedded data equals the lab's, and every control position has a valid entry
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch04/" + f, import.meta.url)));
const D = read("web.json"), R = read("results.json"), page = readFileSync(new URL("index.html", import.meta.url), "utf8");
let n = 0, bad = 0; const ok = (x, w) => { n++; if (!x) { bad++; console.log("FAILED", w); } };
ok(JSON.stringify(JSON.parse(page.match(/^const D=(\{.*?\}),\$=/m)[1])) === JSON.stringify(D), "embedded data equals the lab's");
ok(!/@@\w+@@/.test(page), "no unfilled placeholder"); ok(!/https?:\/\//.test(page), "no network address"); ok(page.length < 300e3, "size");
for (let g = 0; g < 6; g++) for (let d = 0; d < 6; d++) for (let s = 0; s < 6; s++) { const r = c.rates(D, g, d, s);
  ok(c.POLICIES.every(p => r[p] >= 0 && r[p] <= 1) && c.order(r).length === 3, "grid entry");
  if (d) ok(c.POLICIES.every(p => r[p] >= c.rates(D, g, d - 1, s)[p] - .001), "more delay never helps");
  if (g) ok(c.POLICIES.every(p => r[p] <= c.rates(D, g - 1, d, s)[p] + .001), "more grip never hurts"); }
const home = c.rates(D, D.axes.grip.indexOf(.5), 0, D.axes.noise.indexOf(.05));
for (const p of c.POLICIES) ok(Math.abs(home[p] - R.parts[p].sim) < .002, "simulator rate " + p);
ok(D.axes.grip.length - 2 === D.axes.grip.indexOf(.5), "home position"); ok([.46].every(v => D.axes.grip.includes(v)) && D.axes.delay.includes(.03) && D.axes.noise.includes(.07), "floor button");
ok(c.order(home).join() === "A,B,F" && c.order(c.rates(D, D.axes.grip.indexOf(.46), 3, 3)).join() === "A,F,B", "the order flips near the floor");
for (let i = 0; i < 4; i++) for (const k of ["tuned", "perfect", "useless_tuned"]) { const v = c.interval(D, i, k); ok(v.mine.width > 0 && v.mine.width < 1 && v.mine.value === R.combine[v.n][k].value, "combine entry"); }
for (const w of ["sim", "real", "out"]) ok(D.tune.nominal[w] === R.tune.nominal[w] && D.tune.random[w] < D.tune.nominal[w], "tune entry");
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
