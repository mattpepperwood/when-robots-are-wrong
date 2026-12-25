// node test.mjs : the embedded data equals the lab's, and every control position has a valid entry
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch06/" + f, import.meta.url)));
const D = read("web.json"), R = read("results.json"), page = readFileSync(new URL("index.html", import.meta.url), "utf8");
let n = 0, bad = 0; const ok = (x, w) => { n++; if (!x) { bad++; console.log("FAILED", w); } };
ok(JSON.stringify(JSON.parse(page.match(/^const D=(\{.*?\}),\$=/m)[1])) === JSON.stringify(D), "embedded data equals the lab's");
ok(!/@@\w+@@/.test(page), "no unfilled placeholder"); ok(!/https?:\/\//.test(page), "no network address"); ok(page.length < 300e3, "size");
ok(D.levels.length === 6 && D.floor.scaled.length === 8 && D.days.length === 7, "slider ranges");
for (const k of ["constant", "scaled"]) { let prev = 301;
  for (let i = 0; i < 6; i++) { const r = c.misses(D, k, i), m = r.slow + r.fast;
    ok(r.room.length === 300 && r.nSlow + r.nFast === 300, "300 stops"); ok(m <= prev, "misses fall as the level rises"); prev = m;
    ok(Math.abs(m / 300 - (1 - D.levels[i])) < .09, `share close to stated ${k} ${D.levels[i]} ${m}`);
    ok(m === R.opener[k][i].filter(v => Math.round(v * 1e4) < 0).length, "same misses as results.json"); } }
for (const k of ["constant", "groups", "scaled"]) for (let i = 0; i < 8; i++) { const f = c.floorAt(D, k, i);
  ok([f.all, ...f.groups].every(v => v > 0 && v < 1) && f.groups.length === 3, "floor entry"); ok(f.all === R.floor[k][i].all.mean, "floor equals results.json"); }
for (let i = 0; i < 7; i++) { const d = c.daysAt(D, i); ok(d.days * d.stops === 100 && (d.days < 9) === !d.one_per_day, "days entry"); }
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
