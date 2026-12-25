// node test.mjs : the embedded data equals the lab's, and every control position has a valid entry
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch03/" + f, import.meta.url)));
const D = read("web.json"), R = read("results.json"), page = readFileSync(new URL("index.html", import.meta.url), "utf8");
let n = 0, bad = 0; const ok = (x, w) => { n++; if (!x) { bad++; console.log("FAILED", w); } };
const E = JSON.parse(page.match(/^const D=(\{.*?\}),\$=/m)[1]);
ok(JSON.stringify(E) === JSON.stringify(D), "embedded data equals the lab's");
ok(!/@@\w+@@/.test(page), "no unfilled placeholder"); ok(!/https?:\/\//.test(page), "no network address"); ok(page.length < 300e3, "size");
ok(D.step.length === 40 && D.peek.length === 100, "slider 1 range");
let prev = [0, 0];
for (let i = 0; i < 40; i++) { const T = c.teams(D, i), now = [c.count(T, "peek"), c.count(T, "bet")];
  ok(T.length === 100 && now[0] >= prev[0] && now[1] >= prev[1], "counts only grow " + i); prev = now;
  ok(T.every(t => t.n10 >= 0 && t.n01 >= 0 && t.n10 + t.n01 <= D.step[i]), "pair counts " + i);
  ok(D.expected.peek[i] >= 0 && D.expected.bet[i] < .05, "expected " + i); }
ok(Math.abs(prev[0] / 100 - D.expected.peek[39]) < .12 && prev[1] <= 10, "100 teams agree with the exact rate");
ok(D.power.n.length === 13, "slider 2 range");
for (const cm of [2, 5, 8, 12]) for (let i = 0; i < 13; i++) { const r = c.powerAt(D, cm, i);
  ok([...r.separate, ...r.paired].every(v => v >= 0 && v <= 1), "power entry");
  ok(JSON.stringify(r.paired) === JSON.stringify(R.power.by_cm[cm].paired[i]), "power equals results.json"); }
for (const o of ["physics", "early"]) { let k = 0, s = 7; const rand = () => (s = s * 16807 % 2147483647) / 2147483647;
  for (let i = 0; i < 20000; i++) { const [a, b] = c.draw(D, o, rand); ok(a > 0 && b > 0 && a < 1 && b < 1, "draw"); k += a < b; }
  ok(Math.abs(k / 20000 - D.flip[o]) < .05, "flip rate " + o + " " + k / 20000); }
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
