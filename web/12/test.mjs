// node test.mjs : the page's data are the lab's, every control has a valid entry, and the counts agree with the results file
import { readFileSync } from "node:fs";
import { body, judge, story } from "./core.js";
const read = f => readFileSync(new URL(f, import.meta.url), "utf8"), R = JSON.parse(read("../../lab/results/ch12/results.json")), W = JSON.parse(read("../../lab/results/ch12/web.json"));
const html = read("index.html"), D = JSON.parse(html.match(/^const D=(\{.*\}),\$=/m)[1]);
let n = 0, bad = 0; const ok = (c, what) => { n++; if (!c) { bad++; console.log("FAILED", what); } };
ok(JSON.stringify(D) === JSON.stringify(W), "embedded data equal the lab's");
for (const who of ["A", "stack", "B"]) {
  const f = judge(D, who, 3, ["fall"]), u = judge(D, who, 3, ["fall", "stop", "short"]);
  ok(f.k === R.real[who].fall.k && f.n === 300 && f.days.length === 30, "falls " + who); ok(JSON.stringify(f.days) === JSON.stringify(R.real[who].fall.by_day), "days " + who);
  ok(300 - u.k === R.real[who].useful.k, "complete " + who + " " + u.k); ok(judge(D, who, 0, ["short"]).k <= judge(D, who, 5, ["short"]).k && judge(D, who, 3, []).k === 0, "slider " + who);
}
const kinds = new Set(D.walks.map(w => w.kind)); ok(kinds.size >= 3, "kinds of walk");
for (const w of D.walks) {
  ok(w.free.q.length === w.free.w.length, "lengths " + w.free.q.length + " " + w.free.w.length);
  for (const r of [w.free, w.helped]) for (const q of r.q) { const b = body(q), len = (a, c) => Math.hypot(a[0] - c[0], a[1] - c[1]);
    ok(Math.abs(len(...b.trunk) - .5) < 1e-6 && b.legs.every(l => Math.abs(len(l[0], l[1]) - .44) < 1e-6 && Math.abs(len(l[1], l[2]) - .44) < 1e-6 && l[2][1] > -.05), "limb lengths, feet above the floor"); }
  ok((w.free.end.includes("fall")) === (w.free.fell >= 0), "end agrees"); for (const h of [0, 1]) ok(!/NaN|undefined|null/.test(story(w, h)), "story");
  if (w.kind === "in time") ok(w.alarm >= 0 && w.alarm < w.free.last, "in time"); if (w.kind === "calm" || w.kind === "silent") ok(w.alarm < 0, "no alarm");
}
D.sweep.forEach((x, i) => { ok(x.tau === null || (x.caught >= 0 && x.caught <= 1 && x.false >= 0 && x.false <= 1), "sweep " + i); }); ok(D.sweep.some(x => x.level === .05), "registered level present");
for (const g of D.gates) ok(D.passed[g[0]] === R.gates[g[0]], g[0]);
ok(html.length < 300 * 1024, "page size " + html.length); ok(!/@@\w+@@/.test(html) && !/https?:\/\//.test(html), "no placeholder, no outside address"); ok(!/\b(var|let|const) top\b/.test(html), "no variable called top");
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
