// node test.mjs : the page's data are the lab's, and every control has a valid entry
import { readFileSync } from "node:fs";
import { verdict, secs } from "./core.js";
const read = f => readFileSync(new URL(f, import.meta.url), "utf8"), R = JSON.parse(read("../../lab/results/ch07/results.json"));
const html = read("index.html"), D = JSON.parse(html.match(/const D=(\{.*\}),\$=/)[1]);
let n = 0, bad = 0; const ok = (c, what) => { n++; if (!c) { bad++; console.log("FAILED", what); } };
const options = id => [...html.match(new RegExp(`<select id="${id}"[^>]*>(.*?)</select>`, "s"))[1].matchAll(/value="(\w+)"/g)].map(m => m[1]);
const max = id => +html.match(new RegExp(`id="${id}"[^>]*max="(\\d+)"`))[1];
ok(max("level") === D.fa.length - 1, "slider covers every false-alarm level");
for (const k of options("event")) for (const m of options("mon")) {
  const t = D.table[k]?.[m], L = R.monitors.table[k][m];
  D.fa.forEach((_, i) => { for (const q of ["any_alarm", "saved", "late", "lead"]) ok(t && t[i][q] === L[i][q], `${k} ${m} ${i} ${q}`); });
  ok(D.replay[k]?.length === 3, "three replays " + k);
  for (const x of D.replay[k]) {
    ok(x.x.length === x.y.length && x.read.length === x.w[m].length && x.alarm[m].length === D.fa.length, "lengths");
    // the alarm step must agree with the drawn score: nothing above the line in the samples before it, unless it came between samples
    D.fa.forEach((_, i) => { const a = x.alarm[m][i], first = x.w[m].findIndex(v => v > x.tau[m][i] * 1.01); ok(first < 0 || (a >= 0 && a <= first * 4), `alarm ${k} ${m} ${i}`); const v = verdict(x, m, i); ok(typeof v.text === "string" && !/NaN|undefined/.test(v.text), "verdict"); });
    ok(x.fell < 0 || x.last < x.fell, "last moment comes before the fall");
  }
}
for (const q of options("test")) for (const k in D.curves[q]) ok(JSON.stringify(D.curves[q][k]) === JSON.stringify(R.imitation.tests[q][k].curve), `curve ${q} ${k}`);
ok(Object.keys(D.curves.smooth).length === 5 && secs(20) === 1, "five policies");
ok(html.length < 300 * 1024, "page size"); ok(!/https?:\/\//.test(html.replace(/http:\/\/www\.w3\.org\S*/g, "")), "no outside addresses");
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
