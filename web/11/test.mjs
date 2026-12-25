// node test.mjs : the embedded data equals the lab's, and every setting of every control shows something valid
import { readFileSync } from "node:fs";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch11/" + f, import.meta.url)));
const R = read("results.json"), page = readFileSync(new URL("./index.html", import.meta.url), "utf8"), src = readFileSync(new URL("./page.src.html", import.meta.url), "utf8");
let n = 0, bad = 0; const ok = (x, what) => { n++; if (!x) { bad++; console.log("FAILED", what); } };
const script = page.match(/<script>([\s\S]*)<\/script>/)[1], D = JSON.parse(script.match(/const D=(\{[\s\S]*?\});\n/)[1]);
ok(JSON.stringify(D) === JSON.stringify(read("web.json")), "embedded data"); ok(page.length < 300e3, "size");
ok(D.p === R.brute.p && D.n === R.brute.n && D.fails === R.brute.fails, "brute force"); ok(D.pairs.length === 15 && D.singles.length === 6, "pairs");
D.rounds.forEach((r, i) => { ok(r.z.length === 500 && r.fail.length === 500, "round size"); ok(Math.abs(r.fail.reduce((a, b) => a + b) / 500 - R.hunts[0].rounds[i].hit) < 1e-12, "hit rate"); });
D.hunts.forEach((h, i) => { ok(h.one.p === R.hunts[i].one.p && h.pairs.se === R.hunts[i].pairs.se, "estimate"); });
const el = {}; for (const m of src.matchAll(/<(\w+)[^>]* id="(\w+)"[^>]*>/g)) el[m[2]] = { value: (m[0].match(/ value="([^"]*)"/) || [, ""])[1], innerHTML: "", textContent: "" };
el.axis.value = "1"; el.kind.value = "one"; for (const m of src.matchAll(/\$\("(\w+)"\)/g)) ok(m[1] in el, "element " + m[1]);
new Function("document", script)({ getElementById: i => el[i] });
const clean = (what, ...ids) => ok(ids.every(i => el[i].innerHTML.length > 20 && !/NaN|undefined|null|Infinity/.test(el[i].innerHTML)), what), keys = R.singles.map(s => s.name);
for (const a of keys) for (const b of keys) { el.a.value = a; el.b.value = b; el.a.oninput(); clean(a + b, "bar", "pair"); }
for (const r of [1, 2, 3, 4, 5]) for (const k of ["1", "2"]) { el.round.value = r; el.axis.value = k; el.round.oninput(); clean("round " + r, "cloud", "hit"); }
for (const k of ["one", "pairs"]) { el.kind.value = k; el.kind.oninput(); el.truth.onclick(); for (let i = 0; i < 12; i++) { clean("team", "est", "told"); el.next.onclick(); } ok(el.told.innerHTML.includes((k === "one" ? R.cover.one : R.cover.pairs) + " of the 10 intervals"), "count of intervals " + k); }
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
