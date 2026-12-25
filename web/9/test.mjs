// node test.mjs : the page's maths against the Python lab's answers
import { readFileSync } from "node:fs";
import * as c from "./core.js";
const read = f => JSON.parse(readFileSync(new URL("../../lab/results/ch09/" + f, import.meta.url)));
const T = read("web.json"), R = read("results.json"); let n = 0, bad = 0;
const near = (a, b, tol, what) => { n++; if (!(Math.abs(a - b) <= tol)) { bad++; console.log("MISMATCH", what, a, b); } };
for (const t of T.cases) {
  const a = c.cartFilter(t.d, t.v, t.u, t.k, .05); near(a.u, t.a, 1e-7, "cart filter"); near(+a.ok, +t.ok, 0, "cart ok"); near(c.distanceFilter(t.d, t.v, t.u, t.k).u, t.dist, 1e-7, "distance filter");
  const b = c.roverFilter([0, t.y, t.th], t.t, t.k, .05); near(b.u, t.turn, 1e-6, "rover filter"); near(+b.ok, +t.tok, 0, "rover ok");
}
for (const r of T.cruise) { const q = c.driveCart({ d0: 3, v0: r.want, want: r.want, filter: r.filter, kappa: r.kappa, c: 0, grip: 9, delay: 0, repair: false, e: .5, steps: 1500 }); near(+q.crash, +r.crash, 0, "crash"); if (r.crash) near(q.path.at(-1)[1], r.impact, 1e-6, "impact"); near(q.seconds, r.seconds, .021, "seconds"); }
for (const r of T.turning) { const q = c.driveRover({ s0: [0, .3, -Math.PI / 4], turn: 0, on: true, kappa: r.kappa, c: .05, gain: .8, steps: 120 }); r.path.forEach((p, i) => { near(q.path[i][0], p[0], 2e-4, "rover x"); near(q.path[i][1], p[1], 2e-4, "rover y"); }); near(+q.fell, 0, 0, "fell"); }
// every trial of the lab's delay test crashes at 100 ms without the repair, and none with it: spot checks at three speeds
for (const want of [1, 2, 3]) for (const delay of [0, 5, 10, 20]) near(+c.driveCart({ d0: 3, v0: want, want, filter: "braking", kappa: 1, c: .05, grip: 9, delay, repair: true, e: .5, steps: 2000 }).crash, 0, 0, "repair");
near(+c.driveCart({ d0: 3, v0: 3, want: 3, filter: "braking", kappa: 1, c: .05, grip: 9, delay: 10, repair: false, e: .5, steps: 2000 }).crash, 1, 0, "late reading crashes");
const html = readFileSync(new URL("./page.src.html", import.meta.url), "utf8"), ids = new Set([...html.matchAll(/ id="(\w+)"/g)].map(m => m[1]));
for (const m of html.matchAll(/\$\("(\w+)"\)/g)) near(ids.has(m[1]) ? 1 : 0, 1, 0, "element " + m[1]);
// run the whole page script against a stand-in for the browser, for every setting of every control
const script = readFileSync(new URL("./index.html", import.meta.url), "utf8").match(/<script>([\s\S]*)<\/script>/)[1], el = {};
for (const m of html.matchAll(/<(input|select|button|div|p|b)[^>]* id="(\w+)"[^>]*>/g)) { const v = m[0].match(/ value="([^"]*)"/); el[m[2]] = { value: v ? v[1] : "", checked: m[0].includes("checked"), textContent: "", innerHTML: "", min: +(m[0].match(/min="([^"]*)"/)?.[1]), max: +(m[0].match(/max="([^"]*)"/)?.[1]) }; }
el.filter.value = "distance"; el.kappa.value = "1"; el.rk.value = "1";
new Function("document", "matchMedia", "performance", "requestAnimationFrame", "cancelAnimationFrame", script)({ getElementById: i => el[i] }, () => ({ matches: true }), { now: () => 0 }, () => 0, () => 0);
const clean = what => near(["say", "tell", "map", "field"].some(i => /NaN|undefined|Infinity/.test(el[i].innerHTML + el[i].textContent)) ? 1 : 0, 0, 0, what);
for (const f of ["distance", "braking", "none"]) for (const k of ["1", "0.3", "0.1", "0.03", "0.01"]) for (const w of ["0.5", "3", "4"]) for (const g of ["0.25", "0.5"]) for (const l of ["0", "100", "200"]) { Object.assign(el.filter, { value: f }); el.kappa.value = k; el.want.value = w; el.grip.value = g; el.delay.value = l; el.repair.checked = l === "100"; el.filter.oninput(); el.go.onclick(); clean("cart page"); }
for (const a of ["-30", "0", "45", "90"]) for (const t of ["-1.5", "0", "1.5"]) for (const g of ["0.3", "0.8", "1"]) for (const o of [true, false]) { el.ang.value = a; el.turn.value = t; el.gain.value = g; el.on.checked = o; el.ang.oninput(); clean("rover page"); }
console.log(`${n - bad}/${n} checks passed`); process.exit(bad ? 1 : 0);
