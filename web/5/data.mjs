import { readFileSync } from "node:fs";
const T = JSON.parse(readFileSync(new URL("../../lab/results/ch05/web.json", import.meta.url)));
const short = x => Array.isArray(x) ? x.map(short) : x && typeof x === "object" ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, short(v)])) : Number.isInteger(x) ? x : Number(x.toPrecision(7));
const { test, ...rover } = T.rover, { a, b, u, y, index, lam } = T.gear;
export default { GEAR: short({ a, b, u, y, index, lam }), ROVER: short(rover) };
