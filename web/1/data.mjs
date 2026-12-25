import { readFileSync } from "node:fs";
const T = JSON.parse(readFileSync(new URL("../../lab/results/ch01/web.json", import.meta.url)));
export default { DATA: { v: T.v, y: T.y } };
