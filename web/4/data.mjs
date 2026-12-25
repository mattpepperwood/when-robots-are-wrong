import { readFileSync } from "node:fs";
export default { DATA: JSON.parse(readFileSync(new URL("../../lab/results/ch04/web.json", import.meta.url))) };
