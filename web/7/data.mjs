import { readFileSync } from "node:fs";
export default { D: JSON.parse(readFileSync(new URL("../../lab/results/ch07/web.json", import.meta.url))) };
