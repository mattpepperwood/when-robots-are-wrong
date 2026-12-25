import { readFileSync } from "node:fs";
const T = JSON.parse(readFileSync(new URL("../../lab/results/ch10/web.json", import.meta.url)));
export default { DATA: { truth: T.truth, draws: T.draws, mean: T.mean, sd: T.sd } };
