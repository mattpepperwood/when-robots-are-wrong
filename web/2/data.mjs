import { readFileSync } from "node:fs";
const R = JSON.parse(readFileSync(new URL("../../lab/results/ch02/results.json", import.meta.url)));
export default { W: R.policy, TRUE: String(R.cart.p), P: (100 * R.cart.p).toFixed(1) + "%" };
