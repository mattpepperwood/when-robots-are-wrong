// Embeds the lab's results: nothing on the page is recomputed.
import { readFileSync } from "node:fs";
export default { DATA: JSON.parse(readFileSync(new URL("../../lab/results/ch11/web.json", import.meta.url))) };
