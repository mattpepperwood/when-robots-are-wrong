// node web/build.mjs 5 : web/5/page.src.html + web/style.css + web/5/core.js -> web/5/index.html (one file, opens anywhere)
// @@CSS@@, @@FIT@@ (fit.js, chart widths) and @@CORE@@ are filled automatically; @@NAME@@ comes from the object exported by web/5/data.mjs
import { readFileSync as r, writeFileSync, existsSync } from "node:fs";
const n = process.argv[2], u = f => new URL(f, import.meta.url), opt = f => existsSync(u(f)) ? r(u(f), "utf8") : "";
const data = existsSync(u(`${n}/data.mjs`)) ? (await import(u(`${n}/data.mjs`))).default : {};
const sub = { CSS: r(u("style.css"), "utf8"), FIT: r(u("fit.js"), "utf8"), CORE: opt(`${n}/core.js`).replace(/^export /gm, ""), ...data };
const html = r(u(`${n}/page.src.html`), "utf8").replace(/@@(\w+)@@/g, (_, k) => { if (!(k in sub)) throw Error("missing " + k); return typeof sub[k] === "string" ? sub[k] : JSON.stringify(sub[k]); });
writeFileSync(u(`${n}/index.html`), html); console.log(`web/${n}/index.html`, Math.round(html.length / 1024), "KB");
