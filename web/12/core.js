// Look-ups and drawing geometry for the chapter 12 page. Walks and rates were computed by the lab; this only counts and draws.
export const FALLS = ["hard fall", "soft fall"];
export function body(q) {                       // joint positions -> points of the stick figure, metres
  const [x, up, t, h0, k0, h1, k1] = q, z = up + .93, L = .44;
  const leg = (h, k) => { const kx = x + L * Math.sin(h - t), kz = z - L * Math.cos(h - t); return [[x, z], [kx, kz], [kx + L * Math.sin(h - t - k), kz - L * Math.cos(h - t - k)]]; };
  return { trunk: [[x, z], [x + .5 * Math.sin(t), z + .5 * Math.cos(t)]], legs: [leg(h0, k0), leg(h1, k1)] };
}
export function judge(D, who, need, bad) {      // apply a reader's own rubric to the stored walks
  const fail = D.raw[who].map((end, i) => { const e = FALLS.includes(end) ? "fall" : end === "safe stop" ? "stop" : D.dist[who][i] >= need ? "complete" : "short"; return bad.includes(e); });
  const days = []; for (let i = 0; i < fail.length; i += D.per) days.push(fail.slice(i, i + D.per).filter(Boolean).length);
  return { k: fail.filter(Boolean).length, n: fail.length, days };
}
export function story(w, helped) {
  const s = i => (i / 100).toFixed(2) + " s", r = helped ? w.helped : w.free;
  if (helped) return r.braced < 0 ? (r.fell >= 0 ? `No alarm sounded. The walker fell at ${s(r.fell)}.` : "No alarm sounded, and none was needed.")
    : `The alarm sounded and the fallback took over at ${s(r.braced)}. ` + (r.fell >= 0 ? `It came too late: the walker fell at ${s(r.fell)}.` : "The walker stopped without falling.");
  if (r.fell < 0) return w.alarm >= 0 ? `The walker stayed up on its own. The alarm at ${s(w.alarm)} would have been false.` : "The walker stayed up, and the score stayed below the threshold.";
  return `The walker fell at ${s(r.fell)}. ` + (r.last >= 0 ? `The last moment at which the fallback still helped was ${s(r.last)}. ` : "Starting the fallback would not have helped at any moment we tried. ") + (w.alarm >= 0 ? `The alarm came at ${s(w.alarm)}.` : "No alarm came.");
}
