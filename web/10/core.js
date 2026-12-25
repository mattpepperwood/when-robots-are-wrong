// Maths for the chapter 10 page. Tested against the Python lab in test.mjs.
export const DT = 0.01, E = 0.5, D_MAX = 3, N = 401, STEP = 0.01;

export function fine(coarse, k = 5) {              // 81 values, every 0.05 m/s -> 401 values, every 0.01 m/s
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) { const j = Math.min(Math.floor(i / k), coarse.length - 2), f = i / k - j; out[i] = (1 - f) * coarse[j] + f * coarse[j + 1]; }
  return out;
}
export function stopping(b) {                      // worst-case stopping distance from every node speed; Infinity if the cart never stops
  const s = new Float64Array(N); let last = 0, sum = 0, alive = true;
  for (let i = 0; i < N; i++) {
    const g = (b[Math.min(i + 1, N - 1)] - b[Math.max(i - 1, 0)]) / (STEP * (i === 0 || i === N - 1 ? 1 : 2));
    alive = alive && b[i] > 1e-3; if (!alive) { s[i] = Infinity; continue; }
    const f = i * STEP / (b[i] * Math.max(1 + DT / 2 * g, 0.5)); if (i) sum += (f + last) * STEP / 2; last = f;
    s[i] = Math.max(sum - i * STEP * DT / 2, 0);
  }
  return s;
}
export function distanceToData(v) { const out = new Float64Array(N); for (let i = 0; i < N; i++) { let m = Infinity; for (const x of v) m = Math.min(m, Math.abs(i * STEP - x)); out[i] = m; } return out; }
export function assumed(mean, takeOff, setting) { return mean.map((m, i) => m - E - setting * takeOff[i]); }
export function shares(claimed, truth) {           // false-safe and false-unsafe shares of the region, from two stopping curves
  let fs = 0, fu = 0; const mid = (s, i) => Math.min(D_MAX, s[i] === Infinity ? Infinity : (s[i] + s[i - 1]) / 2);
  for (let i = 1; i < N; i++) { const a = mid(claimed, i), b = mid(truth, i); fs += Math.max(b - a, 0); fu += Math.max(a - b, 0); }
  return [fs / (N - 1) / D_MAX, fu / (N - 1) / D_MAX];
}
export function approach(edge, brake, v, e) {      // cruise at v, brake fully at the last moment the map allows; final distance (below 0: crash) and speed there
  const at = q => { const i = Math.min(Math.floor(q / STEP + 1e-9), N - 2), f = q / STEP - i; return i + 1 < N && f > 1e-9 ? (1 - f) * edge[i] + f * edge[i + 1] : edge[i]; };
  const b = q => { const i = Math.min(Math.floor(q / STEP), N - 2), f = q / STEP - i; return (1 - f) * brake[i] + f * brake[i + 1]; };
  const need = at(v); let d = 6, on = false;
  while (v > 0 && d >= 0) { on = on || d - v * DT < need; if (on) v = Math.max(v - (b(v) - e) * DT, 0); d -= v * DT; }
  return [d, v];
}
