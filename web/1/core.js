// Maths for the chapter 1 page. Tested against the Python lab in test.mjs.
export const DT = 0.01, E = 0.5, B0 = 0.5 * 9.81, B1 = 0.3 * 9.81, START = 4;
export const trueBrake = v => B1 + (B0 - B1) / (1 + Math.exp((v - 2.8) / 0.2));       // the wheels start to slide near 2.8 m/s
export function fitLine(v, y) {                    // least squares: [slope, level]
  const n = v.length, mv = v.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n; let a = 0, b = 0;
  for (let i = 0; i < n; i++) { a += (v[i] - mv) * (y[i] - my); b += (v[i] - mv) ** 2; } return [a / b, my - a / b * mv];
}
export function record(top, n = 60, rand = Math.random) { const v = [], y = []; for (let i = 0; i < n; i++) { const q = .2 + (top - .2) * rand(); v.push(q); y.push(trueBrake(q) + 2 * E * (rand() - .5)); } return { v, y }; }
export function stopFrom(v, brake) { let s = 0; for (let k = 0; v > 0; k++) { if (k > 4000) return Infinity; v = Math.max(v - brake(v) * DT, 0); s += v * DT; } return s; }
export const trueStop = v => stopFrom(v, q => trueBrake(q) - E);
export const believedStop = (line, v) => stopFrom(v, q => line[0] * q + line[1] - E);
export function brakeNow(d, v, e) { const p = [[d, v]]; while (v > 0 && d >= 0) { v = Math.max(v - (trueBrake(v) - e) * DT, 0); d -= v * DT; p.push([d, v]); } return p; }
export function verdict(line, d, v) { const says = d >= believedStop(line, v), is = d >= trueStop(v); return says ? (is ? "safe" : "false-safe") : (is ? "false-unsafe" : "too late"); }
export function areas(line, n = 200) { let a = 0, b = 0; for (let j = 0; j < n; j++) { const v = (j + .5) * 4 / n, s = Math.min(3, believedStop(line, v)), t = Math.min(3, trueStop(v)); a += Math.max(t - s, 0); b += Math.max(s - t, 0); } return [a / n / 3, b / n / 3]; }
export function trial(line, margin, v0, eps, e) {  // drive at v0, brake when the model (misreading the speed by eps) says there is just the margin left
  const trigger = believedStop(line, v0 * (1 + eps)) + margin; let d = START, v = v0, on = false, t = 0;
  while (v > 0 && d >= 0 && t < 20) { on = on || d <= trigger; if (on) v = Math.max(v - (trueBrake(v) - e) * DT, 0); d -= v * DT; t += DT; }
  return { d, hit: d < 0 ? v : 0, t, v0 };
}
export function outcome(r, near = .05, far = .30, limit = 5) { return r.d < 0 ? 0 : r.t > limit + 1e-6 ? 4 : r.d < near ? 1 : r.d <= far ? 2 : 3; }   // crash, near miss, on target, too early, out of time
export function normal(rand = Math.random) { return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()); }
