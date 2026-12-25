// Maths for the chapter 9 page. Tested against the Python lab in test.mjs.
export const DT = 0.01, B0 = 0.5 * 9.81, U_GO = 2, E = 0.5, B = B0 - E;
export const RT = 0.05, TURN = 1.5, EDGE = -1.2, GRIP = 0.8, TOL = 1e-9;
export const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

export function stopConstant(v, b) { const dv = b * DT, n = Math.floor(v / dv + 1e-12); return DT * (n * v - dv * n * (n + 1) / 2); }
export function fastestStoppable(q, b) { const g = Math.max(q, 0) / (b * DT * DT), n = Math.floor((1 + Math.sqrt(1 + 8 * g)) / 2); return b * DT * (n + (g - n * (n - 1) / 2) / n); }
export function cartFilter(d, v, u, kappa, c = 0, b = B) {
  const need = stopConstant(v, b), h = d - c - need, ok = h >= -TOL;
  const most = ok ? (fastestStoppable(need + kappa * h, b) - b * DT - v) / DT - E : -B0;
  return { u: clamp(Math.min(u, most), -B0, U_GO), ok };
}
export function distanceFilter(d, v, u, kappa) { return { u: clamp(Math.min(u, (kappa * Math.max(d, 0) / DT - v) / DT - E), -B0, U_GO), ok: true }; }
// The heedless driver. o: v0, d0, want, filter ("none" | "distance" | "braking"), kappa, c, grip (friction), delay (steps), repair, e (push), steps
export function driveCart(o) {
  let d = o.d0, v = o.v0; const hist = Array(o.delay + 1).fill([d, v]), sent = Array(o.delay).fill(0), path = [[d, v, 0]], full = o.grip * 9.81; let changed = 0, t = 0;
  for (; t < o.steps; t++) {
    let [a, b] = hist[hist.length - 1 - o.delay];
    if (o.repair) for (const u of sent.slice(sent.length - o.delay)) { b = Math.max(b + (u + E) * DT, 0); a -= b * DT; }
    const up = clamp(10 * (o.want - b), -B0, U_GO);
    const u = o.filter === "none" ? up : (o.filter === "distance" ? distanceFilter(a, b, up, o.kappa) : cartFilter(a, b, up, o.kappa, o.c)).u;
    sent.push(u); if (Math.abs(u - up) > 1e-6) changed++;
    v = Math.max(v + (Math.max(u, -full) + o.e) * DT, 0); d -= v * DT; hist.push([d, v]); path.push([d, v, u]);
    if (d < -1e-6) return { path, crash: true, seconds: (t + 1) * DT, changed };
    if (v <= 0.01 && t > 20) { t++; break; }
  }
  return { path, crash: false, seconds: t * DT, changed, still: v <= 0.01 };
}
export const wrap = a => { const m = 2 * Math.PI; return ((a + Math.PI) % m + m) % m - Math.PI; };
export function roverStep(s, turn, gain) {
  const d = clamp(turn, -TURN, TURN) * gain * RT, chord = RT * (Math.abs(d) < 1e-12 ? 1 : Math.sin(d / 2) / (d / 2)), mid = s[2] + d / 2;
  return [s[0] + chord * Math.cos(mid), s[1] + chord * Math.sin(mid), wrap(s[2] + d)];
}
export const drop = (th, grip) => Math.sin(th) < 0 ? (1 - Math.abs(Math.cos(th))) / (grip * TURN) : 0;
export const roverBarrier = (s, c, grip) => s[1] - EDGE - c - drop(s[2], grip);
export function roverFilter(s, up, kappa, c = 0, grip = GRIP, halvings = 16) {
  up = clamp(up, -TURN, TURN); const h = roverBarrier(s, c, grip), goal = (1 - kappa) * h - TOL, away = Math.cos(s[2]) >= 0 ? TURN : -TURN;
  const allowed = u => Math.min(roverBarrier(roverStep(s, u, grip), c, grip), roverBarrier(roverStep(s, u, 1), c, grip)) >= goal;
  if (h < -TOL) return { u: away, ok: false }; if (allowed(up)) return { u: up, ok: true };
  let best = away;
  for (const side of [away, -away]) {
    if (!allowed(side)) continue; let bad = up, good = side;
    for (let i = 0; i < halvings; i++) { const m = (bad + good) / 2; if (allowed(m)) good = m; else bad = m; }
    if (Math.abs(good - up) < Math.abs(best - up)) best = good;
  }
  return { u: best, ok: true };
}
// The rover with a constant wish `turn`. o: s0, turn, on, kappa, c, gain (what the floor delivers), steps
export function driveRover(o) {
  let s = o.s0; const path = [s], turns = [], marks = [];
  for (let t = 0; t < o.steps; t++) {
    const u = o.on ? roverFilter(s, o.turn, o.kappa, o.c).u : clamp(o.turn, -TURN, TURN); turns.push(u); marks.push(Math.abs(u - o.turn) > 1e-6);
    s = roverStep(s, u, o.gain); path.push(s); if (s[1] < EDGE) return { path, turns, marks, fell: true };
  }
  return { path, turns, marks, fell: false };
}
