// Maths for the chapter 5 page. Tested against the Python lab in test.mjs.
export const EULER = 1.2703628454614782, HOLE = [0.1, 0.6];
export const gear = (u, depth = 0) => 1.5 * Math.tanh(1.6 * u) - depth * Math.exp(-0.5 * ((u - 0.35) / 0.07) ** 2);
export const normal = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

export function solveSPD(A, b) {               // Cholesky; A is overwritten
  const n = b.length, x = b.slice();
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < j; k++) A[j][j] -= A[j][k] ** 2;
    A[j][j] = Math.sqrt(A[j][j]);
    for (let i = j + 1; i < n; i++) { let s = A[i][j]; for (let k = 0; k < j; k++) s -= A[i][k] * A[j][k]; A[i][j] = s / A[j][j]; }
  }
  for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= A[i][k] * x[k]; x[i] /= A[i][i]; }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= A[k][i] * x[k]; x[i] /= A[i][i]; }
  return x;
}
export function ridge(F, y, lam) {
  const p = F[0].length, A = Array.from({ length: p }, () => new Array(p).fill(0)), b = new Array(p).fill(0);
  F.forEach((f, r) => { for (let i = 0; i < p; i++) { b[i] += f[i] * y[r]; for (let j = 0; j <= i; j++) A[i][j] += f[i] * f[j]; } });
  for (let i = 0; i < p; i++) A[i][i] += lam;
  return solveSPD(A, b);
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const feat = (u, a, b) => [1, u, ...a.map((w, i) => Math.tanh(w * u + b[i]))];

// a, b: hidden weights per member; index: which readings each member sees
export function fitEnsemble(a, b, u, y, index, lam) {
  return a.map((ai, m) => {
    const F = u.map(x => feat(x, ai, b[m])), k = index[m], c = ridge(k.map(i => F[i]), k.map(i => y[i]), lam * u.length);
    const seen = new Set(k), out = u.map((_, i) => i).filter(i => !seen.has(i));
    const g = ridge(out.map(i => [1, u[i]]), out.map(i => Math.log((y[i] - dot(F[i], c)) ** 2 + 1e-12) + EULER), 1e-6);
    return { a: ai, b: b[m], c, g };
  });
}
export function predict(E, x) {
  const mu = E.map(m => dot(feat(x, m.a, m.b), m.c)), mean = mu.reduce((s, v) => s + v, 0) / mu.length;
  return { mu, mean, sdE: Math.sqrt(mu.reduce((s, v) => s + (v - mean) ** 2, 0) / mu.length),
           sdN: Math.sqrt(E.reduce((s, m) => s + Math.exp(m.g[0] + m.g[1] * x), 0) / E.length) };
}
export function drawLog(rand, n, noise, hole) {   // commands outside the hole, readings from the sound gear
  const gap = hole[1] - hole[0], u = [], y = [];
  for (let i = 0; i < n; i++) { let v = -1 + (2 - gap) * rand(); if (v > hole[0]) v += gap; u.push(v); y.push(gear(v) + noise * (0.04 + 0.05 * (v + 1)) * normal(rand)); }
  return { u, y };
}
export const resample = (rand, M, n) => Array.from({ length: M }, () => Array.from({ length: n }, () => Math.floor(rand() * n)));

// --- the rover ---------------------------------------------------------------
export const DT = 0.05, TURN_MAX = 1.5, TRIP = 120, REACH = 0.35, CLIFF = -1.2;
const wrap = a => { a = (a + Math.PI) % (2 * Math.PI); return (a < 0 ? a + 2 * Math.PI : a) - Math.PI; };
export function step(s, turn) {
  const d = Math.max(-TURN_MAX, Math.min(TURN_MAX, turn)) * DT, ch = DT * (d === 0 ? 1 : Math.sin(d / 2) / (d / 2)), m = s[2] + d / 2;
  return [s[0] + ch * Math.cos(m), s[1] + ch * Math.sin(m), wrap(s[2] + d)];
}
export function planOf(net, i, s, scale, k) {     // the first k turns member i plans from state s
  const q = s.map((v, j) => v / scale[j]), f = [1, ...q, ...net.a[i].map((w, h) => Math.tanh(w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + net.b[i][h]))];
  const out = new Array(k).fill(0);
  f.forEach((v, r) => { const c = net.c[i][r]; for (let j = 0; j < k; j++) out[j] += v * c[j]; });
  return out;
}
export const share = (P, s) => Math.max(0, Math.min(1, planOf(P.which, 0, s, P.scale, 1)[0]));
export function averagePlan(P, s, k) {
  const all = P.avg.a.map((_, i) => planOf(P.avg, i, s, P.scale, k)); return all[0].map((_, j) => all.reduce((t, p) => t + p[j], 0) / all.length);
}
export const startLine = r => [-3, 0.1 * normal(r), 0.05 * normal(r)];
export function trip(P, kind, k, s, rand) {        // kind: average, redraw, commit
  const path = [s], once = rand() < 0.5 ? 0 : 1; let plan;
  const over = () => Math.hypot(s[0], s[1]) < REACH ? "post" : s[1] < CLIFF ? "edge" : "";
  for (let t = 0; t < TRIP; t++) {
    if (t % k === 0) plan = kind === "average" ? averagePlan(P, s, k) : planOf(P.sides, kind === "commit" ? once : rand() < share(P, s) ? 1 : 0, s, P.scale, k);
    s = step(s, plan[t % k]); path.push(s);
    if (over()) return { path, end: over() };
  }
  return { path, end: "" };
}
