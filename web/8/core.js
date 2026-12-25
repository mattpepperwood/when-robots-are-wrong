// Maths for the chapter 8 page. Tested against the Python lab in test.mjs.
export const DT = 0.01, B0 = 0.5 * 9.81, U_GO = 2, D_MAX = 3, V_MAX = 4, D_LO = -2;

export function stopConstant(v, b) {            // worst-case stopping distance, summed step by step in closed form
  const dv = b * DT, n = Math.floor(v / dv + 1e-12);
  return DT * (n * v - dv * n * (n + 1) / 2);
}
export function drive(d, v, b) {                 // full braking with net deceleration b; every step until stop or wall
  const path = [[d, v]];
  while (v > 0 && d >= 0) { v = Math.max(v - b * DT, 0); d -= v * DT; path.push([d, v]); }
  return path;
}
// How a point between nodes is read. q is a position in cells; up = true if larger is worse.
function place(q, n, rule, up) {
  q = Math.min(Math.max(q, 0), n - 1);
  const r = Math.round(q); if (Math.abs(q - r) < 1e-9) q = r;
  if (rule === "nearest") q = Math.floor(q + 0.5);
  if (rule === "worst") q = up ? Math.ceil(q) : Math.floor(q);
  const i = Math.min(Math.floor(q), n - 2); return [i, q - i];
}
export function solve(cell, rule, hold, eMax) {
  const nd = Math.round((D_MAX - D_LO) / cell) + 1, nv = Math.round(V_MAX / cell) + 1, n = nd * nv;
  const moves = [];
  for (const u of [-B0, 0, U_GO]) for (const e of [-eMax, eMax]) {
    const at = new Int32Array(n), fd = new Float64Array(n), fv = new Float64Array(n);
    for (let j = 0; j < nv; j++) {
      let v = j * cell, back = 0; for (let k = 0; k < hold; k++) { v = Math.max(v + (u + e) * DT, 0); back += v * DT; }
      const [b, g] = place(v / cell, nv, rule, true);
      for (let i = 0; i < nd; i++) { const [a, f] = place(i - back / cell, nd, rule, false), k = i * nv + j; at[k] = a * nv + b; fd[k] = f; fv[k] = g; }
    }
    moves.push([at, fd, fv]);
  }
  let V = new Float64Array(n); for (let i = 0; i < nd; i++) V.fill(D_LO + i * cell, i * nv, (i + 1) * nv);
  const margin = V.slice(); let sweeps = 0, change = 1;
  while (change >= 1e-9 && sweeps < 5000) {
    const W = new Float64Array(n); change = 0; sweeps++;
    for (let k = 0; k < n; k++) {
      let best = -Infinity;
      for (let m = 0; m < 6; m += 2) {
        let worst = Infinity;
        for (let e = 0; e < 2; e++) {
          const [at, fd, fv] = moves[m + e], a = at[k], f = fd[k], g = fv[k];
          const x = (1 - f) * ((1 - g) * V[a] + g * V[a + 1]) + f * ((1 - g) * V[a + nv] + g * V[a + nv + 1]);
          if (x < worst) worst = x;
        }
        if (worst > best) best = worst;
      }
      W[k] = Math.min(margin[k], best); change = Math.max(change, Math.abs(W[k] - V[k]));
    }
    V = W;
  }
  return { V, nd, nv, cell, rule, sweeps };
}
export function read(S, d, v) {
  const [a, f] = place((d - D_LO) / S.cell, S.nd, S.rule, false), [b, g] = place(v / S.cell, S.nv, S.rule, true), k = a * S.nv + b, V = S.V;
  return (1 - f) * ((1 - g) * V[k] + g * V[k + 1]) + f * ((1 - g) * V[k + S.nv] + g * V[k + S.nv + 1]);
}
export function compare(S, eMax, nd = 300, nv = 400) {       // verdict map and error shares on an even tiling of the region
  const map = new Uint8Array(nd * nv); let fs = 0, fu = 0;
  for (let j = 0; j < nv; j++) {
    const v = (j + .5) * V_MAX / nv, need = stopConstant(v, B0 - eMax);
    for (let i = 0; i < nd; i++) {
      const d = (i + .5) * D_MAX / nd, truth = d >= need, says = read(S, d, v) >= 0;
      map[j * nd + i] = (says ? 1 : 0) + (truth ? 2 : 0); if (says && !truth) fs++; if (!says && truth) fu++;   // 0 unsafe, 1 false-safe, 2 false-unsafe, 3 safe
    }
  }
  return { map, nd, nv, fsv: fs / (nd * nv), fuv: fu / (nd * nv) };
}
export function unsafeShare(eMax, n = 2000) { let a = 0; for (let j = 0; j < n; j++) a += Math.min(stopConstant((j + .5) * V_MAX / n, B0 - eMax), D_MAX); return a / n / D_MAX; }
