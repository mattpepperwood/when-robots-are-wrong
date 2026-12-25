// Maths for the chapter 2 page. Tested against the Python lab in test.mjs.
export const Z = 1.959963984540054, DT = 0.01, G = 9.81, D0 = 4;

export function wilsonP(p, n, crit = Z) {
  const den = 1 + crit * crit / n, mid = (p + crit * crit / (2 * n)) / den;
  const half = crit * Math.sqrt(p * (1 - p) / n + crit * crit / (4 * n * n)) / den;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}
export const wilson = (k, n) => wilsonP(k / n, n);

function lgamma(x) {
  const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
  x -= 1; let a = 0.99999999999980993; const t = x + 7.5;
  g.forEach((c, i) => { a += c / (x + i + 1); });
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
export function betaCdf(x, a, b) {             // regularised incomplete beta, continued fraction
  if (x <= 0) return 0; if (x >= 1) return 1;
  if (x > (a + 1) / (a + b + 2)) return 1 - betaCdf(1 - x, b, a);
  const tiny = 1e-300; let c = 1, d = 1 - (a + b) * x / (a + 1); d = 1 / (Math.abs(d) < tiny ? tiny : d); let h = d;
  for (let m = 1; m < 1000; m++) {
    let e = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1 + e * d; d = 1 / (Math.abs(d) < tiny ? tiny : d); c = 1 + e / c; if (Math.abs(c) < tiny) c = tiny; h *= d * c;
    e = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 + e * d; d = 1 / (Math.abs(d) < tiny ? tiny : d); c = 1 + e / c; if (Math.abs(c) < tiny) c = tiny;
    const q = d * c; h *= q; if (Math.abs(q - 1) < 1e-14) break;
  }
  return Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x)) * h / a;
}
function solve(f, lo, hi) { for (let i = 0; i < 200; i++) { const m = (lo + hi) / 2; if (f(m) < 0) lo = m; else hi = m; } return (lo + hi) / 2; }
export const betaInv = (q, a, b) => solve(x => betaCdf(x, a, b) - q, 0, 1);
export function tCrit(df) {                    // two-sided 95%
  const x = betaInv(0.05, df / 2, 0.5); return Math.sqrt(df * (1 - x) / x);
}
export const clopperPearson = (k, n) => [k === 0 ? 0 : betaInv(0.025, k, n - k + 1), k === n ? 1 : betaInv(0.975, k + 1, n - k)];

export function effectiveTrials(fails, m) {
  const S = fails.length, r = fails.map(f => f / m), p = r.reduce((a, b) => a + b, 0) / S;
  if (fails.every(f => f === 0) || fails.every(f => f === m)) return S;
  if (fails.every(f => f === fails[0])) return S * m;
  const v = r.reduce((a, b) => a + (b - p) ** 2, 0) / (S - 1) / S;
  return Math.min(S * m, Math.max(S, p * (1 - p) / v));
}
export function sessionWilson(fails, m) {
  const S = fails.length, p = fails.reduce((a, b) => a + b, 0) / (S * m);
  return wilsonP(p, effectiveTrials(fails, m), tCrit(S - 1));
}
export function finalDistance(w, mu, v0, eps) {
  const vr = v0 * (1 + eps), trig = w[0] + w[1] * vr + w[2] * vr * vr;
  const coast = Math.max(Math.ceil((D0 - trig) / (v0 * DT)), 0), dv = mu * G * DT, st = Math.floor(v0 / dv);
  return D0 - DT * (coast * v0 + st * v0 - dv * st * (st + 1) / 2);
}
export function normal(rand) { return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()); }
export function testDays(w, S, m, rand = Math.random) {
  const fails = [];
  for (let s = 0; s < S; s++) {
    let mu; do mu = 0.5 + 0.055 * normal(rand); while (mu < 0.3 || mu > 0.7);
    let f = 0; for (let i = 0; i < m; i++) if (finalDistance(w, mu, 1.5 + 1.5 * rand(), 0.05 * normal(rand)) < 0) f++;
    fails.push(f);
  }
  return fails;
}
