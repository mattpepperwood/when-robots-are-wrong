// Look-ups over the lab's results for the chapter 6 page. No calibration is computed here.
export function misses(D, kind, i) {                 // kind: "constant" or "scaled"; i: index of the stated level
  const room = D.replay[kind][i], fast = D.replay.x.map(x => x >= 2.5), c = (f) => room.filter((r, k) => r < 0 && fast[k] === f).length;
  return { room, slow: c(false), fast: c(true), nSlow: fast.filter(f => !f).length, nFast: fast.filter(f => f).length };
}
export const floorAt = (D, kind, i) => { const f = D.floor[kind][i]; return { grip: f.grip, all: f.all.mean, groups: f.groups }; };
export const daysAt = (D, i) => D.days[i];
