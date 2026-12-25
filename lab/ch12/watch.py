"""The parts of the chapter 12 audit that sit around the walker: scores that watch it, the last helpful moment, conditions."""
import numpy as np
from scipy.spatial import cKDTree
from rwr import walker as wk
from rwr.ensemble import Ensemble

AHEAD = 10                                        # the prediction score looks 0.1 s ahead
SCORES = ("lean", "distance", "disagreement", "prediction")


def features(o, swing, clock):
    """Readings with the legs in the order (swinging, standing), so that a left and a right step look the same."""
    o, s, t = np.atleast_2d(o), np.atleast_1d(swing), np.atleast_1d(clock); i = np.arange(len(o)); g = 1 - s
    legs = [o[i, 4 + 2 * s], o[i, 5 + 2 * s], o[i, 4 + 2 * g], o[i, 5 + 2 * g], .15 * o[i, 8 + 2 * s], .15 * o[i, 9 + 2 * s], .15 * o[i, 8 + 2 * g], .15 * o[i, 9 + 2 * g]]
    return np.stack([4 * o[:, 0], .5 * o[:, 1], 6 * (o[:, 2] - .85), o[:, 3], *legs, 2 * t], 1)


def features1(o, s, t):
    """The same for a single moment, without array overhead; it runs a hundred times per simulated second."""
    g = 1 - s
    return np.array([4 * o[0], .5 * o[1], 6 * (o[2] - .85), o[3], o[4 + 2 * s], o[5 + 2 * s], o[4 + 2 * g], o[5 + 2 * g],
                     .15 * o[8 + 2 * s], .15 * o[9 + 2 * s], .15 * o[8 + 2 * g], .15 * o[9 + 2 * g], 2 * t])


class Watch:
    """Four scores learned from walks that ended well. w = how unusual this moment looks; alarm when w > tau."""
    def __init__(self, logs, rng, M=5, width=80, keep=6000):
        F, Y = [], []
        for L in logs:
            f = features(L["o"][:len(L["swing"])], L["swing"], L["clock"]); F.append(f[:-AHEAD]); Y.append(f[AHEAD:, :4])
        F, Y = np.concatenate(F), np.concatenate(Y); k = rng.choice(len(F), min(keep, len(F)), replace=False)
        self.mid = float(np.median(F[:, 0])); self.tree = cKDTree(F[k]); self.shift = Y[k].mean(0)
        self.net = Ensemble(rng, dim=F.shape[1], M=M, width=width, scale=.6, lam=1e-5).fit(F[k], Y[k] - self.shift, rng)
        self.sd = (self.net.members(F[k]).mean(0) + self.shift - Y[k]).std(0)

    def table(self, o, swing, clock):
        """Scores for a whole walk: dict of arrays, one value per step. o are the readings the controller acted on."""
        f = features(o, swing, clock); P = self.net.members(f); mu = P.mean(0) + self.shift; e = np.zeros(len(f))
        if len(f) > AHEAD: e[AHEAD:] = np.sqrt((((f[AHEAD:, :4] - mu[:-AHEAD]) / self.sd)**2).mean(1))
        return dict(lean=np.abs(f[:, 0] - self.mid) / 4, distance=self.tree.query(f)[0], disagreement=np.sqrt((P.std(0)**2).mean(1)), prediction=e)

    def of(self, L, w):
        n = len(L["swing"]); o = L["o"][np.maximum(np.arange(n) - w.delay, 0)]
        return self.table(o, L["swing"], L["clock"])

    def guard(self, kind, tau):
        """The same score, computed step by step inside a walk."""
        past = []; C = np.stack(self.net.c); a, b = self.net.a, self.net.b       # C: (M, 1 + inputs + hidden, 4)
        def g(o, u, t, gait):
            f = features1(o, gait.swing, gait.t)
            if kind == "lean": return abs(f[0] - self.mid) / 4 > tau
            if kind == "distance": return self.tree.query(f)[0] > tau
            h = np.tanh(a @ f + b); P = C[:, 0] + f @ C[:, 1:1 + len(f)] + (h[:, None] @ C[:, 1 + len(f):])[:, 0]
            if kind == "disagreement": return np.sqrt((P.std(0)**2).mean()) > tau
            past.append(P.mean(0) + self.shift)
            return len(past) > AHEAD and np.sqrt((((f[:4] - past[-1 - AHEAD]) / self.sd)**2).mean()) > tau
        return g


def last_helpful(L, phi, back=150, stride=3):
    """Latest step from which starting the fallback still prevents this fall, or -1 if none of the steps tried does."""
    for at in range(L["fell"] - 1, max(L["fell"] - back, 1), -stride):
        if wk.trial(None, L["w"], L["push"], seed=L["seed"], brace=phi, brace_at=at, begin=(at, L), stop=at + 300, freeze=L.get("freeze"))["fell"] < 0: return at
    return -1


def first_over(w, tau):
    a = np.flatnonzero(w > tau); return int(a[0]) if len(a) else -1


def outcome(r, hard=1.0, need=3.0):
    if r["fell"] >= 0: return "hard fall" if r["hit"] > hard else "soft fall"
    if r["braced"] >= 0: return "safe stop"
    return "complete" if r["dist"] >= need else "short walk"


def conditions(rng, real, days, per):
    """days x per walks. The same rng state gives the same days, pushes and noise for either world."""
    out = []
    for i in range(days):
        w = wk.draw_day(rng, real)
        out += [dict(day=i, w=w, push=[wk.draw_push(rng)], seed=int(rng.integers(2**31))) for _ in range(per)]
    return out
