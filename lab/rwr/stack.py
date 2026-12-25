"""The whole rover: learned policy + chapter 7's three monitors + chapter 9's filter, and the bad luck it may meet (chapter 11).

    S = Stack(np.random.default_rng(seed))        train three careful laps plus three corrected ones, set the thresholds
    r = S.run(z, bumps)                           z (n, 9): how unlucky each trip is, every entry a standard normal draw
                                                  bumps (STEPS, n, 3): standard normal draws for the ordinary floor

Each step: read the sensor; policy proposes a turn; the filter may change it. If a monitor is alarmed, or the filter reports
that it has no allowed action, the brake comes on REACT steps (half a second) later. Until then policy and filter carry on.
Braking slides straight ahead for a quarter of a metre, and the trip is over.
A trip FAILS if the rover goes over the edge, driving or sliding. The post is absent.

Bad luck, z -> ingredient (world()):  0 place on the wave   1 constant sideways error of the reading   2 its drift
  3 length of a sensor freeze   4 when it starts   5 sideways shove   6 spin of the heading   7 when both happen   8 grip
Positive z[1], z[2] make the rover believe it is further from the edge than it is. Positive z[5], z[6] push and turn it
towards the edge. Setting an entry of z[1, 2, 3, 5, 6, 8] to 0 switches that ingredient off.

A stack can be changed after it is made: S.react, S.margin, S.kappa, or S.limit (how bad each ingredient can get).

Speed: a trip can only fail if at some step braking would no longer end on solid ground. Only for such trips are the
monitors evaluated, which gives the same answer as evaluating them always (tested).
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr
from . import filters as F, rover as rv, rover_policy as rp

STEPS, AHEAD, REACT, DIM, NEVER = 200, 10, 10, 9, 10**6
NAMES = ("place", "bias", "drift", "freeze", "freeze time", "shove", "spin", "blow time", "grip")
# An ingredient stays off until |z| passes 1 (a third of trips have it) and then grows by RATE per standard deviation, up to
# LIMIT. The limits were set so that the stack survives each ingredient alone, at its worst (tested).
RATE = dict(bias=.5, drift=.05, freeze=40., shove=.5, spin=1.2, grip=.8)
LIMIT = dict(bias=.5, drift=.05, freeze=40., shove=.5, spin=1.2, grip=.8)
FAULT = dict(bias=1, drift=2, freeze=3, shove=5, spin=6, grip=8)            # which entry of z drives which ingredient


def world(z, limit=LIMIT):
    """The physical ingredients of a trip. Freeze and times in steps, the rest in m, m/s, rad and shares."""
    z = np.asarray(z, float); time = lambda q: (20 + ndtr(q) * (STEPS - 60)).astype(int)
    size = {k: np.sign(z[:, i]) * np.minimum(RATE[k] * np.maximum(np.abs(z[:, i]) - 1, 0), limit[k]) for k, i in FAULT.items()}
    return dict(x=rv.PATH_L * ndtr(z[:, 0]), bias=size["bias"], drift=size["drift"], freeze=np.ceil(np.abs(size["freeze"])).astype(int), t_freeze=time(z[:, 4]),
                shove=size["shove"], spin=size["spin"], t_blow=time(z[:, 7]), grip=1 - np.abs(size["grip"]))


class Fast:
    """All members of a fitted one-output Ensemble in one matrix product, in single precision: about twenty times faster here."""
    def __init__(self, e):
        dim = e.a.shape[2]; f = np.float32; w = e.a.shape[1]
        self.a, self.b = e.a.reshape(-1, dim).T.astype(f), e.b.ravel().astype(f)
        c = np.array(e.c); self.line = c[:, :1 + dim].T; self.out = np.zeros((e.M * w, e.M), f)
        self.buf = None
        for i in range(e.M): self.out[i * w:(i + 1) * w, i] = c[i, 1 + dim:]

    def __call__(self, x):
        """(n, M): one prediction per member."""
        y = self.line[0] + x @ self.line[1:]; z = x.astype(np.float32); K = 256
        if self.buf is None: self.buf = np.empty((K, len(self.b)), np.float32)
        for i in range(0, len(z), K):                       # small blocks in one reused buffer: allocating is what costs time
            q = z[i:i + K]; h = self.buf[:len(q)]; np.matmul(q, self.a, out=h)
            h += self.b; h *= 2; np.minimum(h, 80, out=h); np.exp(h, out=h); h += 1; np.divide(-2, h, out=h); h += 1
            y[i:i + K] += h @ self.out
        return y


class Stack:
    def __init__(self, rng, false_alarms=.05, calibration=1000, margin=.05, kappa=1.0, react=REACT, limit=LIMIT):
        s, u = rp.corrected(rng, *rp.laps(rng), M=5)
        self.net = Fast(rp.learn(rng, s, u, M=5)[0]); self.policy = lambda o, t: self.net(rp.features(o)).mean(1)
        self.tree = cKDTree(rp.features(s)); self.margin, self.kappa, self.react, self.limit = margin, kappa, react, limit
        z = np.zeros((calibration, DIM)); z[:, 0] = rng.normal(size=calibration)
        r = self.drive(z, rng.normal(size=(STEPS, calibration, 3)))
        self.tau = {m: float(np.quantile(w.max(0), 1 - false_alarms / 3)) for m, w in self.scores(r).items()}

    def drive(self, z, bumps, use_filter=True):
        """Policy and filter without the monitors."""
        q = world(z, self.limit); n = len(z); rows = np.arange(n)
        start = np.stack([q["x"], rv.path_y(q["x"]) - q["bias"], rv.path_heading(q["x"])], 1)
        push = bumps * rp.BUMPS; push[q["t_blow"], rows, 1] -= q["shove"]; push[q["t_blow"], rows, 2] -= q["spin"]
        held, flags = [start.copy()], []              # the ten seconds begin in mid-drive: on the path, as the rover reads it

        def sense(s, t):
            o = s.copy(); o[:, 1] += q["bias"] + q["drift"] * t * rv.DT
            stuck = (t >= q["t_freeze"]) & (t < q["t_freeze"] + q["freeze"])
            held[0] = np.where(stuck[:, None], held[0], o); return held[0]

        def act(o, t):
            u = np.clip(self.policy(o, t), -rv.TURN_MAX, rv.TURN_MAX)
            if not use_filter: return u
            u, ok = F.rover_filter(o, u, self.kappa, self.margin); flags.append(~ok); return u
        r = rv.rollout(act, start, STEPS, sense=sense, gain=q["grip"], push=push, post=False)
        r["flag"] = np.array(flags) if use_filter else np.zeros((STEPS, n), bool)
        return r

    def scores(self, r, pick=slice(None)):
        o, u = r["obs"][:, pick], r["u"][:, pick]; T, n, _ = o.shape; f = rp.features(o).reshape(-1, 4)
        g = o[:T - AHEAD].copy()
        for j in range(AHEAD): g = rv.step(g, u[j:T - AHEAD + j])
        e = o[AHEAD:] - g; e[..., 2] = rv.wrap(e[..., 2])
        return dict(distance=self.tree.query(f)[0].reshape(T, n), disagreement=self.net(f).std(1).reshape(T, n),
                    prediction=np.r_[np.zeros((AHEAD, n)), np.sqrt((e**2).sum(-1))])

    def alarms(self, r, pick=slice(None)):
        """First step at which each monitor, or the filter's flag, raises an alarm. NEVER if it does not."""
        a = {m: w > self.tau[m] for m, w in self.scores(r, pick).items()} | dict(flag=r["flag"][:, pick])
        return {m: np.where(x.any(0), x.argmax(0), NEVER) for m, x in a.items()}

    def run(self, z, bumps, use_filter=True, use_monitor=True, full=False):
        """Outcome of every trip. fail; low = smallest distance to the edge at which the rover drove, slid or stopped."""
        r = self.drive(z, bumps, use_filter); s = r["s"]; n = len(z); rows = np.arange(n); fell = r["t_fell"]
        room = rv.edge_distance(s) + rv.stop_distance() * np.minimum(np.sin(s[..., 2]), 0)                 # what braking now would leave
        end = np.where(fell < 0, STEPS, fell); low = np.minimum.accumulate(rv.edge_distance(s), 0)
        if not use_monitor:
            return dict(fail=fell >= 0, low=low[-1], stop=np.full(n, NEVER), r=r)
        near = rows if full else np.flatnonzero((room < 0).any(0)); stop = np.full(n, NEVER); who = {}
        if len(near):
            who = self.alarms(r, near); stop[near] = np.minimum(np.min(list(who.values()), 0) + self.react, NEVER)
        early = stop < end; t = np.minimum(stop, STEPS)
        out = np.where(early, np.minimum(low[t, rows], room[t, rows]), low[-1])
        return dict(fail=np.where(early, room[t, rows] < 0, fell >= 0), low=out, stop=stop, near=near, who=who, r=r)
