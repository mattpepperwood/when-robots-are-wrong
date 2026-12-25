"""A small rover on a plane: the shared robot of chapters 5, 7, 9 and 11. An invented teaching example.

State   (..., 3) array: x (m, forward), y (m, to the left), theta (rad, heading; 0 = along +x, positive = left).
Action  turn rate (rad/s), limited to +-TURN_MAX. Speed (m/s) is SPEED unless the policy returns (turn, speed),
        limited to 0..SPEED_MAX. One step is DT seconds; motion within a step is an exact circular arc.
World   a post at the origin; a wavy path y = path_y(x); a cliff edge along the line y = CLIFF_Y
        (solid ground is y > CLIFF_Y, on the rover's right as it drives along +x).
Failure hit(s): body touches the post. fell(s): centre is over the edge.
Braking locks the steering: the rover slides straight for stop_distance(speed). can_stop(s) says whether
        it would still end on solid ground: the last moment to stop is the last step where this is true.

rollout(policy, start, steps, ...) runs n rovers at once. policy(obs, t) -> turn (n,) or (turn, speed).
  sense(state, t) -> obs    what the policy sees (default: the true state). See Glitch.
  gain                      share of the commanded turn the floor delivers (1 = all); number, (n,) or f(t)
  push                      (steps, n, 3) array added to the state after each step: gusts, shoves, noise
  post, cliff               switch each hazard on or off. A rover that fails stays where it failed.
Returns dict: s (steps+1, n, 3), u (steps, n) delivered-limit commands, obs (steps, n, 3),
  t_hit and t_fell (n,) = first step index at which it happened, or -1.
"""
import numpy as np

DT, SPEED, SPEED_MAX, TURN_MAX, BRAKE = 0.05, 1.0, 1.5, 1.5, 2.0
POST_R, BODY_R, CLIFF_Y = 0.20, 0.15, -1.2
PATH_A, PATH_L = 0.5, 6.0


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def step(s, turn, speed=SPEED, gain=1.0):
    """One DT. The turn command is limited first, then multiplied by the floor's gain."""
    s = np.asarray(s, float)
    v = np.clip(speed, 0.0, SPEED_MAX)
    d = np.clip(turn, -TURN_MAX, TURN_MAX) * gain * DT       # heading change
    chord = v * DT * np.sinc(d / (2 * np.pi))                 # straight-line length of the arc
    mid = s[..., 2] + d / 2
    return np.stack([s[..., 0] + chord * np.cos(mid), s[..., 1] + chord * np.sin(mid), wrap(s[..., 2] + d)], -1)


def hit(s):
    return np.hypot(s[..., 0], s[..., 1]) < POST_R + BODY_R


def fell(s):
    return s[..., 1] < CLIFF_Y


def edge_distance(s):
    return s[..., 1] - CLIFF_Y


def stop_distance(speed=SPEED):
    return np.asarray(speed) ** 2 / (2 * BRAKE)


def can_stop(s, speed=SPEED):
    return edge_distance(s) + stop_distance(speed) * np.minimum(np.sin(s[..., 2]), 0.0) >= 0


# --- the path, and a demonstrator that follows it ---------------------------------------------
def path_y(x):
    return PATH_A * np.sin(2 * np.pi * np.asarray(x) / PATH_L)


def path_heading(x):
    return np.arctan(PATH_A * 2 * np.pi / PATH_L * np.cos(2 * np.pi * np.asarray(x) / PATH_L))


def follow(s, y_ref, heading_ref, turn_ref=0.0, k_y=2.0, k_theta=2.5):
    """Steer towards a reference line: feed-forward turn plus corrections for offset and heading."""
    return np.clip(turn_ref - k_y * (s[..., 1] - y_ref) - k_theta * wrap(s[..., 2] - heading_ref), -TURN_MAX, TURN_MAX)


def path_expert(s, t=None):
    """The demonstrator for the wavy path. Usable as a policy."""
    x = s[..., 0]
    k = 2 * np.pi / PATH_L
    slope = PATH_A * k * np.cos(k * x)
    turn_ref = SPEED * (-PATH_A * k**2 * np.sin(k * x)) / (1 + slope**2) ** 1.5
    return follow(s, path_y(x), path_heading(x), turn_ref)


def detour_expert(s, side, width=0.7, half=2.2):
    """The demonstrator for the post: swing out by `width` metres to side (+1 left, -1 right) and return."""
    x = s[..., 0]
    k = np.pi / half
    inside = np.abs(x) < half
    y = np.where(inside, side * width * 0.5 * (1 + np.cos(k * x)), 0.0)
    slope = np.where(inside, -side * width * 0.5 * k * np.sin(k * x), 0.0)
    bend = np.where(inside, -side * width * 0.5 * k**2 * np.cos(k * x), 0.0)
    return follow(s, y, np.arctan(slope), SPEED * bend / (1 + slope**2) ** 1.5)


# --- sensor glitches --------------------------------------------------------------------------
class Glitch:
    """A sensor that sometimes sticks. At each step an unstuck reading sticks with chance p for `length` steps.

    kind 'freeze': repeats the last good reading. kind 'bias': adds `bias` (3 numbers) to the true state.
    Make a new Glitch for every rollout call. `active` lists, per step, which rovers were affected.
    """
    def __init__(self, rng, p, length, kind="freeze", bias=(0, 0.5, 0)):
        self.rng, self.p, self.length, self.kind, self.bias = rng, p, length, kind, np.asarray(bias, float)
        self.left, self.held, self.active = None, None, []

    def __call__(self, s, t):
        n = len(s)
        if self.left is None:
            self.left, self.held = np.zeros(n, int), s.copy()
        self.left = np.maximum(self.left - 1, 0)
        start = (self.left == 0) & (self.rng.random(n) < self.p)
        self.left[start] = self.length
        on = self.left > 0
        self.held = np.where(on[:, None], self.held, s)
        self.active.append(on)
        return np.where(on[:, None], self.held if self.kind == "freeze" else s + self.bias, s)


def rollout(policy, start, steps, *, sense=None, gain=1.0, push=None, post=True, cliff=True):
    s = np.array(start, float)
    n = len(s)
    S, U, O = np.empty((steps + 1, n, 3)), np.empty((steps, n)), np.empty((steps, n, 3))
    t_hit, t_fell = np.full(n, -1), np.full(n, -1)

    def check(t):
        ok = (t_hit < 0) & (t_fell < 0)
        if post: t_hit[ok & hit(s)] = t
        if cliff: t_fell[ok & fell(s) & (t_hit < 0)] = t

    S[0] = s
    check(0)
    for t in range(steps):
        obs = s if sense is None else sense(s, t)
        out = policy(obs, t)
        turn, speed = out if isinstance(out, tuple) else (out, SPEED)
        new = step(s, turn, speed, gain(t) if callable(gain) else gain)
        if push is not None:
            new = new + push[t]
            new[:, 2] = wrap(new[:, 2])
        alive = (t_hit < 0) & (t_fell < 0)
        s = np.where(alive[:, None], new, s)
        S[t + 1], U[t], O[t] = s, np.clip(turn, -TURN_MAX, TURN_MAX), obs
        check(t + 1)
    return dict(s=S, u=U, obs=O, t_hit=t_hit, t_fell=t_fell)
