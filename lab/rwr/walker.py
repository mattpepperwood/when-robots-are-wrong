"""A small planar walker in MuJoCo: the robot of chapter 12. An invented teaching example, not a model of a real robot.

Body    torso and two legs, each with a hip and a knee and a short stiff foot; it can only move forward/back, up/down
        and pitch. 28 kg, hips 0.93 m above the floor when the legs are straight. Four motors with torque limits;
        each drive damps its own joint.
Gait    a small parametric policy (13 numbers, THETA_NAMES). Each step has a swing leg and a stance leg. The swing foot
        is placed further out when the body leans or moves faster; the stance hip keeps the torso level. The form follows
        SIMBICON (Yin, Loken and van de Panne, 2007); the numbers are found by search, not by hand (ch12/train.py).
Brace   the fallback: spread the feet, bend the knees, stay down. It ends the walk; it cannot walk.
Policies see readings at 100 Hz with noise and delay. Physics runs at 400 Hz.

World   floor grip, payload, motor strength, pitch bias, delay, noise ... see SIM and the draw_* functions in ch12.
trial(theta, world, pushes, ...) -> dict with outcome fields and, if asked, the log.
"""
import math
from dataclasses import dataclass, field, replace
import numpy as np
import mujoco

DT, SUB = 0.01, 4
L1, L2, FOOT, HALF_TORSO = 0.44, 0.44, 0.05, 0.25
KP, KD = 300.0, 8.0          # stiffness asked for by the policy at 100 Hz; damping done inside each drive, without delay
FALL_HIP, FALL_PITCH = 0.35, 1.0               # below this height, or beyond this lean, the robot counts as fallen

XML = """<mujoco><compiler angle="radian"/><option timestep="{dt}" integrator="implicitfast" gravity="0 0 -9.81"/>
<default><geom friction="{mu} 0.005 0.0001" solref="{solref} 1" condim="3" contype="1" conaffinity="0"/>
 <joint damping="{damp}" armature="0.02"/></default>
<worldbody><geom name="floor" type="plane" size="200 5 .1" contype="0" conaffinity="1"/>
<body name="torso" pos="0 0 {h}">
 <joint name="x" type="slide" axis="1 0 0" damping="0" armature="0"/><joint name="z" type="slide" axis="0 0 1" damping="0" armature="0"/>
 <joint name="pitch" type="hinge" axis="0 1 0" damping="0" armature="0"/>
 <geom name="trunk" type="capsule" fromto="0 0 0.05 0 0 0.5" size="0.07" mass="16"/>
 <geom name="load" type="sphere" pos="{loadx} 0 0.35" size="0.04" mass="{load}"/>
 {legs}
</body></worldbody>
<actuator>{act}</actuator></mujoco>"""
LEG = """<body name="thigh{k}" pos="0 {y} 0"><joint name="hip{k}" type="hinge" axis="0 -1 0" range="-1.2 1.6" limited="true"/>
 <geom type="capsule" fromto="0 0 0 0 0 -0.44" size="0.04" mass="3.5"/>
 <body name="shin{k}" pos="0 0 -0.44"><joint name="knee{k}" type="hinge" axis="0 1 0" range="0 2.4" limited="true"/>
 <geom type="capsule" fromto="0 0 0 0 0 -0.40" size="0.03" mass="2"/>
 <geom name="foot{k}" type="capsule" fromto="-0.05 0 -0.44 0.11 0 -0.44" size="0.05" mass="0.5"/></body></body>"""


@dataclass(frozen=True)
class World:
    mu: float = 0.8            # floor friction coefficient
    load: float = 1.0          # payload (kg)
    loadx: float = 0.0         # how far forward the payload sits (m)
    motor: float = 1.0         # share of the rated torque that the motors deliver
    bias: float = 0.0          # constant error of the pitch reading (rad)
    noise: float = 1.0         # size of the random reading errors, 1 = as specified
    delay: int = 1             # control steps between a reading and the action based on it
    solref: float = 0.01       # softness of the floor contact (s)
    damp: float = 0.5          # joint friction on top of the drives' own damping (N m s/rad)


SIM = World()
NOISE = (0.01, 0.10, 0.01, 0.05)     # sd of readings: pitch (rad), pitch rate (rad/s), height (m), forward speed (m/s)
TORQUE = 150.0

THETA_NAMES = ("step_time", "swing_hip", "swing_knee", "land_hip", "land_knee", "stance_knee", "lean", "k_pos", "k_vel",
               "torso_kp", "torso_kd", "speed", "k_speed")
THETA0 = np.array([0.34, 0.45, 1.1, 0.30, 0.15, 0.10, 0.03, 0.4, 0.20, 300.0, 30.0, 0.7, 0.0])
SCALE = np.array([0.05, 0.12, 0.2, 0.12, 0.08, 0.06, 0.05, 0.25, 0.08, 80.0, 10.0, 0.0, 0.1])
_models = {}


def model(w):
    key = (w.mu, w.load, w.loadx, w.motor, w.solref, w.damp)
    if key not in _models:
        if len(_models) > 64: _models.clear()
        legs = "".join(LEG.format(k=k, y=y) for k, y in ((0, .08), (1, -.08)))
        t = TORQUE * w.motor
        act = "".join(f'<motor joint="{j}{k}" ctrllimited="true" ctrlrange="{-t} {t}"/>' for k in (0, 1) for j in ("hip", "knee"))
        _models[key] = mujoco.MjModel.from_xml_string(XML.format(dt=DT / SUB, mu=w.mu, solref=w.solref, damp=w.damp + KD, h=.93, loadx=w.loadx,
                                                                 load=max(w.load, 1e-3), legs=legs, act=act))
    return _models[key]


# ---- controllers: reading o = [pitch, pitch rate, height, forward speed, hip0, knee0, hip1, knee1, and the four joint speeds]
class Gait:
    """Memory: which leg swings, time since the last step."""
    def __init__(self, theta):
        self.p = [float(a) for a in theta]; self.p[0] = min(max(self.p[0], .2), .6); self.swing, self.t = 1, 0.0; self.x_off = 0.0

    def act(self, o):
        (T, sh, sk, lh, lk, stk, lean, kpos, kvel, tkp, tkd, speed, kspd) = self.p
        pitch, rate, _, v = o[0], o[1], o[2], o[3]
        s = self.swing; g = 1 - s
        hs, ks, hg, kg = o[4 + 2 * s], o[5 + 2 * s], o[4 + 2 * g], o[5 + 2 * g]
        # world angles: foot forward of hip is positive
        foot = lambda h, k: (L1 * math.sin(h - pitch) + L2 * math.sin(h - pitch - k), L1 * math.cos(h - pitch) + L2 * math.cos(h - pitch - k))
        (xs, zs), (xg, zg) = foot(hs, ks), foot(hg, kg)
        self.t += DT; ph = self.t / T
        touching = zs > zg - 0.012
        if (ph > 0.55 and touching and xs > xg) or ph > 1.6:
            self.swing, self.t, ph = g, DT, DT / T
            s, g = g, s; hs, ks, hg, kg = hg, kg, hs, ks; xs, xg = xg, xs
        place = kpos * (-xg) + kvel * (v - speed)            # how far the body is ahead of the stance foot, and how fast it goes
        if ph < 0.5: h_t, k_t = sh + place, sk
        else: h_t, k_t = lh + place, lk
        h_t = min(max(h_t, -0.6), 1.1) + pitch               # world angle -> joint angle
        u = [0.0] * 4
        u[2 * s] = KP * (h_t - hs)
        u[2 * s + 1] = KP * (k_t - ks)
        u[2 * g] = -tkp * (pitch - lean - kspd * (speed - v)) - tkd * rate - u[2 * s]     # the trunk feels both hips
        u[2 * g + 1] = 1.5 * KP * (stk - kg)
        return u


class Brace:
    """Fallback. Spread the feet fore and aft, bend the knees, hold."""
    def __init__(self, phi): self.p = [float(a) for a in phi]; self.front = None

    def act(self, o):
        hf, kf, hb, kb, kv, tkp, tkd, lean = self.p
        pitch, rate, v = o[0], o[1], o[3]
        if self.front is None: self.front = 0 if o[4] - .5 * o[5] > o[6] - .5 * o[7] else 1
        f, b = self.front, 1 - self.front; c = min(max(kv * v, -.4), .5); u = [0.0] * 4
        corr = tkp * (pitch - lean) + tkd * rate
        for leg, h, k in ((f, hf + c, kf), (b, hb + c, kb)):
            u[2 * leg] = 1.5 * KP * (h - o[4 + 2 * leg]) - corr
            u[2 * leg + 1] = 1.5 * KP * (k - o[5 + 2 * leg])
        return u


def draw_day(rng, real=False):
    """The conditions one session shares. `real` is the stand-in for reality: a second set of physics settings."""
    w = World(mu=float(rng.uniform(.6, 1.0)), load=float(rng.uniform(0, 4)), loadx=float(rng.uniform(-.05, .05)),
              motor=float(rng.uniform(.85, 1.0)), bias=float(np.clip(rng.normal(0, .015), -.04, .04)))
    if real: w = replace(w, mu=w.mu - .1, motor=w.motor * .9, noise=1.5, delay=2, solref=.02, damp=1.0)
    return w


def draw_varied(rng):
    """Practice in many simulators at once (domain randomisation): every setting that could differ is drawn from a wide range."""
    w = draw_day(rng)
    return replace(w, mu=float(rng.uniform(.4, 1.1)), motor=float(rng.uniform(.65, 1.05)), noise=float(rng.uniform(.5, 2)), delay=int(rng.integers(0, 4)),
                   solref=float(rng.uniform(.005, .03)), damp=float(rng.uniform(.2, 1.5)))


PUSH_MAX, PUSH_TIME, SECONDS = 20.0, (2.0, 5.0), 8.0      # largest push in the specification (N s), when it comes, length of a walk


def draw_push(rng):
    return float(rng.uniform(*PUSH_TIME)), float(rng.uniform(-PUSH_MAX, PUSH_MAX))


PUSH_STEPS = 10                      # a push is a horizontal force on the trunk for 0.1 s; its size is given in N s


def reading(d, w):
    q, v = d.qpos.tolist(), d.qvel.tolist()                # pitch, pitch rate, hip height, forward speed, joints, joint speeds
    return [q[2] + w.bias, v[2], q[1] + 0.93, v[0], q[3], q[4], q[5], q[6], v[3], v[4], v[5], v[6]]


def trial(theta, w=SIM, pushes=(), seconds=8.0, seed=0, guard=None, brace=None, brace_at=None, freeze=None, begin=None, log=False, v0=0.4, stop=None):
    """One walk. pushes: [(time s, impulse N s)]. freeze: (time, length) during which the pitch readings stick.
    guard(o, u, t) -> True asks for the fallback from the next step on. brace_at: step at which the fallback starts anyway.
    begin: (step, log of an earlier trial): start again from that step of it, with the same noise, to ask 'what if'.
    Returns fell (step or -1), braced (step or -1), dist (m); at a fall: hit and head (downward speed of the hip and of the top of
    the trunk, m/s) and lean (rad); calm (largest trunk pitch rate in the last half second, rad/s); and the log."""
    m = model(w); d = mujoco.MjData(m); steps = round(seconds / DT)
    z = np.random.default_rng(seed).normal(size=(steps, 4)) * np.array(NOISE) * w.noise
    gait = Gait(theta) if theta is not None else None; safe = None; push = np.zeros(steps)
    for t, j in pushes:
        a = round(t / DT); push[a:a + PUSH_STEPS] += j / (PUSH_STEPS * DT)
    z, push = z.tolist(), push.tolist(); a0, a1 = (round(freeze[0] / DT), round((freeze[0] + freeze[1]) / DT)) if freeze else (10**9, 0)
    if begin is None:
        d.qpos[:] = [0, 0, 0, 0.15, 0.1, -0.15, 0.1]; d.qvel[0] = v0; mujoco.mj_forward(m, d)
        d.qpos[1] -= min(d.geom("foot0").xpos[2], d.geom("foot1").xpos[2]) - 0.055
        t0, seen = 0, []
    else:
        t0, L = begin; d.qpos[:], d.qvel[:] = L["q"][t0], L["v"][t0]; seen = [list(o) for o in L["o"][:t0]]; d.qacc_warmstart[:] = L["warm"][t0]
    out = dict(fell=-1, braced=-1, hit=0.0, head=0.0, lean=0.0); Q, V, U, S, C, WM = [], [], [], [], [], []; rates = []
    ctrl, xfrc, qpos = d.ctrl, d.xfrc_applied, d.qpos
    for t in range(t0, min(steps, stop or steps)):
        o = reading(d, w)
        for i in range(4): o[i] += z[t][i]
        if a0 <= t < a1 and seen: o[0], o[1] = seen[-1][0], seen[-1][1]
        seen.append(o); now = seen[max(0, t - w.delay)]
        if safe is None and brace_at is not None and t >= brace_at: safe = Brace(brace); out["braced"] = t
        u = (safe or gait).act(now)
        if log: Q.append(d.qpos.copy()); V.append(d.qvel.copy()); U.append(u); S.append(gait.swing if gait else -1); C.append(gait.t if gait else 0.0); WM.append(d.qacc_warmstart.copy())
        if guard is not None and safe is None and guard(now, u, t, gait): safe = Brace(brace); out["braced"] = t + 1
        ctrl[:] = u; xfrc[1, 0] = push[t]
        mujoco.mj_step(m, d, SUB); rates.append(abs(float(d.qvel[2])))
        if qpos[1] + 0.93 < FALL_HIP or abs(qpos[2]) > FALL_PITCH:
            out["fell"] = t; out["hit"] = float(-d.qvel[1]); out["lean"] = float(qpos[2])
            out["head"] = float(-d.qvel[1] + .5 * math.sin(qpos[2]) * d.qvel[2]); break
    out["dist"] = float(d.qpos[0]); out["calm"] = max(rates[-50:]); out["steps"] = t + 1 - t0
    if log: out |= dict(q=np.array(Q), v=np.array(V), u=np.array(U), o=np.array(seen), swing=np.array(S), clock=np.array(C), warm=np.array(WM))
    return out
