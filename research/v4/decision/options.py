"""Two time scales. No simulator state in the deployable policy interface."""

import numpy as np
from ..dynamic.scene import GOAL
from ..dynamic.env import WAITS
from ..dynamic.schedules import DELAYED, TUNED
from .frontend import Mean
from ..joint.screen import guide

NUM = 9
MS = WAITS / 200.0
NAMES = (
    "gate",
    "budget",
    "remaining",
    "spent",
    "delay",
    "capture_age",
    "dist",
    "eta",
    "vx",
    "vy",
    "vz",
    "tilt_x",
    "tilt_y",
    "y",
    "z",
)
VECTOR = (
    "offset",
    "have",
    "age",
    "count",
    "quality",
    "velocity",
    "mean",
    "scale",
    "delta",
    "later",
    "before",
    "sd_before",
    "sd_later",
    "innovation",
    "first_shift",
)
FEATURES = NAMES + tuple(name + "_" + u for name in VECTOR for u in ("y", "z"))
SIZE = len(FEATURES)
RESOURCE = np.array([FEATURES.index(k) for k in ("budget", "remaining", "spent")])


def event(o):
    return o.active & o.known & o.eligible & (o.dist > 0.75) & np.isin(o.gate, (1, 2))


def reference(o):
    return np.where(o.gate >= 2, TUNED.choose(o), DELAYED.choose(o))


def context(o, p, k):
    available = o.available[k]
    center = (o.center[k] - GOAL[1:]) * available
    age = o.track_age[k]
    t = o.time[k] + np.minimum(o.eta[k], 2.4)
    q = p.at(t, k)
    lo = p.at(t - 0.25, k)
    hi = p.at(t + 0.25, k)
    mean = q[..., 0]
    prior = p.track.history[k, :, 1]
    step = np.where(prior[:, :, 2] > 0, center - prior[:, :, 0], 0)
    x = np.column_stack(
        (
            o.gate[k] - 1,
            o.budget[k],
            o.left[k],
            o.budget[k] - o.left[k],
            o.delay[k],
            o.age[k],
            o.dist[k],
            o.eta[k],
            o.vel[k],
            o.tilt[k],
            o.xyz[k, 1:] - GOAL[1:],
            center,
            available,
            age,
            o.count[k],
            o.quality[k],
            o.velocity[k],
            mean,
            q[..., 1],
            mean - (o.xyz[k, 1:] - GOAL[1:]),
            hi[..., 0],
            lo[..., 0],
            lo[..., 1],
            hi[..., 1],
            mean - center,
            step,
        )
    )
    if x.shape != (len(k), SIZE) or not np.isfinite(x).all():
        raise ArithmeticError("bad input")
    return x.astype("f")


def pacing(o, base, action):
    """A last useful exposure or an intermediate one. Decisions see actual remaining frames."""
    rule = action // 3
    valid = o.eligible & (rule > 0) & o.known
    if not valid.any():
        return base
    first = o.gate < 2
    speed = np.clip(o.vel[:, 0], 1.9, 2.93)
    d = o.dist
    # Do not pack observations in front of gate one at the expense of gate two.
    free = o.left - np.where(first, 2, 0)
    # One late look in economy mode, extra early measurement in burst mode.
    wide = (rule == 2) & (free >= 2) & (d > 3.55)
    site = np.where(wide, 3.15, 1.85)
    wait = np.maximum(0.0, (d - site) / speed)
    # If a drop is already likely to be unusable, plan for the next aperture.
    release = (d < 1.41) | (free < 1)
    wait = np.where(release, np.where(first, (d + 1.26) / speed, 1.2), wait)
    slots = np.abs(wait[:, None] - MS).argmin(1)
    return np.where(valid, slots, base)


def speed(o, u, action):
    """Choose a longitudinal profile. Lateral/vertical feedback remains at 20 Hz."""
    mode = action % 3
    d = o.dist
    fast = np.where(d > 1.32, 2.94, 2.22)
    slow = np.where(d > 2.15, 1.94, 2.74)
    target = np.where(mode == 1, fast, slow)
    goal = np.maximum(0.0, 1.7 * (GOAL[0] - o.xyz[:, 0]))
    k = (mode > 0) & o.known & (d > -0.60)
    u[:, 0] = np.where(k, np.minimum(target, goal), u[:, 0])
    return u


def fixed(first=0, second=0):
    values = (first, second)

    def pick(g, x, idx):
        v = np.asarray(values[g])
        if v.ndim == 0:
            return np.full(len(idx), int(v), int)
        return v[idx]

    return pick


class Controller:
    """choose(gate, public_features, batch_indices) returns a joint action index."""

    def __init__(self, n, choose):
        self.forecast = Mean(n)
        self.choose = choose
        self.action = np.full((n, 2), -1, np.int8)
        self.when = np.full((n, 2), -1, np.int32)
        self.x = np.zeros((n, 2, SIZE), "f")
        self.held = np.zeros(n, np.int8)
        self.changed = np.zeros(n, np.int16)
        self.motion = np.zeros(n, np.int16)

    def step(self, o):
        f = self.forecast
        f.update(o)
        valid = event(o)
        for g in (0, 1):
            k = np.flatnonzero(valid & (o.gate == g + 1) & (self.when[:, g] < 0))
            if not len(k):
                continue
            x = context(o, f, k)
            a = np.asarray(self.choose(g, x, k))
            if (
                a.shape != (len(k),)
                or a.dtype.kind not in "iu"
                or not ((a >= 0) & (a < NUM)).all()
            ):
                raise ValueError("invalid gate option")
            self.action[k, g] = a
            self.when[k, g] = np.rint(o.time[k] * 200).astype(int)
            self.x[k, g] = x
        # The active option belongs only to the observed plane.
        self.held = np.where(
            o.gate == 1, self.action[:, 0], np.where(o.gate == 2, self.action[:, 1], 0)
        ).clip(0, NUM - 1)
        base = reference(o)
        slots = pacing(o, base, self.held)
        u = guide(f.view(o, "mean")[0])
        vx = u[:, 0].copy()
        u = speed(o, u, self.held)
        self.changed += slots != base
        self.motion += o.active & (u[:, 0] != vx)
        return u, slots
