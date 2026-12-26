"""Holdout laws and interruptions. Only simulator inputs may refer to a scenario ID."""

import numpy as np
from ..conditional.world import Mixed
from ..joint.spec import PANELS as PREVIOUS
from ..dynamic.scene import HZ, START
from ..window.world import EXTENT, STEPS
from .spec import scenario

PANELS = (*PREVIOUS, "jerk")
LIMITS = ("six", "seven", "eight", "nine", "five", "cut")
CAPS = dict(zip(LIMITS, (6, 7, 8, 9, 5, 8)))
N = 384
STRESS = 128
FIRST = 700001
CODES = np.concatenate(
    [np.random.default_rng([49131, j]).permutation(64) % 4 for j in range(N // 64)]
)


def design(panel, limit):
    if panel not in PANELS or limit not in LIMITS:
        raise ValueError("invalid target assignment")
    n = N if limit in LIMITS[:4] else STRESS
    return dict(
        keys=np.arange(FIRST, FIRST + n),
        panels=np.full(n, panel),
        codes=CODES[:n].copy(),
        budget=np.full(n, CAPS[limit]),
    )


def jerk(key):
    """Random changes of acceleration target, relaxed through a jerk-limited filter."""
    rng = np.random.default_rng([49130, int(key)])
    k = int(np.ceil(STEPS / 10)) + 1
    # Aperiodic input on a 50 ms grid. Combine accelerations and occasional braking.
    target = rng.normal(0.0, 1.0, size=(k, 4))
    lengths = rng.integers(3, 15, size=(k, 4))
    off = rng.uniform(size=(k, 4)) < 0.21
    idx = (np.arange(k)[:, None, None] >= lengths.cumsum(0)[None]).sum(1)
    col = np.arange(4)
    rows = idx, col
    drive = np.clip(target[rows], -2.0, 2.0) * 6.8
    pause = off[rows]
    p = rng.uniform(-0.6, 0.6, 4)
    v = rng.uniform(-0.5, 0.5, 4)
    a = np.zeros(4)
    points = [p.copy()]
    for t in range(k - 1):
        desire = np.where(pause[t], -6.0 * v, drive[t] - 4.0 * p - 1.6 * v)
        a = a + 0.05 * np.clip(8.0 * (desire - a), -42, 42)
        v = np.clip(v + 0.05 * a, -2.4, 2.4)
        p = p + 0.05 * v
        points.append(p)
    grid = np.arange(STEPS) / 10
    trajectories = np.stack(
        [np.interp(grid, np.arange(k), x) for x in np.array(points).T], axis=-1
    )
    return START[1:] + EXTENT * np.tanh(trajectories.reshape(STEPS, 2, 2))


class Interrupted(Mixed):
    """Withdraw unused capacity once, just before observing the new control step."""

    @classmethod
    def attach(cls, world):
        if world.ticks.any():
            raise ValueError("set up the exogenous event before takeoff")
        obj = cls.__new__(cls)
        obj.__dict__.update(vars(world))
        obj.released = np.zeros(world.n, bool)
        return obj

    def step(self, *args, **kwargs):
        reply = super().step(*args, **kwargs)
        k = (~self.released) & (self.ticks >= int(2.5 * HZ)) & (self.status == 0)
        committed = self.spent[k] + (self.reserved[k] >= 0)
        self.budget[k] = np.maximum(self.budget[k] - 2, committed)
        self.released[k] = True
        return reply


def world(keys, panels, codes, budget, cut=False, engine="native"):
    kinds = np.broadcast_to(panels, np.shape(keys))
    extra = kinds == "jerk"
    e = scenario(keys, np.where(extra, "id", kinds), codes, budget, engine)
    for i in np.flatnonzero(extra):
        e.path[i] = jerk(keys[i])
    if cut:
        if (e.budget != 8).any():
            raise ValueError("withdrawal requires an eight-frame launch")
        return Interrupted.attach(e)
    return e
