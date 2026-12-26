"""Per-gate commitment and 20 Hz belief feedback. No scene or truth access."""

from dataclasses import replace
import numpy as np

from ..dynamic.scene import GOAL, HZ
from ..dynamic.passage import later
from ..dynamic.inputs import features, DIM
from .belief import Memory

NAMES = ("base", "median", "slow", "slow_median", "fast", "fast_median")
K = len(NAMES)
FACTORS = np.array([1.0, 1.0, 0.78, 0.78, 1.16, 1.16])
STATE = DIM + 4 + 2 + 4
ENTRANCE = 2.75


class Approach:
    def __init__(self, n, predictor):
        self.model = predictor
        self.memory = Memory(n)
        self.action = np.full((n, 2), -1, int)
        self.tick = np.full((n, 2), -1, int)
        self.state = np.zeros((n, 2, STATE), np.float32)
        self.plane = np.full((n, 2), -100.0)
        self.scale = np.ones(n)
        self.later = np.zeros(n, bool)

    def observe(self, o, image, plan):
        self.memory.observe(o, image)
        x = o.xyz[:, 0] + o.dist
        self.later |= o.active & o.known & later(o)
        stage = self.later.astype(int)
        n = len(x)
        lanes = np.arange(n)
        # First admissible observation of each near aperture. No oracle fallback.
        ready = (
            o.active
            & o.known
            & (o.dist <= ENTRANCE)
            & (o.dist > 0)
            & (self.action[lanes, stage] < 0)
        )
        for j in (0, 1):
            k = np.flatnonzero(ready & (stage == j))
            if not len(k):
                continue
            data = self.memory.encode(o, k, o.eta[k])
            pred = self.model.predict(data, o.target[k])
            state = np.column_stack(
                (
                    features(o)[k],
                    self.memory.quality[k],
                    pred.center - o.target[k],
                    pred.center - pred.lower,
                    pred.upper - pred.center,
                )
            ).astype(np.float32)
            a = plan.choose(j, k, state)
            if a.shape != (len(k),) or not np.isin(a, np.arange(K)).all():
                raise ValueError("invalid approach decision")
            self.state[k, j] = state
            self.action[k, j] = a
            self.tick[k, j] = np.rint(o.time[k] * HZ).astype(int)
            self.plane[k, j] = x[k]
        selected = self.action[lanes, stage]
        live = (
            o.active
            & (selected >= 0)
            & ((self.plane[lanes, stage] - o.xyz[:, 0]) > -0.62)
        )
        self.scale[:] = np.where(live, FACTORS[selected], 1.0)
        update = np.flatnonzero(live & (selected % 2 == 1) & o.known)
        if not len(update):
            return o
        # ETA is recomputed from current measured velocity, never from the true passage.
        query = o.eta[update]
        pred = self.model.predict(
            self.memory.encode(o, update, query), o.target[update]
        )
        target = o.target.copy()
        center = GOAL[1:] + (pred.center - GOAL[1:]).clip(-1.28, 1.28)
        target[update] = np.where(o.available[update], center, target[update])
        return replace(o, target=target)

    def command(self, cmd):
        out = cmd.copy()
        k = self.scale != 1.0
        out[k, 0] = np.clip(cmd[k, 0] * self.scale[k], 0.85, 2.75)
        return out


class Fixed:
    def __init__(self, choices):
        self.choices = np.asarray(choices, dtype=int)

    def choose(self, j, k, state):
        return self.choices[k, j]
