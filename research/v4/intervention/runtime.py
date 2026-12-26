"""One-shot online controller that reads only public observations and delivered images."""

import numpy as np
from .features import ready, vector, brake
from .adjust import combine
from .vertical_model import Adjustment
from .model import Model
from ..risk.belief import Memory
from ..dynamic.scene import HZ


class Controller:
    def __init__(self, n, model=None):
        self.model = model if model is not None else Model()
        self.memory = Memory(n)
        self.tick = np.full(n, -1, int)
        self.selected = np.zeros(n, bool)
        self.plane = np.full(n, -np.inf)
        self.joint = np.zeros((n, 3, 3))

    def observe(self, o, image, cmd):
        self.memory.observe(o, image)
        k = np.flatnonzero((self.tick < 0) & ready(o, self.model.distance))
        if len(k):
            x = vector(o, self.memory, k, cmd)
            self.selected[k], self.joint[k] = self.model.decide(x)
            self.plane[k] = o.xyz[k, 0] + o.dist[k]
            self.tick[k] = np.rint(o.time[k] * HZ).astype(int)
            return k, x
        return k, None

    def step(self, o, image, cmd):
        self.observe(o, image, cmd)
        apply = o.active & self.selected & (self.plane - o.xyz[:, 0] > -0.62)
        return brake(cmd, apply)


class Guided(Controller):
    def __init__(self, n, model=None, adjustment=None):
        super().__init__(n, model)
        self.adjustment = adjustment if adjustment is not None else Adjustment()
        self.sign = np.zeros(n, int)

    def step(self, o, image, cmd):
        k, x = self.observe(o, image, cmd)
        if len(k):
            self.sign[k] = self.adjustment.decide(x, self.selected[k])
        active = o.active & (self.tick >= 0) & (self.plane - o.xyz[:, 0] > -0.62)
        elapsed = (np.rint(o.time * HZ) - self.tick) / HZ
        return combine(cmd, active, self.selected, self.sign, elapsed)


SPEED_LIMIT = 2.10


def limit_command(cmd, active):
    """Preserve the requested direction. This is a command bound, not a safety proof."""
    out = cmd.copy()
    speed = np.linalg.norm(cmd[active], axis=1)
    out[active] *= (SPEED_LIMIT / np.maximum(speed, SPEED_LIMIT))[:, None]
    return out


class Bounded(Guided):
    def step(self, o, image, cmd):
        v = super().step(o, image, cmd)
        both = (
            o.active
            & self.selected
            & (self.sign != 0)
            & (self.plane - o.xyz[:, 0] > -0.62)
        )
        return limit_command(v, both)
