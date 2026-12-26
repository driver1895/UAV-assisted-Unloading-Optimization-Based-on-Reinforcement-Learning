"""A two-gate controller. No simulator, future labels or training library required."""

import numpy as np
from ..intervention.runtime import Bounded, limit_command
from ..intervention.adjust import combine
from ..intervention.features import vector
from ..dynamic.scene import HZ
from .spec import first

ANCHOR = 0.90
SIGNS = np.array([0, -1, 1])
ARMS = ("keep", "down", "up", "slow", "slow_down", "slow_up")


def encode(slow, sign):
    return 3 * np.asarray(slow, dtype=int) + np.where(
        sign == 0, 0, np.where(sign < 0, 1, 2)
    )


def apply(cmd, active, choice, elapsed):
    slow = choice >= 3
    sign = SIGNS[choice % 3]
    v = combine(cmd, active, slow, sign, elapsed)
    return limit_command(v, active & slow & (sign != 0))


class TwoGate:
    """A public observation, delivered frame and nominal command per 20 Hz tick."""

    command = staticmethod(apply)

    def __init__(self, n, policy, late=None):
        self.late = Bounded(n) if late is None else late
        self.policy = policy
        self.tick = np.full(n, -1, int)
        self.choice = np.zeros(n, int)
        self.plane = np.full(n, -np.inf)
        self.x = np.zeros((n, 139), np.float32)
        self.recent = np.empty(0, int)

    def step(self, o, image, cmd):
        v = self.late.step(o, image, cmd)
        k = np.flatnonzero((self.tick < 0) & (self.late.tick < 0) & first(o, ANCHOR))
        self.recent = k
        if len(k):
            state = vector(o, self.late.memory, k, cmd)
            action = self.policy(state)
            if (
                action.shape != (len(k),)
                or action.dtype.kind not in "iu"
                or (action < 0).any()
                or (action >= len(ARMS)).any()
            ):
                raise ValueError(
                    "one valid first-gate action required per active flight"
                )
            self.tick[k] = np.rint(o.time[k] * HZ).astype(int)
            self.choice[k] = action
            self.x[k] = state
            self.plane[k] = o.xyz[k, 0] + o.dist[k]
        active = o.active & (self.tick >= 0) & (self.plane - o.xyz[:, 0] > -0.62)
        if not active.any():
            return v
        elapsed = (np.rint(o.time * HZ) - self.tick) / HZ
        return self.command(v, active, self.choice, elapsed)


def constant(j):
    return lambda x: np.full(len(x), j, dtype=int)


def reuse(previous):
    def decide(x):
        slow = previous.model.decide(x)[0]
        return encode(slow, previous.adjustment.decide(x, slow))

    return decide
