"""Seven bounded velocity pulses from the same pre-command public sensor packet."""

import numpy as np
from ..dynamic.scene import HZ
from ..risk.belief import Memory
from ..window.packet import WIDTH, packet
from ..window.forecast import travel, LAG, HALF

ACTIONS = ("keep", "brake", "accelerate", "down", "up", "left", "right")
DELTA = np.array(
    [
        [0.0, 0.0, 0.0],
        [-0.42, 0.0, 0.0],
        [0.42, 0.0, 0.0],
        [0.0, 0.0, -0.8],
        [0.0, 0.0, 0.8],
        [0.0, -0.72, 0.0],
        [0.0, 0.72, 0.0],
    ]
)
COUNT = len(ACTIONS)
ANCHOR = 1.0


def event(o, ticks):
    return (
        (o.active & o.known & (o.dist > 0) & (o.dist <= ANCHOR))[:, None]
        & (o.gate[:, None] == np.array([1, 2]))
        & (ticks < 0)
    )


def pulse(cmd, chosen, elapsed):
    if not np.isin(chosen, range(COUNT)).all():
        raise ValueError("invalid pulse")
    scale = np.where(elapsed >= 0, np.clip((0.50 - elapsed) / 0.15, 0, 1), 0)
    inc = DELTA[chosen] * scale[:, None]
    out = np.clip(cmd + inc, [0.85, -1.45, -1.75], [2.75, 1.45, 1.75])
    return np.where(inc != 0.0, out, cmd)


def geometry(x, gate):
    """Kinematic baseline: at the predicted worst point cancel the larger displacement."""
    h = travel(x)[..., None]
    centre = x[:, None, 2:4] + (h - x[:, None, 65:66]) * x[:, None, 4:6]
    u = x[:, None, 56:58]
    predicted = (
        x[:, None, 47:49]
        + u * h
        + (x[:, None, 50:52] - u) * LAG * (1 - np.exp(-h / LAG))
    )
    rel = (centre - predicted) / HALF
    flat = rel.reshape(len(x), -1)
    j = abs(flat).argmax(1)
    worst = flat[np.arange(len(x)), j]
    axis = np.where(j % 2 == 0, 5, 3)
    return np.where(abs(worst) > 0.38, axis + (worst > 0), 0)


def fixed(a, b):
    if a not in range(COUNT) or b not in range(COUNT):
        raise ValueError("invalid action index")
    return lambda x, g: np.full(len(x), a if g == 0 else b, int)


class GateLayer:
    """Action policy receives only X and the detected ordinal (0 or 1)."""

    def __init__(self, n, policy):
        self.policy = policy
        self.memory = Memory(n)
        self.tick = np.full((n, 2), -1, np.int32)
        self.choice = np.full((n, 2), -1, np.int8)
        self.state = np.zeros((n, 2, WIDTH), np.float32)
        self.plane = np.zeros((n, 2))
        self.position = np.zeros((n, 2))

    def step(self, o, image, cmd):
        self.memory.observe(o, image)
        now = np.rint(o.time * HZ).astype(int)
        events = event(o, self.tick)
        for g in range(2):
            k = np.flatnonzero(events[:, g])
            if len(k):
                x = packet(o, self.memory, k, cmd, np.zeros((len(k), 2)))
                a = np.asarray(self.policy(x, g))
                if (
                    a.shape != (len(k),)
                    or a.dtype.kind not in "iu"
                    or not np.isin(a, range(COUNT)).all()
                ):
                    raise ValueError("one valid pulse per detected gate required")
                self.state[k, g] = x
                self.tick[k, g] = now[k]
                self.choice[k, g] = a
                self.plane[k, g] = o.xyz[k, 0] + o.dist[k]
                self.position[k, g] = o.xyz[k, 0]
        elapsed = now[:, None] - self.tick
        active = (
            o.active[:, None] & (self.tick >= 0) & (elapsed >= 0) & (elapsed < 0.5 * HZ)
        )
        if (active.sum(1) > 1).any():
            raise ValueError("overlapping pulses")
        k, g = np.nonzero(active)
        if not len(k):
            return cmd
        result = cmd.copy()
        result[k] = pulse(cmd[k], self.choice[k, g], elapsed[k, g] / HZ)
        return result
