"""Axis-aligned warehouses. The collision envelope is an axis-aligned cube."""

from dataclasses import dataclass
import numpy as np

SCENES = ("aisle", "pillars", "shelves")


def first_hit(p, q, low, high):
    """Earliest segment vs. closed AABBs, in [0,1]. Parallel slabs included."""
    d = q - p
    parallel = abs(d) < 1e-12
    denom = np.where(parallel, 1.0, d)
    t0, t1 = (low - p) / denom, (high - p) / denom
    enter = np.max(np.where(parallel, -np.inf, np.minimum(t0, t1)), axis=1)
    leave = np.min(np.where(parallel, np.inf, np.maximum(t0, t1)), axis=1)
    outside = (parallel & ((p < low) | (p > high))).any(axis=1)
    valid = ~outside & (np.maximum(enter, 0.0) <= np.minimum(leave, 1.0))
    return float(np.min(np.maximum(enter[valid], 0.0), initial=np.inf))


@dataclass(frozen=True)
class World:
    name: str
    size: np.ndarray
    boxes: np.ndarray
    start: np.ndarray
    goal: np.ndarray
    witness: np.ndarray  # offline feasibility check only

    def sweep(self, p, q, radius):
        t = first_hit(p, q, self.boxes[:, 0] - radius, self.boxes[:, 1] + radius)
        d = q - p
        wall = np.where(d > 0, self.size - radius, radius)
        tw = np.min(np.divide(wall - p, d, out=np.full(3, np.inf), where=d != 0))
        if np.any(p <= radius) or np.any(p >= self.size - radius):
            tw = 0.0
        if tw <= 1 and tw < t:
            return float(tw), "boundary"
        return (t, "collision") if t <= 1 else (1.0, None)

    def validate(self, radius):
        if not (
            np.array_equal(self.witness[0], self.start)
            and np.array_equal(self.witness[-1], self.goal)
        ):
            raise ValueError("Disconnected feasibility path")
        for p, q in zip(self.witness, self.witness[1:]):
            if self.sweep(p, q, radius)[1]:
                raise ValueError("No clearance on witness path")

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.witness, axis=0), axis=1).sum())


def warehouse(name, seed, radius):
    """Development layouts only. No claim of independent test families yet."""
    rng = np.random.default_rng(seed)
    size = np.array([24.0, 10.0, 4.0])
    p = np.array([1.0, 5.0 + rng.uniform(-0.3, 0.3), 2.0])
    g = np.array([23.0, 5.0 + rng.uniform(-0.3, 0.3), 2.0])
    boxes, path = [], [p]
    if name == "aisle":
        for x in (3, 9, 15):
            for lo, hi in ((0, 3), (7, 10)):
                boxes.append([[x, lo, 0], [x + 5, hi, 3.7]])
    elif name in ("pillars", "shelves"):
        sign = rng.choice([-1, 1])
        for i, x in enumerate([6.0, 12.0, 18.0]):
            x += rng.uniform(-0.45, 0.45)
            side = int(sign * (-1) ** i)
            y = 5.0 + rng.uniform(-0.22, 0.22)
            if name == "pillars":
                lo, hi = y - 0.62, y + 0.62
                ypass = y + 1.6 * side
            else:
                lo, hi = (0.0, y + 0.65) if side == 1 else (y - 0.65, 10.0)
                ypass = y + 2.2 * side
            boxes.append([[x - 0.55, lo, 0.0], [x + 0.55, hi, 3.8]])
            path.extend([[x - 1.4, ypass, 2.0], [x + 1.4, ypass, 2.0]])
    else:
        raise ValueError(name)
    world = World(name, size, np.array(boxes, dtype=float), p, g, np.array(path + [g]))
    world.validate(radius)
    return world
