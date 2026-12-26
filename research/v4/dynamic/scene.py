"""Deterministic exogenous worlds, with time indexed by physics tick, never by request count."""

from dataclasses import dataclass
import numpy as np
from aeronav.config import Config
from aeronav.env.world import World, first_hit

CFG = Config(width=41, height=27, fov_deg=74.0, far=6.0, max_speed=3.0, delay_ms=100)
HZ = CFG.physics_hz
STRIDE = HZ // CFG.policy_hz
HORIZON = 15 * HZ
SIZE = np.array([20.0, 6.0, 4.8])
START = np.array([1.0, 3.0, 2.4])
GOAL = np.array([19.0, 3.0, 2.4])
NAMES = ("frozen", "lift", "sway", "switch")
OUTCOMES = ("live", "success", "collision", "boundary", "timeout")


@dataclass(frozen=True)
class Case:
    seed: int
    family: str
    delay: int
    budget: int = 12
    jitter: int = 0

    def __post_init__(self):
        if (
            self.family not in NAMES
            or self.delay <= self.jitter
            or self.jitter < 0
            or self.budget < 1
        ):
            raise ValueError(self)

    @property
    def uid(self):
        return f"{self.seed}-{self.family}-{self.delay}-{self.budget}-{self.jitter}"


def cases(first, count, families=NAMES[:3], delays=(100, 300), budget=12, jitter=0):
    return [
        Case(i, f, d, budget, jitter)
        for i in range(first, first + count)
        for f in families
        for d in delays
    ]


def boxes(frame, center):
    """Two translating shutters with a rectangular opening. Outer parts extend past room walls."""
    x, d, w, h = np.moveaxis(frame, -1, 0)
    y, z = np.moveaxis(center, -1, 0)
    result = np.empty((*x.shape, 4, 2, 3))
    result[..., 0, 0] = x[..., None]
    result[..., 1, 0] = (x + d)[..., None]
    for i, (y0, y1, z0, z1) in enumerate(
        (
            (y - 8, y + 8, z - 7, z - h),
            (y - 8, y + 8, z + h, z + 7),
            (y - 8, y - w, z - h, z + h),
            (y + w, y + 8, z - h, z + h),
        )
    ):
        result[..., i, 0, 1] = y0
        result[..., i, 0, 2] = z0
        result[..., i, 1, 1] = y1
        result[..., i, 1, 2] = z1
    return result.reshape(*x.shape[:-1], -1, 2, 3)


def generate(case):
    """Shared geometry and initial pose across conditions. Motion is linear between adjacent ticks."""
    rng = np.random.default_rng([43, case.seed])
    frame = np.array(
        [
            [
                rng.uniform(6.7, 8.2),
                rng.uniform(0.19, 0.38),
                rng.uniform(1.00, 1.23),
                rng.uniform(0.76, 0.94),
            ],
            [
                rng.uniform(13.5, 15.0),
                rng.uniform(0.19, 0.38),
                rng.uniform(1.00, 1.23),
                rng.uniform(0.76, 0.94),
            ],
        ]
    )
    bias = rng.uniform([-0.18, -0.15], [0.18, 0.15], size=(2, 2))
    amp = rng.uniform([0.47, 0.76], [0.89, 1.04], size=(2, 2))
    phase = rng.uniform(-np.pi, np.pi, size=(2, 2))
    rate = rng.uniform([0.58, 0.72], [1.14, 1.35], size=(2, 2)) * rng.choice(
        [-1.0, 1.0], size=(2, 2)
    )
    if case.family == "frozen":
        rate[:] = 0.0
    if case.family == "lift":
        rate[:, 0] = 0.0
    t = np.arange(HORIZON + STRIDE + 1)[:, None, None] / HZ
    angle = phase + t * rate
    wave = np.sin(angle)
    if case.family == "switch":
        # Unseen waveform, identical initial opening. Reverse direction at extrema.
        offset = np.arcsin(np.sin(phase))
        wave = 2 / np.pi * np.arcsin(np.sin((np.pi / 2) * (np.sin(offset) + t * rate)))
    center = START[1:] + bias + amp * wave
    # Pre-sample a service field even at ticks where no frame will ever be requested.
    noise = np.random.default_rng([43, case.seed, 1]).integers(
        -case.jitter, case.jitter + 1, HORIZON // STRIDE + 2
    )
    service = np.ceil((case.delay + noise) * HZ / 1000).astype(np.int32)
    return frame, center, service


def contact_axes(frame, end, centers):
    """Possible edge axes over the final affine 5 ms segment at the stopped pose."""
    possible = np.abs(centers - end[1:3]).max(axis=0) >= frame[2:] - CFG.radius - 1e-8
    if not possible.any():
        raise AssertionError(
            "contact lies inside both bounds throughout the terminal tick"
        )
    return possible


def contact_axis(frame, end, centers):
    possible = contact_axes(frame, end, centers)
    return "both" if possible.all() else ("height" if possible[1] else "lateral")


def static_world(frame, center):
    path = [START]
    for (x, d, _, _), yz in zip(frame, center):
        path.extend([np.r_[x - 0.6, yz], np.r_[x + d + 0.6, yz]])
    return World(
        "shutters", SIZE, boxes(frame, center), START, GOAL, np.asarray(path + [GOAL])
    )


def sweep(p, q, radius, frame, start, end):
    """Reference swept collision against translating solids. Includes a moving hit on a hovering body."""
    aabb = boxes(frame, start)
    delta = np.repeat(end - start, 4, axis=0)
    relative = np.broadcast_to(q, (len(delta), 3)).copy()
    relative[:, 1:] -= delta
    hit = first_hit(p, relative, aabb[:, 0] - radius, aabb[:, 1] + radius)
    d = q - p
    wall = np.where(d > 0, SIZE - radius, radius)
    boundary = np.min(np.divide(wall - p, d, out=np.full(3, np.inf), where=d != 0))
    if np.any(p <= radius) or np.any(p >= SIZE - radius):
        boundary = 0.0
    if boundary <= 1 and boundary < hit:
        return float(boundary), "boundary"
    return (hit, "collision") if hit <= 1 else (1.0, None)


class StepWorld:
    """One control step of prescribed obstacle poses for the original Flight implementation."""

    goal = GOAL

    def __init__(self, frame, centers):
        self.frame = frame
        self.centers = centers
        self.k = 0

    def sweep(self, p, q, r):
        k = self.k
        self.k += 1
        return sweep(p, q, r, self.frame, self.centers[k], self.centers[k + 1])
