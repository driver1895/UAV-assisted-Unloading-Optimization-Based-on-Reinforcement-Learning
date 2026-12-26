"""Locked-flight interventions, source assignments and physical deadline calibration."""

from pathlib import Path
import numpy as np
from ..decision.spec import LAB, sha
from ..dynamic import backend
from ..dynamic.scene import HZ, STRIDE, GOAL
from ..dynamic.env import WAITS
from ..replan.spec import SOURCE, PANELS, SEEDS, fleet, part

ROOT = LAB / "research/results49g"
HERE = Path(__file__).parent
RUN = LAB / "runs/49g"
SPLITS = {"probe": (881001, 640), "train": (884001, 19200), "valid": (905001, 3200)}
LIMITS = ("six", "cut", "eight")
N = 640
GAINS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
WAIT = WAITS / HZ
BLOCK = 160
__all__ = ["SOURCE", "PANELS", "SEEDS", "fleet", "part", "sha", "GOAL"]


def assignment(split):
    first, n = SPLITS[split]
    rng = np.random.default_rng([49300, first])
    z = np.concatenate([rng.permutation(BLOCK) for _ in range(n // BLOCK)])
    h = z // 40
    return dict(
        keys=first + np.arange(n),
        panels=np.array(SOURCE)[z // 4 % 5],
        codes=z % 4,
        budget=np.where(h < 2, 6, 8),
        shock=np.where(h == 3, 20 * rng.integers(10, 47, n), -1),
    )


def design(p, h):
    if p not in PANELS or h not in LIMITS:
        raise ValueError("unknown test assignment")
    rng = np.random.default_rng(49301)
    return dict(
        keys=920001 + np.arange(N),
        panels=np.full(N, p),
        codes=rng.permutation(N) % 4,
        budget=np.full(N, 6 if h == "six" else 8),
        shock=20 * rng.integers(10, 47, N) if h == "cut" else np.full(N, -1),
    )


def response():
    """Metres of lateral/vertical displacement at level trim per unit step, including lag."""
    pose, t, status = backend.initial(3)
    pose[:, 3] = 2.55
    frames = np.tile([[13.0, 0.25, 1.0, 0.8], [16.0, 0.25, 1.0, 0.8]], (3, 1, 1))
    centers = np.tile(GOAL[1:], (3, STRIDE + 1, 2, 1))
    cmd = np.array(
        [[2.55, 0.0, 0.0, 0.0], [2.55, 1.0, 0.0, 0.0], [2.55, 0.0, 1.0, 0.0]]
    )
    rows = [(0.0, 0.0, 0.0)]
    for i in range(30):
        backend.advance(pose, t, status, cmd, frames, centers, "native")
        rows.append(
            ((i + 1) * STRIDE / HZ, pose[1, 1] - pose[0, 1], pose[2, 2] - pose[0, 2])
        )
    if status.any():
        raise ArithmeticError("reference flight ended")
    return np.asarray(rows)
