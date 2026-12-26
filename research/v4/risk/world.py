"""Explicit layout splits. Scenario labels are not policy inputs."""

from pathlib import Path

import numpy as np

from ..dynamic.evaluation_world import REGIMES
from ..dynamic.repeat_world import FACTORIAL, sensor
from ..dynamic.scene import Case

ROOT = Path(__file__).resolve().parents[2] / "results44"
SOURCE = ROOT.parent / "results43"
SPLITS = {
    "reserve": (58001, 256),
    "confirm": (56001, 128),
    "verify": (57001, 128),
    "smoke": (48001, 128),
    "train": (50001, 640),
    "cal": (51001, 128),
    "measure": (51501, 256),
    "value": (52001, 320),
    "dev": (53001, 96),
    "test": (54001, 256),
    "shift": (55001, 128),
}
SEEDS = tuple(range(5))


def layouts(split):
    first, n = SPLITS[split]
    return np.arange(first, first + n, dtype=int)


def sample(ids, regime):
    return [(regime, Case(int(i), "sway", 200, 8)) for i in ids]


def world(items, mode, engine, frontend="support"):
    if mode not in FACTORIAL or frontend not in ("plane", "support"):
        raise ValueError("unknown condition or detector")
    e = sensor(items, mode, engine)
    e.frontend = frontend
    return e


def assignment(split, seed):
    # Stratify by controller. A physical layout never changes agent across conditions.
    return layouts(split)[seed :: len(SEEDS)]


def cases(split):
    return [(split, s, g, m) for s in SEEDS for g in REGIMES for m in FACTORIAL]
