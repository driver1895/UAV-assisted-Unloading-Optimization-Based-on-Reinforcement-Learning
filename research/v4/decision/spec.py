"""Scenario keys, resource isolation, deterministic batching and provenance."""

from dataclasses import replace
from pathlib import Path
import numpy as np
from ..joint.spec import sha, ROOT as PREVIOUS
from ..joint.world import fleet
from ..dynamic.backend import native
from ..conditional.spec import SEEDS
from .frontend import Relative

ROOT = PREVIOUS.parent / "results49e"
LAB = ROOT.parents[1]
RUN = LAB / "runs" / "49e" / "stable"
SOURCE = ("id", "accel", "stops", "mix")
BUDGETS = (6, 7, 8, 9)
SPLITS = {
    "probe": (591001, 256),
    "pilot": (592001, 1024),
    "train": (600001, 12288),
    "eight": (614001, 12288),
    "dev": (660001, 2048),
    "valid": (663001, 2048),
    "cal": (680001, 4096),
}
SALT = {name: 49100 + i for i, name in enumerate(SPLITS)}
SIZE = 64


def cohort(split):
    first, n = SPLITS[split]
    keys = np.arange(first, first + n)
    rng = np.random.default_rng(SALT[split])
    z = np.concatenate([rng.permutation(SIZE) for _ in range(n // SIZE)])
    budget = np.array(BUDGETS)[z // 16] if split != "eight" else np.full(n, 8)
    return keys, np.array(SOURCE)[(z // 4) % 4], z % 4, budget


def scenario(keys, panels, codes, budget, engine="native"):
    keys = np.asarray(keys)
    b = np.broadcast_to(budget, keys.shape)
    if (b < 2).any() or (b > 12).any() or b.dtype.kind not in "iu":
        raise ValueError("whole frame limits in [2,12] required")
    e = fleet(keys, panels, codes, engine)
    e.voxels = None
    e.track = Relative(e.n)
    e.cases = [replace(c, budget=int(n)) for c, n in zip(e.cases, b)]
    e.budget[:] = b
    return e


def identity():
    paths = [
        Path(__file__),
        Path(__file__).with_name("options.py"),
        Path(__file__).with_name("frontend.py"),
        Path(__file__).with_name("tree.py"),
        PREVIOUS / "forecast.pt",
        PREVIOUS / "lock.json",
        ROOT / "protocol.md",
    ]
    paths += [
        LAB / "research/v4" / s
        for s in (
            "joint/world.py",
            "joint/memory.py",
            "joint/predict.py",
            "joint/screen.py",
            "conditional/world.py",
            "dynamic/schedules.py",
            "dynamic/env.py",
            "dynamic/dynamics.cpp",
            "dynamic/vision.py",
            "dynamic/passage.py",
            "dynamic/reflection.py",
        )
    ]
    return dict(
        files={p.relative_to(LAB).as_posix(): sha(p) for p in paths},
        abi=native().an_version(),
        seeds=list(SEEDS),
        schema="gate-options-v1",
    )
