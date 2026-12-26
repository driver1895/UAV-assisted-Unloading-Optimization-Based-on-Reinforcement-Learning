"""Frozen CPU experiment settings. No scene labels in the decision function."""

from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results46"
DISTANCES = (2.75, 1.55, 0.90, 0.60)
SPLITS = {
    "smoke": (59001, 40),
    "train": (60001, 1600),
    "cal": (62001, 320),
    "dev": (63001, 192),
    "test": (64001, 384),
    "shift": (65001, 192),
    "vertical": (66001, 384),
    "transfer": (67001, 192),
    "guard": (68001, 512),
    "delay": (69001, 256),
}
SEEDS = tuple(range(5))


def ids(split, s):
    first, n = SPLITS[split]
    u = np.arange(first, first + n)
    return u[s :: len(SEEDS)] if split in ("smoke", "train", "cal") else u


def path(split, s, g, m):
    return OUT / split / f"{s}_{g}_{m}.npz"
