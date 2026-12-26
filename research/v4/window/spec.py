"""Independent layout ranges, matched ID/shift panels, and immutable report schemas."""

from pathlib import Path
from itertools import product
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results49b"
RUN = ROOT.parents[1] / "runs" / "window"
CONDITIONS = (
    ("smooth_wide", "noise"),
    ("mixed_blocks", "combined"),
    ("smooth_blocks", "intense"),
    ("mixed_wide", "heavy"),
)
SETS = {
    "smoke": (100001, 32),
    "train": (101001, 4000),
    "cal": (105001, 800),
    "dev": (106001, 384),
    "test": (107001, 384),
}
PANELS = ("id", "moved", "accel", "stops", "stress")
VERSIONS = ("relative", "legacy")
MODELS = ("point", "window", "direct", "bins")
EDGES = ("front", "q1", "q2", "q3", "q4", "clear")


def ids(split, seed):
    first, n = SETS[split]
    a = np.arange(first, first + n)
    return a[seed::5] if split in ("train", "cal") else a


def jobs(split):
    for panel, version in product(PANELS, VERSIONS):
        if split not in ("smoke", "test") and (panel != "id" or version != "relative"):
            continue
        if version == "legacy" and panel not in ("id", "moved"):
            continue
        for seed, c in product(range(5), range(len(CONDITIONS))):
            yield split, panel, version, seed, c


def dest(job):
    split, panel, version, seed, c = job
    return RUN / split / f"{panel}_{version}_{seed}_{c}.npz"


def archive(split, panel, version="relative"):
    return ROOT / f"{split}_{panel}_{version}.npz"
