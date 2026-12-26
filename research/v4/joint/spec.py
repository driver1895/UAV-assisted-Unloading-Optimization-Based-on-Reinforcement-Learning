"""Disjoint CPU cohorts. The flight seed always identifies the inherited pilot."""

from pathlib import Path
import hashlib
import numpy as np
from ..conditional.spec import ROOT as PREVIOUS, PROFILES, SEEDS, checkpoint
from ..conditional.flight import model

ROOT = Path(__file__).resolve().parents[2] / "results49d"
RUN = ROOT.parents[1] / "runs" / "joint"
TRAIN = ("id", "accel", "stops", "mix")
TRANSFER = ("turn", "impulse", "shift", "spline")
PANELS = TRAIN[:3] + TRANSFER
COHORTS = {
    "fit": (410001, 12800),
    "probe": (423001, 1600),
    "train": (425001, 24576),
    "dev": (450001, 384),
    "risk": (452001, 20480),
    "cal": (477001, 5120),
    "test": (483001, 1024),
    "stream": (485001, 35840),
}


def layouts(split):
    start, n = COHORTS[split]
    return np.arange(start, start + n)


def old(seed):
    return model(PROFILES["cpu"], PREVIOUS, seed, "P96")


def inherited(seed):
    return checkpoint(PROFILES["cpu"], seed, "P", 96, PREVIOUS)


def sha(path):
    path = Path(path)
    x = path.read_bytes()
    if path.suffix in (".md", ".json", ".py", ".csv", ".txt", ".cpp", ".hpp"):
        x = x.replace(b"\r\n", b"\n")
    return hashlib.sha256(x).hexdigest()


def assign(keys, seed, epoch):
    if len(keys) % 16 or seed not in SEEDS:
        raise ValueError("unbalanced training batch")
    u = (
        np.random.default_rng([49040, int(seed), int(epoch)]).permutation(len(keys))
        % 16
    )
    return keys, np.array(TRAIN)[u // 4], u % 4
