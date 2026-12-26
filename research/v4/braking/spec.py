"""Predeclared layouts. Files under runs are regenerable, subsets never mixed."""

from itertools import product
from pathlib import Path
import numpy as np
from ..dynamic.evaluation_world import REGIMES
from ..dynamic.repeat_world import FACTORIAL
from ..intervention.spec import SEEDS

ROOT = Path(__file__).resolve().parents[2] / "results49a"
RUN = ROOT.parents[1] / "runs" / "braking"
SPLITS = {"smoke": (84001, 32), "main": (85001, 512), "shift": (86001, 256)}
ARMS = ("O", "B", "V", "U", "C", "H")
PAIRS = (("B", "O"), ("C", "V"), ("U", "V"), ("C", "U"), ("H", "O"), ("V", "O"))


SUPPLEMENT = {
    "segments": (87001, 384),
    "repair": (88001, 512),
    "repair_shift": (89001, 256),
}


def layouts(split):
    first, n = (SPLITS | SUPPLEMENT)[split]
    return np.arange(first, first + n)


def jobs(split):
    return product([split], SEEDS, FACTORIAL, REGIMES)


def file(job):
    split, seed, mode, regime = job
    return RUN / split / f"{seed}_{mode}_{regime}.npz"
