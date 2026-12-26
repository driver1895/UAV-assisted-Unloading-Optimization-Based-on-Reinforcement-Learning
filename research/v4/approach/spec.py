"""Explicitly separated geographical layout IDs and common archive format."""

from itertools import product
from pathlib import Path
import csv
import numpy as np
from ..dynamic.evaluation_world import REGIMES
from ..dynamic.passage import later
from ..dynamic.repeat_world import FACTORIAL
from ..intervention.spec import SEEDS

ROOT = Path(__file__).resolve().parents[2] / "results47"
SPLITS = {
    "smoke": (70001, 40),
    "train": (71001, 2000),
    "cal": (73001, 480),
    "dev": (73501, 192),
    "test": (74001, 512),
    "shift": (75001, 256),
    "balance": (76001, 2000),
    "confirm": (81001, 768),
    "delay": (82001, 384),
    "transit": (83001, 384),
}


def ids(split, seed):
    start, n = SPLITS[split]
    full = np.arange(start, start + n)
    return (
        full[seed :: len(SEEDS)]
        if split in ("smoke", "train", "cal", "balance")
        else full
    )


def jobs(split):
    return product([split], SEEDS, REGIMES, FACTORIAL)


def dest(run, split, s, g, m):
    return ROOT / (run + "_" + split) / f"{s}_{g}_{m}.npz"


def save(file, **data):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(file)


def write(file, rows):
    with (ROOT / file).open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        out.writeheader()
        out.writerows(rows)


def first(o, distance):
    return (
        o.active
        & o.known
        & ~later(o)
        & (o.dist > 0)
        & (o.dist <= distance)
    )
