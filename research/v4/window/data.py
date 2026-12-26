"""Packing and validation. Truth labels are never fields of a network input."""

import numpy as np
from ..approach.spec import save
from .spec import CONDITIONS, archive, dest, ids
from .packet import WIDTH


def valid(a):
    return a["match"] & (a["target"] >= 0)


def validate(a, split):
    shape = a["status"].shape
    if a["state"].shape != (*shape, 2, WIDTH):
        raise ValueError("bad packet dimensions")
    if not np.isfinite(a["state"]).all():
        raise ValueError("nonfinite measurement")
    if (a["state"][a["tick"] < 0] != 0).any():
        raise ValueError("measurements without a decision")
    if not np.isin(a["status"], (1, 2, 3, 4)).all():
        raise ValueError("unfinished mission")
    hit = (a["target"] >= 0) & (a["target"] < 5)
    np.testing.assert_array_equal(hit.sum(-1), a["status"] == 2)
    np.testing.assert_array_equal((a["target"] == 5).sum(-1), a["passed"])
    if (a["match"] & a["wrong"]).any() or (a["match"] & (a["tick"] < 0)).any():
        raise ValueError("inconsistent gate match")
    if not (
        (a["shots"] <= 8) & (a["delivered"] <= a["shots"]) & (a["work"] <= a["ticks"])
    ).all():
        raise ValueError("invalid budget")
    if split in ("dev", "test", "smoke") and not np.all(a["layouts"] == ids(split, 0)):
        raise ValueError("unpaired layouts")


def pack(split, panel="id", version="relative", write=True):
    arrays = []
    for seed in range(5):
        parts = []
        for c in range(len(CONDITIONS)):
            with np.load(
                dest((split, panel, version, seed, c)), allow_pickle=False
            ) as z:
                np.testing.assert_array_equal(z["layouts"], ids(split, seed))
                parts.append(dict(z))
        arrays.append(
            {
                k: np.stack([r[k] for r in parts], axis=1) if k != "layouts" else v
                for k, v in parts[0].items()
            }
        )
    a = {k: np.stack([d[k] for d in arrays]) for k in arrays[0]}
    validate(a, split)
    if write:
        save(archive(split, panel, version), **a)
    return a


def load(split, panel="id", version="relative"):
    with np.load(archive(split, panel, version), allow_pickle=False) as z:
        a = dict(z)
    validate(a, split)
    return a
