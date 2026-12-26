"""Publish paired tables. All branch axes remain together with their source layout."""

import argparse
from functools import lru_cache
import numpy as np
from ..approach.spec import save
from .collect import stamp, load
from .spec import ROOT, cohort, SPLITS
from .tree import validate


def file(split):
    return ROOT / "tables" / (split + ".npz")


def pack(split):
    if file(split).exists():
        read(split)
        return
    data = load(split)
    save(file(split), **data, stamp=stamp())
    print("packed", split, len(data["keys"]), flush=True)


@lru_cache(maxsize=2)
def read(split):
    with np.load(file(split), allow_pickle=False) as f:
        if f["stamp"].item() != stamp():
            raise ValueError("invalid table identity")
        a = {k: f[k] for k in f.files if k != "stamp"}
    for k, v in zip(("keys", "panels", "codes", "budget"), cohort(split)):
        np.testing.assert_array_equal(a[k], v)
    validate(a, a["budget"])
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=SPLITS)
    for s in p.parse_args().splits:
        pack(s)
        read(s)


if __name__ == "__main__":
    main()
