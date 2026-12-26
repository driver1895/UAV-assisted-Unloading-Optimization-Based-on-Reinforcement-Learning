"""Restartable collection. Bind every block to the simulator, forecaster and public event logic."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import numpy as np
import torch
from ..approach.spec import save
from ..decision.freeze import check
from ..decision.tree import validate
from .spec import ROOT, RUN, HERE, provenance, sha, cohort, part, fleet
from .tree import sweep
from .forecast import path
from .control import SIZE

BLOCK = 80


@lru_cache(maxsize=1)
def stamp():
    files = [
        HERE / (name + ".py")
        for name in ("samples", "forecast", "control", "tree", "collect")
    ]
    files += [path("gru"), ROOT / "protocol.md"]
    desc = dict(base=provenance(), files={f.name: sha(f) for f in files})
    return hashlib.sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest()


def read_file(path, s, tag):
    with np.load(path, allow_pickle=False) as item:
        if item["stamp"].item() != tag:
            raise ValueError(f"stale table: {path.name}")
        a = {k: item[k] for k in item.files if k != "stamp"}
    for key, x in s.items():
        np.testing.assert_array_equal(a[key], x)
    n = validate(a, a["budget"])
    if a["x1"].shape != (n, SIZE) or a["x2"].shape != (n, 9, SIZE):
        raise ValueError("bad event history dimensions")
    return a


def gather(s, path, tag):
    if not path.exists():
        e = fleet(**s)
        save(path, stamp=tag, **s, **sweep(e))
    read_file(path, s, tag)


def combine(s, files, path, tag):
    blocks = [
        read_file(p, part(s, slice(i * BLOCK, (i + 1) * BLOCK)), tag)
        for i, p in enumerate(files)
    ]
    save(
        path,
        stamp=tag,
        **{k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]},
    )
    read_file(path, s, tag)


def shard(split, i):
    return RUN / "options" / split / f"{i}.npz"


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    s = part(cohort(split), slice(i, i + BLOCK))
    gather(s, shard(split, i), stamp())
    return i


def table(split):
    return ROOT / "tables" / f"{split}.npz"


def read(split):
    return read_file(table(split), cohort(split), stamp())


def collect(split, workers):
    check()
    s = cohort(split)
    jobs = [(split, i) for i in range(0, len(s["keys"]), BLOCK)]
    with ProcessPoolExecutor(workers) as pool:
        for j, _ in enumerate(pool.map(worker, jobs), 1):
            if j == 1 or j % 8 == 0 or j == len(jobs):
                print(split, j, len(jobs), flush=True)
    combine(s, [shard(*job) for job in jobs], table(split), stamp())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    for split in ("valid", "train"):
        collect(split, a.workers)
