"""Restartable CPU rollout shards. Never reuse data collected with different dynamics."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import hashlib
import json
import time
import numpy as np
import torch
from ..approach.spec import save
from .spec import SPLITS, SIZE, scenario, cohort, identity, RUN
from .tree import sweep, validate


@lru_cache(maxsize=1)
def stamp():
    return hashlib.sha256(json.dumps(identity(), sort_keys=True).encode()).hexdigest()


def path(split, i):
    return RUN / split / f"block_{i:04d}.npz"


def sample(split, i):
    keys, panels, codes, budget = (x[i * SIZE : (i + 1) * SIZE] for x in cohort(split))
    return dict(keys=keys, panels=panels, codes=codes, budget=budget)


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    t = time.perf_counter()
    s = sample(split, i)
    a = sweep(scenario(**s))
    save(path(split, i), **s, **a, stamp=stamp())
    return i, round(time.perf_counter() - t, 2)


def read(split, i):
    with np.load(path(split, i), allow_pickle=False) as f:
        if f["stamp"].item() != stamp():
            raise ValueError("stale shard")
        a = {k: f[k] for k in f.files if k != "stamp"}
    for key, v in sample(split, i).items():
        np.testing.assert_array_equal(a[key], v)
    validate(a, a["budget"])
    return a


def load(split, blocks=None):
    n = blocks if blocks else SPLITS[split][1] // SIZE
    rows = [read(split, i) for i in range(n)]
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def collect(split, workers, resume, limit=0):
    n = SPLITS[split][1] // SIZE
    if limit:
        n = min(n, limit)
    t = time.perf_counter()
    jobs = []
    for i in range(n):
        if not path(split, i).is_file():
            jobs.append((split, i))
        elif not resume:
            raise FileExistsError(path(split, i))
        else:
            read(split, i)
    print("start", split, "pending", len(jobs), flush=True)
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            for j, (i, elapsed) in enumerate(pool.map(worker, jobs), 1):
                if j % 8 == 0 or j == 1 or j == len(jobs):
                    print(
                        split,
                        j,
                        len(jobs),
                        i,
                        elapsed,
                        round(time.perf_counter() - t, 1),
                        flush=True,
                    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", nargs="+", choices=SPLITS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    for split in a.split:
        collect(split, a.workers, a.resume, a.limit)


if __name__ == "__main__":
    main()
