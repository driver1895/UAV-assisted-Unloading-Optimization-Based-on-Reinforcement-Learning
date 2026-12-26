"""Reproducible test tables. Independent layout blocks never share controller history."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import torch
from ..approach.spec import save
from .spec import ROOT, RUN, sha, SIZE
from .world import PANELS, LIMITS, world, design
from .tree import sweep, validate
from .freeze import LOCK, check

OUT = ROOT / "control"


def jobs():
    for limit in LIMITS:
        for p in PANELS:
            for i in range(0, len(design(p, limit)["keys"]), SIZE):
                yield p, limit, i


def file(p, h):
    return OUT / (p + "_" + h + ".npz")


def shard(p, h, i):
    return RUN / "holdout" / f"{p}_{h}_{i}.npz"


def sample(p, h, i):
    return {k: v[i : i + SIZE] for k, v in design(p, h).items()}


def worker(job):
    torch.set_num_threads(1)
    p, h, i = job
    s = sample(*job)
    a = sweep(world(**s, cut=h == "cut"))
    save(shard(*job), **s, **a, lock=sha(LOCK))
    return p, h, i


def verified(path, s):
    with np.load(path, allow_pickle=False) as f:
        if f["lock"].item() != sha(LOCK):
            raise ValueError("stale target outcomes")
        a = {k: f[k] for k in f.files if k != "lock"}
    for k, x in s.items():
        np.testing.assert_array_equal(a[k], x)
    validate(a, a["budget"])
    return a


def read(p, h):
    return verified(file(p, h), design(p, h))


def combine(p, h):
    rows = [verified(shard(*job), sample(*job)) for job in jobs() if job[:2] == (p, h)]
    save(
        file(p, h),
        **{k: np.concatenate([a[k] for a in rows]) for k in rows[0]},
        lock=sha(LOCK),
    )
    read(p, h)


def collect(workers, resume):
    check()
    done = set()
    todo = []
    for job in jobs():
        p, h, i = job
        if shard(*job).is_file():
            if not resume:
                raise FileExistsError(shard(*job))
            verified(shard(*job), sample(*job))
            done.add(job)
        else:
            todo.append(job)
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for j, job in enumerate(pool.map(worker, todo), 1):
                p, h, i = job
                done.add(job)
                if all(x in done for x in jobs() if x[:2] == (p, h)):
                    combine(p, h)
                if j == 1 or j % 8 == 0 or j == len(todo):
                    print(j, len(todo), *job, flush=True)
    for p in PANELS:
        for h in LIMITS:
            if not file(p, h).exists():
                combine(p, h)
            else:
                read(p, h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    collect(a.workers, a.resume)
