"""Train on labelled development data only; archive the nested PPO checkpoints immediately."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import numpy as np
import torch
from ..dynamic.train import atomic
from ..window.score import write
from ..decision.learn import utility
from ..conditional.metrics import summary, KEYS
from ..decision.tree import FIELDS
from .policy import VALUE, SAMPLED, ALL, PENALTY, path, actions
from .learn import sampled, backup
from .collect import read, table, stamp
from .spec import HERE, ROOT, SEEDS, sha


@lru_cache(maxsize=1)
def tag():
    desc = dict(
        sim=stamp(),
        train=sha(table("train")),
        policy=sha(HERE / "policy.py"),
        learn=sha(HERE / "learn.py"),
    )
    return hashlib.sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def data():
    return read("train")


def verify(arm, s):
    d = torch.load(path(arm, s), map_location="cpu", weights_only=True)
    if d["arm"] != arm or d["seed"] != s or d["tag"] != tag():
        raise ValueError("training provenance mismatch")
    return d["info"]


def worker(job):
    torch.set_num_threads(1)
    m, s = job

    def emit(arm, d):
        atomic(dict(arm=arm, seed=s, tag=tag(), **d), path(arm, s))
        verify(arm, s)

    if m == "ppo":
        sampled(data(), s, emit)
    else:
        emit(m, backup(data(), m, s))
    return job


def constant(a):
    z = utility(a).mean(0, dtype=float)
    return [int(i) for i in np.unravel_index(z.argmax(), z.shape)]


def outcomes(a, ij):
    r = np.arange(len(a["keys"]))[None, :], ij[:, 0], ij[:, 1]
    return {k: a[k][r][:, :, None] for k in FIELDS}


def report():
    torch.set_num_threads(1)
    rows = [
        dict(arm=m, seed=s, **verify(m, s))
        for m in (*VALUE, *SAMPLED, *PENALTY)
        for s in SEEDS
    ]
    write("train.csv", rows, ROOT)
    a = read("valid")
    const = constant(a)
    print("fixed", const)
    rows = []
    for arm in (*ALL, *PENALTY):
        out = outcomes(a, actions(a, arm, const))
        for kind, k in (("cut", a["shock"] >= 0), ("stable", a["shock"] < 0)):
            y = summary({name: v[:, k] for name, v in out.items()})
            rows.append(dict(arm=arm, condition=kind, **{key: y[key] for key in KEYS}))
    write("valid.csv", rows, ROOT)


def main(workers):
    jobs = []
    for m in ("ppo", *VALUE, *PENALTY):
        for s in SEEDS:
            missing = False
            for arm in SAMPLED if m == "ppo" else (m,):
                if path(arm, s).exists():
                    verify(arm, s)
                else:
                    missing = True
            if missing:
                jobs.append((m, s))
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            for i, r in enumerate(pool.map(worker, jobs), 1):
                print(i, len(jobs), *r, flush=True)
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    cfg = p.parse_args()
    if (ROOT / "lock.json").exists():
        raise FileExistsError("controlled study already frozen")
    main(cfg.workers)
