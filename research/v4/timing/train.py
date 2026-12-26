"""Reproducible CPU training with bounded in-memory motion fields and atomic checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter
import torch
from ..dynamic.train import atomic
from ..window.score import write
from .policy import LEARNED, PPO, CF, path
from .spec import ROOT, SEEDS, sha, HERE
from .collect import file, stamp
from .fields import load
from .learn import train_cf, train_ppo


@lru_cache(maxsize=1)
def tag():
    return [
        stamp(),
        sha(file("train")),
        sha(HERE / "policy.py"),
        sha(HERE / "learn.py"),
    ]


def verify(m, s):
    d = torch.load(path(m, s), map_location="cpu", weights_only=True)
    if d["seed"] != s or d["arm"] != m or d["tag"] != tag():
        raise ValueError("wrong checkpoint identity")
    return d["meta"]


def worker(job):
    m, s = job
    torch.set_num_threads(1)
    _, a, sim = load("train")
    start = perf_counter()

    def emit(arm, nets, count):
        info = dict(
            arm=arm,
            seed=s,
            queries=count,
            eligible=len(a["row"]),
            seconds=perf_counter() - start,
        )
        weights = [[net.state_dict() for net in group] for group in nets]
        atomic(dict(nets=weights, seed=s, arm=arm, meta=info, tag=tag()), path(arm, s))
        verify(arm, s)

    if m == "ppo":
        train_ppo(a, sim, s, emit)
    else:
        emit(m, *train_cf(a, sim, m, s))
    return job


def main(workers):
    if (ROOT / "lock.json").exists():
        raise FileExistsError("frozen")
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    jobs = []
    for m in (*CF, "ppo"):
        for s in SEEDS:
            todo = False
            for arm in PPO if m == "ppo" else (m,):
                if path(arm, s).exists():
                    verify(arm, s)
                else:
                    todo = True
            if todo:
                jobs.append((m, s))
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            for i, z in enumerate(pool.map(worker, jobs), 1):
                print(i, len(jobs), z, flush=True)
    write("train.csv", [verify(m, s) for m in LEARNED for s in SEEDS], ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args().workers)
